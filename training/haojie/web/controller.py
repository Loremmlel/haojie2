"""浏览器之外持有训练进程、观测历史和保存重启状态。"""

from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import psutil

from .settings import defaults, validate
from . import recovery
from ..runtime.backup import DriveBackupMirror
from ..runtime.gcs import is_gcs, restore_root
from ..runtime.evaluation import read_evaluation
from ..backends import cuda, rocm, xpu
from ..runtime.config import HOT_FIELDS, cpu_limit, requested_device, resume_settings
from ..runtime.memory_guard import host_memory_bytes, sample
from ..runtime.profile_log import append_sample
from ..runtime.presets import (
    PROFILE_CHOICES,
    detect_hardware,
    hardware_preset,
    infer_profile_name,
    preset_catalog,
)


class Controller:
    def __init__(
        self,
        root,
        *,
        default_overrides=None,
        backup_root=None,
        backup_interval=30.0,
        auto_adapt_hardware=False,
        hardware_detector=None,
    ):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.backup_root = backup_root if is_gcs(backup_root) else Path(backup_root).resolve() if backup_root else None
        self.backup_interval = max(5.0, float(backup_interval))
        self.auto_adapt_hardware = bool(auto_adapt_hardware)
        self._hardware_detector = hardware_detector or (
            lambda: detect_hardware(allow_missing=True)
        )
        self._mirror = None
        self._mirror_name = None
        if is_gcs(self.backup_root):
            restore_root(self.backup_root, self.root)
        elif self.backup_root is not None:
            DriveBackupMirror.restore_root(self.backup_root, self.root)
        self.base_defaults = (
            validate(default_overrides) if default_overrides else defaults()
        )
        self.lock = threading.RLock()
        self.process = None
        self.trainer_pid = None
        self.gpu_sampler = None
        self.resource_error = None
        self.reader = None
        self.name = None
        self.config = dict(self.base_defaults)
        self.state = "idle"
        self.message = "选择已有训练，或新建一次训练。"
        self.stats = {}
        self.history = deque(maxlen=17280)
        self.logs = deque(maxlen=200)
        self.revision = self.sequence = 0
        self.session = str(time.time_ns())
        self.restart = None
        self.recovery_cancel = None
        self.closing = threading.Event()
        self.last_status = self.rate_base = None
        self.rates = {}
        self.loss_update = None
        self.processes = {}
        self.sampler = threading.Thread(
            target=self._sample_loop, daemon=True, name="training-monitor"
        )
        self.sampler.start()

    def default_config(self):
        return dict(self.base_defaults)

    def preset_catalog(self):
        return preset_catalog(self._hardware_detector())

    def _resolve_hardware_overrides(self, hardware_preset_name):
        if not hardware_preset_name:
            return {}
        if hardware_preset_name not in PROFILE_CHOICES:
            raise ValueError(f"不支持的硬件预设：{hardware_preset_name}")
        hw = self._hardware_detector()
        if hardware_preset_name == "auto":
            if not hw.bf16_supported:
                return {}
            resolved = infer_profile_name(hw)
        else:
            resolved = hardware_preset_name
        return hardware_preset(resolved, hw, clamp_to_host=True)

    def _detach_mirror(self):
        mirror = self._mirror
        self._mirror = None
        self._mirror_name = None
        return mirror

    def _start_mirror(self, name):
        if self.backup_root is None or is_gcs(self.backup_root):
            return
        if self._mirror is not None and self._mirror_name == name:
            return
        old_mirror = self._detach_mirror()
        if old_mirror is not None:
            # 异步收尾旧镜像，避免在持有控制锁时阻塞于 Drive FUSE 写盘。
            threading.Thread(
                target=old_mirror.stop, name="haojie-backup-drain", daemon=True
            ).start()
        mirror = DriveBackupMirror(
            self.directory(name),
            self.backup_root / name,
            poll_seconds=self.backup_interval,
        )
        mirror.start()
        self._mirror = mirror
        self._mirror_name = name

    def _stop_mirror(self):
        mirror = self._detach_mirror()
        if mirror is not None:
            mirror.stop()

    def directory(self, name):
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w\-]{1,64}", name)
            or name in (".", "..")
        ):
            raise ValueError("训练名称使用 1–64 个汉字、字母、数字、下划线或短横线")
        path = self.root / name
        if path.resolve().parent != self.root:
            raise ValueError("训练目录须位于指定根目录内")
        return path

    def runs(self):
        result = []
        for path in self.root.iterdir():
            if (
                not path.is_dir()
                or path.is_symlink()
                or path.resolve().parent != self.root
            ):
                continue
            status = path / "status.json"
            if (path / "checkpoint.pt").is_file() or status.is_file():
                result.append(
                    dict(
                        name=path.name,
                        updated=(
                            status.stat().st_mtime
                            if status.exists()
                            else path.stat().st_mtime
                        ),
                    )
                )
        return sorted(result, key=lambda row: row["updated"], reverse=True)

    def snapshot(self, since=0, *, include_evaluation=True):
        with self.lock:
            alive = self.recovery_cancel is not None or self.process is not None
            if not alive and self.name and not self.directory(self.name).exists():
                self.name = None
                self.state = "idle"
                self.message = "先前选中的训练目录已移除，请选择已有训练或新建训练。"
                self.config = dict(self.base_defaults)
                self.stats = {}
                self.history.clear()
                self.logs.clear()
                self.rates = {}
                self.last_status = self.rate_base = self.loss_update = None
                self.revision += 1
            # 按序号从尾部取增量。首次打开仍能得到整个保留窗口。
            history = []
            for point in reversed(self.history):
                if point["id"] <= since:
                    break
                history.append(point)
            history.reverse()
            result = dict(
                run=self.name,
                state=self.state,
                message=self.message,
                revision=self.revision,
                session=self.session,
                config=self.config,
                stats=dict(self.stats),
                running=alive,
                checkpoint=bool(
                    self.name and (self.directory(self.name) / "checkpoint.pt").exists()
                ),
                history=history,
                sequence=self.sequence,
                logs=list(self.logs),
                runs=self.runs(),
                cpu_count=cpu_limit(),
                memory_gib=round(host_memory_bytes() / 1024**3, 1),
            )
        # 评测进度只在轮询时读取，不占控制锁，也不影响已下发命令的回执。
        if include_evaluation:
            path = self.directory(result["run"]) if result["run"] else None
            result["evaluation"] = read_evaluation(path) if path else None
            result["history_evaluation"] = read_evaluation(path, "history-evaluations") if path else None
        return result

    def control(
        self,
        action,
        name=None,
        config=None,
        revision=None,
        session=None,
        since=0,
        hardware_preset=None,
    ):
        with self.lock:
            if (revision, session) != (self.revision, self.session):
                raise ValueError("运行状态已在其他页面改变，请刷新状态后重试")
            if type(since) is not int or not 0 <= since <= self.sequence:
                raise ValueError("采样序号无效")
            if self.recovery_cancel is not None:
                if action != "stop":
                    raise ValueError("请等待自动恢复完成或取消恢复")
                self.recovery_cancel.set()
                self.state, self.message = "stopping", "正在取消自动恢复。"
                self.revision += 1
                return self.snapshot(since, include_evaluation=False)
            # 子进程退出到读线程处理完退出码之间，停止请求仍须阻止自动恢复。
            alive = self.process is not None
            if self.state in ("starting", "stopping", "restarting", "updating"):
                raise ValueError("正在处理上一操作，请等待完成")
            if action == "select":
                if alive:
                    raise ValueError("请先保存并停止当前训练")
                path = self.directory(name)
                try:
                    status = json.loads((path / "status.json").read_text(encoding="utf-8"))
                except FileNotFoundError:
                    raise ValueError("缺少 status.json，控制台无法读取配置。可通过命令行 --resume 恢复检查点。") from None
                self.config = validate({}, resume_settings(status))
                if device := requested_device():
                    self.config["device"] = device
                elif self.config["device"] == "tpu" and self.auto_adapt_hardware:
                    # 由显卡笔记本接回 TPU 保存点时使用真正检测到的构建，用户仍可改选。
                    hw = self._hardware_detector()
                    if hw.bf16_supported and hw.backend in ("cuda", "rocm", "xpu"):
                        self.config["device"] = "xpu" if hw.backend == "xpu" else "cuda"
                self.name, self.stats = name, status
                self.history.clear()
                self.logs.clear()
                self.state, self.message = "saved", "已选择训练，可从最近恢复点继续。"
            elif action in ("start", "resume"):
                if alive:
                    raise ValueError("已有训练进程运行")
                resume = action == "resume"
                name = self.name if resume else name
                if resume and not name:
                    raise ValueError("先选择需要继续的训练")
                hw_overrides = self._resolve_hardware_overrides(hardware_preset)
                merged_config = {**hw_overrides, **(config or {})}
                values = (
                    validate(merged_config, self.config, resume=True)
                    if resume
                    else validate({**self.base_defaults, **merged_config})
                )
                path = self.directory(name)
                if resume:
                    if not (path / "checkpoint.pt").is_file():
                        raise ValueError("该训练尚无完整恢复点")
                elif path.exists():
                    raise ValueError("训练名称已存在，请换一个名称或选择继续训练")
                else:
                    path.mkdir()
                    self.history.clear()
                    self.logs.clear()
                    self.stats = {}
                self._launch(name, values, resume)
            elif action in ("stop", "apply"):
                if not alive:
                    raise ValueError("当前没有运行中的训练")
                values = (
                    validate(config or {}, self.config) if action == "apply" else None
                )
                changes = {
                    k: v for k, v in (values or {}).items() if v != self.config[k]
                }
                if values is not None and set(changes) <= HOT_FIELDS:
                    self.process.stdin.write(json.dumps(changes) + "\n")
                    self.process.stdin.flush()
                    self.state, self.message = (
                        "updating",
                        "正在更新运行中的训练参数。",
                    )
                else:
                    self.restart = values
                    (self.directory(self.name) / "STOP").touch()
                    self.state = "restarting" if values else "stopping"
                    self.message = (
                        "正在保存并重启。在途棋局将继续，内存回放将重新采集。"
                        if values
                        else "正在保存模型、优化器和在途棋局。"
                    )
                self.logs.append(datetime.now().strftime("%H:%M:%S ") + self.message)
            else:
                raise ValueError("未知操作")
            self.revision += 1
            return self.snapshot(since, include_evaluation=False)

    def _launch(self, name, config, resume, *, automatic=False):
        path = self.directory(name)
        command = [
            sys.executable,
            "-u",
            "-B",
            "-m",
            "training.haojie",
            "run",
            "--directory",
            str(path),
            "--control-stdin",
        ]
        if not automatic:
            # 由训练进程取得目录独占权后清理旧请求，避免取消其他进程的停训。
            command.append("--clear-stop")
        if resume:
            command.append("--resume")
        if is_gcs(self.backup_root):
            command.extend(["--backup-root", self.backup_root, "--backup-interval", str(self.backup_interval)])
        for key, value in config.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        env.setdefault("HAOJIE_PROFILE", "sample")
        env.pop("TORCH_CUBLAS_WORKSPACE_CACHE", None)
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[3],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._start_mirror(name)
        self.resource_error = None
        self.stats.pop("runtime_profile", None)
        self.process, self.name, self.config = process, name, config
        self.trainer_pid = None
        self.gpu_sampler = None
        self.state, self.message = "starting", "正在加载训练环境和模型…"
        self.logs.append(
            datetime.now().strftime("%H:%M:%S ")
            + f"{'继续' if resume else '开始'}训练：{config['workers']} 个线程 × {config['games_per_worker']} 局，学习批量 {config['batch']}。"
        )
        self.last_status = self.rate_base = None
        self.rates = {}
        self.loss_update = None
        self.processes.clear()
        self.reader = threading.Thread(
            target=self._read, args=(process,), daemon=True, name="training-output"
        )
        self.reader.start()

    def _read(self, process):
        failure = initial = None
        graph_fallback = None
        started = time.monotonic()
        for line in process.stdout:
            try:
                data = json.loads(line)
            except (ValueError, TypeError):
                with self.lock:
                    self.logs.append(line.rstrip()[:2000])
                continue
            if not isinstance(data, dict):
                continue
            now = time.time()
            with self.lock:
                if self.process is not None and self.process is not process:
                    continue
                if data.get("event") == "started":
                    self.trainer_pid = data.get("pid")
                    driver = data.get("backend")
                    self.gpu_sampler = {
                        "cuda": cuda.sample_gpu, "rocm": rocm.sample_gpu, "xpu": xpu.sample_gpu,
                    }.get(driver)
                    if driver:
                        framework = f"JAX {data.get('jax_version')}" if driver == "tpu" else f"PyTorch {data.get('torch_version')}"
                        self.logs.append(
                            f"计算后端 {driver} · {framework} · {data.get('graph_mode')}"
                            + (" · BF16 兼容执行" if data.get("bf16_mode") == "compatible" else "")
                        )
                    initial = dict(updates=data.get("updates", 0), completed=data.get("completed", 0))
                    started = time.monotonic()
                    self.config = data["config"]
                    if "curriculum" in data:
                        self.stats["curriculum"] = data["curriculum"]
                    if self.state == "starting":
                        self.state, self.message = "running", "训练已启动。"
                        self.logs.append(
                            datetime.now().strftime("%H:%M:%S ") + self.message
                        )
                if data.get("graph_fallback") and data["graph_fallback"] != graph_fallback:
                    graph_fallback = data["graph_fallback"]
                    self.logs.append(f"已回退 Eager · {graph_fallback}")
                if data.get("event") == "memory_guard":
                    failure = data.get("failure_kind")
                    self.message = data["error"] + "，已终止训练。详情见 failed-memory.json。"
                    if self.last_status and self.stats.get("error"):
                        self.message = self.stats["error"] + "。 " + self.message
                    self.stats.update(status="failed", memory=data["memory"], error=self.message)
                    self.logs.append(self.message)
                    continue
                if data.get("event") == "device_failure":
                    failure = data.get("failure_kind")
                    self.message = data["error"]
                    self.stats.update(status="failed", error=self.message)
                    self.logs.append(self.message)
                    continue
                if data.get("event") == "configured":
                    self.config = data["config"]
                    self.state, self.message = (
                        "running",
                        "参数已生效，内存回放与在途棋局继续使用。",
                    )
                    self.revision += 1
                elif data.get("event") == "config_error":
                    self.state, self.message = "running", data["message"]
                    self.revision += 1
                if "status" in data:
                    if self.rate_base and data["status"] == "running":
                        previous_time, previous = self.rate_base
                        elapsed = now - previous_time
                        self.rates = {
                            key: max(0, data.get(counter, 0) - previous.get(counter, 0))
                            / max(elapsed, 0.001)
                            for key, counter in (
                                ("cps", "commands"),
                                ("sps", "trained_samples"),
                                ("ups", "updates"),
                            )
                        }
                    self.rate_base = (now, data)
                    self.last_status, self.stats = now, data
                    if data["status"] == "failed":
                        failure = data.get("failure_kind")
                        self.message = data.get("error", "训练异常退出")
                        self.logs.append(self.message)
        code = process.wait()
        process.stdout.close()
        process.stdin.close()
        mirror_to_flush = None
        recover_args = None
        with self.lock:
            if self.process is not None and self.process is not process:
                return
            self.process = None
            self._point({})
            config, self.restart = self.restart, None
            self.revision += 1
            if code == 0 and config and not self.closing.is_set():
                self._launch(self.name, config, True)
                return
            stopping = self.state in ("stopping", "restarting") or self.closing.is_set()
            self.state = "saved" if code == 0 else "error"
            detail = self.stats.get("error") or (self.logs[-1] if self.logs else "查看运行记录定位原因。")
            self._notice("已保存，可继续训练。" if code == 0 else f"训练退出（代码 {code}）。{detail}")
            mirror_to_flush = self._mirror
            # 只接受本次子进程发出的分类。旧文件、退出码、堆栈文字都不授权重启。
            if (
                code
                and not stopping
                and not config
                and failure in ("cuda", "cuda_stall")
                and self.config["device"] != "cpu"
            ):
                path = self.directory(self.name)
                if not (path / "STOP").exists():
                    if not (path / "checkpoint.pt").is_file():
                        self._notice("缺少完整检查点，自动恢复已停止。")
                    else:
                        cancel = self.recovery_cancel = threading.Event()
                        self.state = "recovering"
                        recover_args = (path, cancel, initial, started, detail)
        if mirror_to_flush is not None:
            # 在锁外异步刷盘，避免 Drive FUSE 写大检查点时卡住控制台轮询或控制接口。
            threading.Thread(
                target=mirror_to_flush.sync_once,
                name="haojie-backup-flush",
                daemon=True,
            ).start()
        if recover_args is not None:
            self._recover(*recover_args)

    def _notice(self, message):
        self.message = message
        self.logs.append(datetime.now().strftime("%H:%M:%S ") + message)

    def _recover(self, path, cancel, initial, started, detail):
        # 复用已回收训练进程的读线程。冷却及独立探测时不持控制锁，页面可随时取消。
        try:
            attempts = recovery.recent_restarts(path)
            recovery.record(path, "fault", detail)
            if attempts >= recovery.MAX_RESTARTS:
                raise RuntimeError("最近一小时已自动重启两次")
            if self.config["seconds"] and time.monotonic() - started + recovery.COOLDOWN >= self.config["seconds"]:
                raise RuntimeError("剩余训练时限不足以等待设备恢复")
            with self.lock:
                self._notice(f"检测到 GPU 故障，{recovery.COOLDOWN} 秒后检查设备与保存点。")
            deadline = time.monotonic() + recovery.COOLDOWN
            while not recovery.cancelled(path, cancel):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                cancel.wait(min(left, .25))
            report = None
            if not recovery.cancelled(path, cancel):
                with self.lock:
                    self._notice("正在独立进程中检查保存点和 GPU 计算。")
                report = recovery.probe(path, self.config, cancel)
            with self.lock:
                if not report or self.closing.is_set() or recovery.cancelled(path, cancel):
                    self.state = "saved"
                    self._notice("自动恢复已取消，保留最近的完整检查点。")
                    recovery.record(path, "cancel", self.message)
                else:
                    config = recovery.remaining(self.config, initial, report, time.monotonic() - started)
                    message = (f"GPU 探测通过，从第 {report['updates']:,} 步自动续训"
                               f"（本小时第 {attempts + 1} 次）。")
                    # 在拉起前记账，启动失败、刷新页面或重开控制台均不会重置额度。
                    recovery.record(path, "restart", message)
                    self._notice(message)
                    self._launch(self.name, config, True, automatic=True)
                self.recovery_cancel = None
                self.revision += 1
        except Exception as error:
            with self.lock:
                self.recovery_cancel = None
                self.revision += 1
                self.state = "error"
                self._notice(f"自动恢复已停止。{error}")
                try:
                    recovery.record(path, "blocked", self.message)
                except OSError:
                    pass

    def _point(self, values):
        self.sequence += 1
        self.history.append(
            dict(id=self.sequence, t=time.time(), gap=not bool(values), **values)
        )

    def _sample_loop(self):
        while not self.closing.wait(5):
            with self.lock:
                process = self.process
                trainer_pid = self.trainer_pid
                gpu_sampler = self.gpu_sampler
                if process is None or process.poll() is not None:
                    continue
            resources = {}
            try:
                parent = psutil.Process(process.pid)
                live = {p.pid: p for p in [parent, *parent.children(recursive=True)]}
                initial = not self.processes
                self.processes = {
                    pid: self.processes.get(pid, p) for pid, p in live.items()
                }
                resources["cpu"] = sum(
                    p.cpu_percent() for p in self.processes.values()
                ) / cpu_limit()
                if initial:
                    resources["cpu"] = None
                resources["ram"] = (
                    sum(p.memory_info().rss for p in self.processes.values()) / 1024**3
                )
                # 即使协调线程已卡在原生调用，仍对实际训练进程独立采样，跳过 venv 启动器。
                if trainer_pid in live:
                    memory = sample(live[trainer_pid])
                    if memory["private"] is not None:
                        resources["private"] = memory["private"] / 1024**3
                    if memory["commit_free"] is not None:
                        resources["commit_free"] = memory["commit_free"] / 1024**3
            except (OSError, psutil.Error):
                pass
            try:
                if gpu_sampler is not None:
                    resources.update(gpu_sampler())
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
                pass
            with self.lock:
                if process is not self.process or process.poll() is not None:
                    continue
                fresh = (
                    self.last_status
                    and time.time() - self.last_status <= 15
                    and self.state == "running"
                )
                profile = self.stats.get("runtime_profile")
                if fresh:
                    resources.update(self.rates)
                    resources.update(self.stats.get("device_load", {}))
                    resources["replay"] = self.stats.get("replay_bytes", 0) / 1024**3
                    if profile:
                        # 设备读数与状态上报不同时。跨过采样时刻的两份状态才能用于判断进度。
                        resources.update(
                            status_time=self.last_status,
                            commands=self.stats.get("commands"),
                            updates=self.stats.get("updates"),
                        )
                    if self.stats.get("updates") != self.loss_update:
                        loss = self.stats.get("loss", {})
                        resources.update(
                            policy=loss.get("policy"),
                            value=loss.get("value"),
                            aux=loss.get("auxiliary"),
                        )
                        self.loss_update = self.stats.get("updates")
                self._point(resources)
                if not profile or not self.name:
                    continue
                path = self.directory(self.name) / "profile-resources.jsonl"
                point = self.history[-1]
                record = dict(session=profile["session"], time=point["t"])
                for key in (
                    "cpu", "gpu", "gpu_watts", "vram_busy", "vram_bandwidth",
                    "ram", "vram", "cps", "sps", "ups", "mean_batch", "status_time", "commands", "updates",
                ):
                    if point.get(key) is not None:
                        record[key] = point[key]
            # 资源采样单独写入，不在控制锁内等待磁盘。
            error = append_sample(path, record)
            with self.lock:
                if process is self.process and error != self.resource_error:
                    self.resource_error = error
                    if error:
                        self.logs.append(f"资源采样写入失败：{error}")

    def close(self):
        self.closing.set()
        with self.lock:
            self.restart = None
            if self.recovery_cancel:
                self.recovery_cancel.set()
            process = self.process
            if process and process.poll() is None:
                (self.directory(self.name) / "STOP").touch()
        if process:
            process.wait(timeout=60)
        if self.reader:
            self.reader.join(timeout=5)
        self.sampler.join(timeout=5)
        self._stop_mirror()
