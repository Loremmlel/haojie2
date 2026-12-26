"""浏览器之外持有训练进程、观测历史和保存重启状态。"""

from collections import deque
from datetime import datetime
import json
import math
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
from ..runtime.evaluation import read_evaluation
from ..runtime.config import HOT_FIELDS, resume_settings
from ..runtime.memory_guard import sample
from ..runtime.profile_log import append_sample
from ..runtime.status import parse_status


class Controller:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.process = None
        self.trainer_pid = None
        self.reader = None
        self.name = None
        self.config = defaults()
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
        self.resource_error = None
        self.sampler = threading.Thread(
            target=self._sample_loop, daemon=True, name="training-monitor"
        )
        self.sampler.start()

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
                self.config = defaults()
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
                    self.name and (self.directory(self.name) / "checkpoint.pt").is_file()
                ),
                history=history,
                # 序号在切换目录后仍递增。前端可据此丢弃清空或环形淘汰的旧点。
                history_start=self.history[0]["id"] if self.history else self.sequence + 1,
                sequence=self.sequence,
                logs=list(self.logs),
                runs=self.runs(),
                cpu_count=psutil.cpu_count(),
                memory_gib=round(psutil.virtual_memory().total / 1024**3, 1),
            )
        # 评测进度只在轮询时读取，不占控制锁，也不影响已下发命令的回执。
        if include_evaluation:
            path = self.directory(result["run"]) if result["run"] else None
            result["evaluation"] = read_evaluation(path) if path else None
            result["history_evaluation"] = read_evaluation(path, "history-evaluations") if path else None
        return result

    def control(self, action, name=None, config=None, revision=None, session=None, since=0):
        with self.lock:
            if self.closing.is_set():
                raise ValueError("训练台正在关闭")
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
                    status = parse_status((path / "status.json").read_text(encoding="utf-8"))
                except FileNotFoundError:
                    raise ValueError("缺少 status.json，控制台无法读取配置。可通过命令行 --resume 恢复检查点。") from None
                self.config = validate({}, resume_settings(status))
                self.name, self.stats = name, status
                self.history.clear()
                self.logs.clear()
                if not (path / "checkpoint.pt").is_file():
                    self.state, self.message = "error", "已读取训练记录，但该目录缺少完整恢复点。"
                elif status.get("status") == "failed":
                    self.state = "error"
                    self.message = f"上次训练异常，续训以最近恢复点为准。{status.get('error') or ''}"
                else:
                    self.state, self.message = "saved", "已选择训练，可从最近恢复点继续。"
            elif action in ("start", "resume"):
                if alive:
                    raise ValueError("已有训练进程运行")
                resume = action == "resume"
                name = self.name if resume else name
                if resume and not name:
                    raise ValueError("先选择需要继续的训练")
                values = validate(config or {}, self.config if resume else None)
                path = self.directory(name)
                if resume:
                    if not (path / "checkpoint.pt").is_file():
                        raise ValueError("该训练尚无完整恢复点")
                elif path.exists():
                    raise ValueError("训练名称已存在，请换一个名称或选择继续训练")
                else:
                    path.mkdir()
                try:
                    self._launch(name, values, resume)
                except OSError:
                    if not resume and self.process is None:
                        try:
                            path.rmdir()  # 只撤回本次创建且仍为空的目录。
                        except OSError:
                            pass
                    raise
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
                    if not self._send(changes):
                        raise ValueError("训练进程已退出，请等待收尾后再修改参数")
                    self.state, self.message = (
                        "updating",
                        "正在更新运行中的训练参数。",
                    )
                else:
                    # 只向本次启动的子进程发送。即使它在检查后退出，也不会误停接管目录的写者。
                    if not self._send({"action": "stop"}) and values is not None:
                        raise ValueError("训练进程已退出，请等待收尾后再修改参数")
                    self.restart = values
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

    def _send(self, command):
        process = self.process
        if process.poll() is not None:
            return False
        try:
            process.stdin.write(json.dumps(command) + "\n")
            process.stdin.flush()
        except (OSError, ValueError):
            if process.poll() is not None:
                return False
            raise
        return True

    def _stop_on_close(self):
        if self.state in ("stopping", "restarting"):
            return
        try:
            self._send({"action": "stop"})
            self.state = "stopping"
        except (OSError, ValueError) as error:
            self._notice(f"未能向训练进程发送停止请求：{error}")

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
        for key, value in config.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        env.setdefault("HAOJIE_PROFILE", "sample")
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
        if not resume:
            self.history.clear()
            self.logs.clear()
            self.stats = {}
        self.resource_error = None
        self.stats.pop("runtime_profile", None)
        self.stats.pop("error", None)
        self.stats.pop("failure_kind", None)
        self.process, self.name, self.config = process, name, config
        self.trainer_pid = None
        self.state, self.message = "starting", "正在加载训练环境和模型…"
        self.logs.append(
            datetime.now().strftime("%H:%M:%S ")
            + f"{'继续' if resume else '开始'}训练：{config['workers']} 个线程 × {config['games_per_worker']} 局，学习批量 {config['batch']}。"
        )
        self.last_status = self.rate_base = None
        self.rates = {}
        self.loss_update = None
        self.processes = {}
        self.reader = threading.Thread(
            target=self._read, args=(process,), daemon=True, name="training-output"
        )
        self.reader.start()

    def _read(self, process):
        failure = initial = stop_error = None
        started = time.monotonic()
        for line in process.stdout:
            try:
                data = parse_status(line)
            except ValueError as error:
                with self.lock:
                    if line.lstrip().startswith("{") and not isinstance(error, json.JSONDecodeError):
                        self.logs.append(f"已忽略异常训练上报：{error}")
                    else:
                        self.logs.append(line.rstrip()[:2000])
                continue
            now = time.time()
            with self.lock:
                if self.process is not None and self.process is not process:
                    continue
                if data.get("event") == "writer_ready":
                    self.trainer_pid = data["pid"]
                    if self.closing.is_set():
                        self._stop_on_close()
                    continue
                if data.get("event") == "started":
                    self.trainer_pid = data.get("pid")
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
                if data.get("event") == "stop_error":
                    stop_error = data["message"]
                    self.restart = None
                    self.state = "stopping"
                    self._notice(stop_error)
                    self.revision += 1
                    continue
                if data.get("event") in ("configured", "config_error"):
                    if data["event"] == "configured":
                        self.config = data["config"]
                        message = "参数已生效，内存回放与在途棋局继续使用。"
                    else:
                        message = data["message"]
                    # 关闭时先前热调的回执可能晚到，不应再把控制台切回运行中。
                    if not self.closing.is_set():
                        self.state, self.message = "running", message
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
        try:
            process.stdin.close()
        except OSError:
            pass  # 退出竞争下未送达的管道数据可能在关闭时再次报错，仍须完成进程收尾。
        with self.lock:
            if self.process is not None and self.process is not process:
                return
            self.process = None
            self._point({})
            config, self.restart = self.restart, None
            self.revision += 1
            if code == 0 and config and not self.closing.is_set():
                try:
                    self._launch(self.name, config, True)
                except (OSError, ValueError) as error:
                    self.state = "error"
                    self._notice(f"已保存，但重启训练失败：{error}")
                return
            stopping = self.state in ("stopping", "restarting") or self.closing.is_set()
            self.state = "saved" if code == 0 else "error"
            detail = self.stats.get("error") or (self.logs[-1] if self.logs else "查看运行记录定位原因。")
            if code == 0:
                self._notice("已保存，可继续训练。" + (stop_error or ""))
            else:
                self._notice(f"训练退出（代码 {code}）。{detail}")
            # 只接受本次子进程发出的分类。旧文件、退出码、堆栈文字都不授权重启。
            if (not code or stopping or config or failure not in ("cuda", "cuda_stall")
                    or self.config["device"] != "cuda"):
                return
            path = self.directory(self.name)
            if (path / "STOP").exists():
                return
            if not (path / "checkpoint.pt").is_file():
                self._notice("缺少完整检查点，自动恢复已停止。")
                return
            cancel = self.recovery_cancel = threading.Event()
            self.state = "recovering"
        self._recover(path, cancel, initial, started, detail)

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
                self._notice(f"检测到 CUDA 故障，{recovery.COOLDOWN} 秒后检查设备与保存点。")
            deadline = time.monotonic() + recovery.COOLDOWN
            while not recovery.cancelled(path, cancel):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                cancel.wait(min(left, .25))
            report = None
            if not recovery.cancelled(path, cancel):
                with self.lock:
                    self._notice("正在独立进程中检查保存点和 CUDA 计算。")
                report = recovery.probe(path, self.config, cancel)
            with self.lock:
                if not report or self.closing.is_set() or recovery.cancelled(path, cancel):
                    self.state = "saved"
                    self._notice("自动恢复已取消，保留最近的完整检查点。")
                    recovery.record(path, "cancel", self.message)
                else:
                    config = recovery.remaining(self.config, initial, report, time.monotonic() - started)
                    message = (f"CUDA 探测通过，从第 {report['updates']:,} 步自动续训"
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
                processes = self.processes
                if process is None or process.poll() is not None:
                    continue
            resources = {}
            try:
                parent = psutil.Process(process.pid)
                live = {p.pid: p for p in [parent, *parent.children(recursive=True)]}
                initial = not processes
                processes = {pid: processes.get(pid, p) for pid, p in live.items()}
                resources["cpu"] = sum(
                    p.cpu_percent() for p in processes.values()
                ) / (psutil.cpu_count() or 1)
                if initial:
                    resources["cpu"] = None
                resources["ram"] = (
                    sum(p.memory_info().rss for p in processes.values()) / 1024**3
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
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,utilization.memory,power.draw",
                        "--format=csv,noheader,nounits",
                        "-i",
                        "0",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                # 显存忙碌率按读写时间计。功率等字段缺测时仍保留其余读数和真实的零值。
                fields = ("gpu", "vram", "vram_busy", "gpu_watts")
                for key, raw in zip(fields, result.stdout.strip().split(",")):
                    try:
                        value = float(raw)
                    except ValueError:
                        continue
                    if math.isfinite(value) and value >= 0 and (key not in ("gpu", "vram_busy") or value <= 100):
                        resources[key] = value / 1024 if key == "vram" else value
            except (OSError, subprocess.SubprocessError):
                pass
            with self.lock:
                if process is not self.process or process.poll() is not None:
                    continue
                self.processes = processes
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
                    "cpu", "gpu", "gpu_watts", "vram_busy",
                    "ram", "vram", "cps", "sps", "mean_batch", "status_time", "commands", "updates",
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
            # 启动过程中，目录可能仍属另一进程。若尚无回执，读线程会在取得锁后补发停止。
            if process and self.trainer_pid is not None:
                self._stop_on_close()
        if process:
            process.wait(timeout=60)
        if self.reader:
            self.reader.join(timeout=5)
        self.sampler.join(timeout=5)
