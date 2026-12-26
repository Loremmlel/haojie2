"""定时与归档评测只在本次训练内排队，设备和停机信号由同一所有者管理。"""

from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import time
import threading

import psutil

from .config import Config, SEARCH_VERSION

SCHEDULED_OPPONENTS = ("easy", "medium", "hard")


def _read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_nonfinite)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 应为对象")
    return value


def _nonfinite(value):
    raise ValueError(f"评测数据含非有限值 {value}")


def _last_index(root, previous):
    # 手工补赛可能把旧轮次置顶。只在启动时核对小清单，不在控制台轮询时扫描历史。
    index = (previous or {}).get("round_index", 0)
    try:
        for path in root.glob("round-*/round.json"):
            try:
                value = _read_object(path).get("round_index")
                if type(value) is int:
                    index = max(index, value)
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return index


def _current_round(root):
    try:
        status = _read_object(root / "status.json")
    except FileNotFoundError:
        return None
    if type(status.get("round_index", 0)) is not int:
        raise ValueError("轮号无效")
    name = status.get("round", "")
    if not isinstance(name, str) or (name and (not name.startswith("round-") or Path(name).name != name)):
        raise ValueError("轮次目录无效")
    active = status["state"] in ("starting", "running", "queued")
    if (active or status.get("pending")) and "pid" in status:
        owner = root / name / "process.json"
        process = _read_object(owner) if owner.exists() else status
        try:
            alive = (
                psutil.Process(process["pid"]).create_time()
                == process["process_created"]
            )
        except psutil.Error:
            alive = False
        if not alive:
            status["pending"] = 0
            if active:
                status.update(
                    state="failed", current=None, error="评测进程已退出，已完成的棋局仍保留。"
                )
    if status.get("completed") and "results" not in status and name:
        # 账本先刷盘，随后才发布完成行数。不要读取并发写入中的下一行。
        with (root / name / "results.jsonl").open(encoding="utf-8") as stream:
            status["results"] = [json.loads(line, parse_constant=_nonfinite)
                                 for line in islice(stream, status["completed"])]
        if len(status["results"]) != status["completed"]:
            raise ValueError("账本行数少于已完成局数")
    return status


def read_evaluation(directory, folder="evaluations"):
    # 这里只降级观测；指定轮次实际补赛仍须严格读取清单和账本。
    try:
        return _current_round(Path(directory) / folder)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        return dict(state="failed", started_at=time.time(), error=f"读取评测状态失败，{error}")


def publish_round(root, status):
    """补赛与训练可并行计算不同轮次，只串行化共用状态的比较与替换。"""
    from .memory_guard import writer_lock
    from .storage import atomic_json

    path = root / "status.json"
    with writer_lock(root / ".publication.lock", timeout=5):
        try:
            # 只读状态文件，不在发布锁内回读整轮账本。
            previous = _read_object(path)
        except (FileNotFoundError, ValueError):
            previous = {}
        if previous.get("round") != status.get("round"):
            started = previous.get("started_at")
            if type(started) in (int, float) and started > status["started_at"]:
                return
            if started == status.get("started_at"):
                # 两轮起始时间相同时按纳秒目录号决定先后。
                old = str(previous.get("round", "")).removeprefix("round-")
                new = str(status.get("round", "")).removeprefix("round-")
                if old.isdecimal() and new.isdecimal() and int(old) > int(new):
                    return
        atomic_json(path, status)


def new_round_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.time_ns()
    while True:
        directory = root / f"round-{stamp}"
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            stamp += 1


def round_results(directory):
    path = directory / "results.jsonl"
    return (
        [json.loads(line, parse_constant=_nonfinite) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


def round_status(directory, manifest, state):
    results = round_results(directory)
    return {
        **manifest,
        "state": state,
        "round": directory.name,
        "pid": os.getpid(),
        "process_created": psutil.Process().create_time(),
        "results": results,
        "completed": len(results),
        "total": manifest["games"] * len(manifest.get("opponents", SCHEDULED_OPPONENTS)),
    }


class SharedRounds:
    """两类冻结评测共用一个串行队列。停止后只完成写盘，不再请求新的推理。"""

    def __init__(self, local, config=None):
        self.local = local
        self.config = config or Config()
        self.owner_seconds = 0.
        self.batches = 0
        self.last_end = self.last_cost = 0.
        self.carry = 0.
        self.stopping = threading.Event()
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haojie-evaluation"
        )

    def charge(self, op, started):
        # 由设备线程在完成同步回复后记账，不计排队、手工 AI 思考或写棋谱时间。
        # 上次多等的时间抵扣后续批次等待，最多结转 50 ms。跨轮或长时间空闲不攒额度。
        if self.last_cost and started - self.last_end < 1:
            self.carry = max(-.05, self._remaining(started))
        else:
            self.carry = 0.
        self.last_end = time.perf_counter()
        self.last_cost = self.last_end - started
        self.owner_seconds += self.last_cost
        self.batches += int(op == "round_infer")

    def _remaining(self, now):
        share = self.config.evaluation_share
        if share == 1:
            return 0.
        return self.last_cost * (1 / share - 1) + self.carry - (now - self.last_end)

    def budget_delay(self):
        return max(0., self._remaining(time.perf_counter()))

    def wait_for_budget(self):
        # 仅冻结权重载入前没有可处理的命令记录。
        while not self.stopping.is_set():
            remaining = self.budget_delay()
            if remaining < 1e-6:
                return True
            self.stopping.wait(min(remaining, .1))
        return False

    def launch(self, directory, publish=None):
        from ..evaluation import evaluate_round

        return self.worker.submit(evaluate_round, directory, self, publish)

    def close(self):
        self.stopping.set()
        self.worker.shutdown(wait=True)


class EvaluationSchedule:
    def __init__(self, directory, config, shared):
        self.shared = shared
        self.directory = Path(directory)
        self.config = config
        # 轮号只用于轮换种子，停训时间不抵扣新会话的间隔。
        self.round_index = (_last_index(self.directory / "evaluations", read_evaluation(directory))
                            if config.evaluation_seconds else 0)
        self.next_at = time.monotonic() + config.evaluation_seconds
        self.snapshot = self.launch = self.running = None
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="evaluation-launch"
        )

    def tick(self, local):
        interval = self.config.evaluation_seconds
        if not interval or self.shared.stopping.is_set():
            return
        try:
            if self.launch is not None and self.launch.done():
                self.running = self.launch.result()
                self.launch = None
            if self.running is not None and self.running.done():
                # 轮内故障已由评测线程写入本轮状态，不能污染训练。
                self.running = None
            if self.snapshot is not None and self.snapshot.done():
                frozen = self.snapshot.result()
                self.snapshot = None
                self.launch = self.writer.submit(self.start, frozen)
            now = time.monotonic()
            if now < self.next_at:
                return
            busy = self.snapshot is not None or self.launch is not None or self.running is not None
            previous = None if busy else read_evaluation(self.directory)
            if busy or (previous and previous["state"] in ("starting", "queued", "running")):
                # 长轮次继续完成换边，跳过已错过的触发点。结束后不能立刻补发一轮。
                self.next_at = now + (interval - (now - self.next_at) % interval)
                return
            self.next_at = now + interval
            self.snapshot = local.submit("evaluation")
        except Exception as error:
            self.snapshot = self.launch = None
            self.next_at = time.monotonic() + interval
            path = self.directory / "evaluations"
            path.mkdir(exist_ok=True)
            publish_round(
                path,
                {
                    "state": "failed",
                    "round_index": self.round_index,
                    "started_at": time.time(),
                    "error": str(error),
                },
            )

    def start(self, frozen):
        import torch
        from .storage import atomic_json

        if self.shared.stopping.is_set():
            return None
        directory = new_round_directory(self.directory / "evaluations")
        checkpoint = directory / "model.pt"
        torch.save(frozen["model"], checkpoint)
        self.round_index += 1
        manifest = {
            "round_index": self.round_index,
            "search_version": SEARCH_VERSION,
            "version": frozen["version"],
            "started_at": time.time(),
            "seed": (self.config.seed ^ 0xE7A1) + self.round_index,
            "games": 4,
            "simulations": self.config.simulations,
            "value_temperature": self.config.value_temperature,
            "depth": self.config.depth,
            "max_commands": self.config.max_commands,
            "device": self.config.device,
        }
        atomic_json(directory / "round.json", manifest)
        status = round_status(directory, manifest, "queued")
        atomic_json(directory / "status.json", status)
        publish_round(directory.parent, status)
        return self.shared.launch(directory)

    def close(self):
        self.writer.shutdown(wait=True)


class HistoryEvaluationSchedule:
    """归档时冻结双方。只有本次会话的新归档可以进入设备队列。"""

    def __init__(self, directory, config, shared):
        self.shared = shared
        self.directory = Path(directory)
        self.config = config
        self.root = self.directory / "history-evaluations"
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="history-evaluation"
        )
        self.preparing = []
        self.waiting = set()
        self.current = None
        self.lock = threading.Lock()

    def publish(self, status):
        # 归档写线程和评测线程共用一个对外状态。新排队任务不能覆盖正在进行的轮次。
        with self.lock:
            if status["state"] == "queued":
                self.waiting.add(status["round"])
                if self.current and self.current["state"] in ("running", "queued"):
                    status = self.current
            else:
                self.waiting.discard(status.get("round"))
            self.current = dict(status, pending=len(self.waiting))
            publish_round(self.root, self.current)

    def enqueue(self, entries):
        trained = [e["version"] for e in entries if e["version"] > 0]
        if len(trained) < 2 or not self.config.history_evaluation_games:
            return
        version = trained[-1]
        opponents = list(dict.fromkeys([trained[0], trained[-2]]))
        # 把配置也冻结在归档时；稍后启动不受运行中参数修改影响。
        manifest = dict(
            kind="history",
            search_version=SEARCH_VERSION,
            version=version,
            opponents=opponents,
            started_at=time.time(),
            seed=(self.config.seed ^ 0xA17E) + version,
            games=self.config.history_evaluation_games,
            simulations=max(1, self.config.simulations),
            value_temperature=self.config.value_temperature,
            depth=self.config.depth,
            max_commands=self.config.max_commands,
            device=self.config.device,
        )
        self.preparing.append(self.writer.submit(self.prepare, manifest))

    def prepare(self, manifest):
        from .storage import atomic_json

        job = new_round_directory(self.root)
        for version, name in [(manifest["version"], "model.pt")] + [
            (v, f"opponent-{v}.pt") for v in manifest["opponents"]
        ]:
            shutil.copyfile(
                self.directory / "models" / f"model-{version:08d}.pt", job / name
            )
        status = round_status(job, manifest, "queued")
        atomic_json(job / "status.json", status)
        atomic_json(job / "round.json", manifest)
        self.publish(status)
        self.shared.launch(job, self.publish)

    def tick(self):
        try:
            for future in list(self.preparing):
                if future.done():
                    self.preparing.remove(future)
                    future.result()
        except Exception as error:
            self.root.mkdir(exist_ok=True)
            self.publish(dict(kind="history", state="failed", started_at=time.time(), error=str(error)))

    def close(self):
        self.writer.shutdown(wait=True)
        self.tick()
