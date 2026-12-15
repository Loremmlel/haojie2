"""定时与归档评测只在本次训练内排队，设备和停机信号由同一所有者管理。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time
import threading

import psutil

from .config import Config, SEARCH_VERSION

SCHEDULED_OPPONENTS = ("easy", "medium", "hard")


def _pending_rounds(root):
    # 旧轮次仅供查阅。进程崩溃遗留的队列不计入本次训练。
    for path in sorted(root.glob("round-*/round.json")):
        status = json.loads(path.with_name("status.json").read_text(encoding="utf-8"))
        if status["state"] == "queued" and "pid" in status:
            try:
                if psutil.Process(status["pid"]).create_time() == status["process_created"]:
                    yield status
            except psutil.Error:
                continue


def _current_round(root):
    try:
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if status["state"] in ("starting", "running", "queued") and "pid" in status:
        owner = root / status["round"] / "process.json"
        process = (
            json.loads(owner.read_text(encoding="utf-8")) if owner.exists() else status
        )
        try:
            alive = (
                psutil.Process(process["pid"]).create_time()
                == process["process_created"]
            )
        except psutil.Error:
            alive = False
        if not alive:
            status.update(
                state="failed", current=None, error="评测进程已退出，已完成的棋局仍保留。"
            )
    return status


def read_evaluation(directory, folder="evaluations"):
    root = Path(directory) / folder
    status = _current_round(root)
    if folder == "history-evaluations":
        pending = 0
        for item in _pending_rounds(root):
            pending += 1
            if status is None:
                status = item
        if status is not None:
            status["pending"] = pending
    return status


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
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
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

    def launch(self, directory):
        from ..evaluation import evaluate_round

        return self.worker.submit(evaluate_round, directory, self)

    def close(self):
        self.stopping.set()
        self.worker.shutdown(wait=True)


class EvaluationSchedule:
    def __init__(self, directory, config, shared):
        self.shared = shared
        self.directory = Path(directory)
        self.config = config
        previous = read_evaluation(directory)
        # 轮号只用于轮换种子，停训时间不抵扣新会话的间隔。
        self.round_index = previous.get("round_index", 0) if previous else 0
        self.next_at = time.monotonic() + config.evaluation_seconds
        self.snapshot = self.launch = self.running = None
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="evaluation-launch"
        )

    def tick(self, local):
        if not self.config.evaluation_seconds or self.shared.stopping.is_set():
            return
        try:
            if self.launch is not None:
                if not self.launch.done():
                    return
                self.running = self.launch.result()
                self.launch = None
            if self.running is not None:
                if not self.running.done():
                    return
                # 轮内故障已由评测线程写入本轮状态，不能污染训练。
                self.running = None
            if self.snapshot is not None:
                if self.snapshot.done():
                    frozen = self.snapshot.result()
                    self.snapshot = None
                    self.launch = self.writer.submit(self.start, frozen)
                return
            now = time.monotonic()
            if now < self.next_at:
                return
            previous = read_evaluation(self.directory)
            if previous and previous["state"] in ("starting", "running"):
                self.next_at = now + 5
                return
            self.next_at = now + self.config.evaluation_seconds
            self.snapshot = local.submit("evaluation")
        except Exception as error:
            from .storage import atomic_json

            self.snapshot = self.launch = None
            self.next_at = time.monotonic() + self.config.evaluation_seconds
            path = self.directory / "evaluations"
            path.mkdir(exist_ok=True)
            atomic_json(
                path / "status.json",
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
        atomic_json(directory.parent / "status.json", status)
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
        atomic_json(job / "status.json", round_status(job, manifest, "queued"))
        atomic_json(job / "round.json", manifest)
        self.shared.launch(job)

    def tick(self):
        from .storage import atomic_json

        try:
            for future in list(self.preparing):
                if future.done():
                    self.preparing.remove(future)
                    future.result()
        except Exception as error:
            self.root.mkdir(exist_ok=True)
            atomic_json(
                self.root / "status.json",
                {
                    "kind": "history",
                    "state": "failed",
                    "started_at": time.time(),
                    "error": str(error),
                },
            )

    def close(self):
        self.writer.shutdown(wait=True)
        self.tick()
