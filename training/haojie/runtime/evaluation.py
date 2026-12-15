"""冻结评测双方和种子，在训练期间共用 GPU 所有者，停止时交接剩余对局。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import threading

import psutil

from .config import Config, SEARCH_VERSION

SCHEDULED_OPPONENTS = ("easy", "medium", "hard")


def _pending_rounds(root):
    # 旧版已开打的镜像对保留原记录，不能反复占住历史评测队首。
    for path in sorted(root.glob("round-*/round.json")):
        status = json.loads(path.with_name("status.json").read_text(encoding="utf-8"))
        if status["state"] == "queued" and (
            not status.get("completed") or status.get("search_version") == SEARCH_VERSION
        ):
            yield path, status


def _current_round(root):
    try:
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if status["state"] in ("starting", "running"):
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
                state="failed", error="评测进程已退出，查看本轮 process.log。"
            )
    return status


def read_evaluation(directory, folder="evaluations"):
    root = Path(directory) / folder
    status = _current_round(root)
    if folder == "history-evaluations":
        pending = 0
        for _, item in _pending_rounds(root):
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


def launch_round(directory, manifest, following=()):
    from .storage import atomic_json

    status = round_status(directory, manifest, "starting")
    atomic_json(directory / "status.json", status)
    atomic_json(directory.parent / "status.json", status)
    # 停机交接的轮次使用同一个子进程，按冻结顺序续跑。
    with (directory / "process.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-B",
                "-m",
                "training.haojie",
                "evaluate-round",
                "--directory",
                str(directory),
                *[item for other in following for item in ("--next", str(other))],
            ],
            cwd=Path(__file__).resolve().parents[3],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )
    atomic_json(
        directory / "process.json",
        {
            "pid": process.pid,
            "process_created": psutil.Process(process.pid).create_time(),
        },
    )
    return process


class SharedRounds:
    """训练期间用同一 GPU 所有者服务两种评测，停机时交接已冻结且尚未完成的轮次。"""

    def __init__(self, local, config=None):
        self.local = local
        self.config = config or Config()
        self.owner_seconds = 0.
        self.batches = 0
        self.last_end = self.last_cost = 0.
        self.stopping = threading.Event()
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haojie-evaluation"
        )
        self.jobs = []
        self.lock = threading.Lock()

    def charge(self, op, started):
        # 由设备线程在完成同步回复后记账，不计排队、手工 AI 思考或写棋谱时间。
        self.last_end = time.perf_counter()
        self.last_cost = self.last_end - started
        self.owner_seconds += self.last_cost
        self.batches += int(op == "round_infer")

    def wait_for_budget(self):
        # 只等待评测线程，取原生批之前即可被停机唤醒。空闲时不积攒突发额度。
        while not self.stopping.is_set():
            rest = self.last_cost * (1 / self.config.evaluation_share - 1)
            remaining = self.last_end + rest - time.perf_counter()
            if remaining <= 0:
                return True
            self.stopping.wait(min(remaining, .1))
        return False

    def launch(self, directory, manifest):
        from ..evaluation import evaluate_round

        with self.lock:
            self.jobs = [job for job in self.jobs if not job[2].done()]
            future = self.worker.submit(evaluate_round, directory, self)
            self.jobs.append((directory, manifest, future))
        return RoundHandle(future)

    def close(self):
        self.stopping.set()
        self.worker.shutdown(wait=True)
        pending = [
            (p, m) for p, m, f in self.jobs if f.exception() is None and not f.result()
        ]
        if pending:
            launch_round(*pending[0], following=[p for p, _ in pending[1:]])


class RoundHandle:
    def __init__(self, future):
        self.future = future

    def poll(self):
        return 0 if self.future.done() else None


class EvaluationSchedule:
    def __init__(self, directory, config, shared=None):
        self.shared = shared
        self.directory = Path(directory)
        self.config = config
        previous = read_evaluation(directory)
        self.round_index = previous.get("round_index", 0) if previous else 0
        self.next_at = (
            previous["started_at"] + config.evaluation_seconds if previous else None
        )
        self.snapshot = self.launch = self.process = None
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="evaluation-launch"
        )

    def tick(self, local):
        if not self.config.evaluation_seconds:
            return
        try:
            if self.launch is not None:
                if not self.launch.done():
                    return
                self.process = self.launch.result()
                self.launch = None
            if self.snapshot is not None:
                if self.snapshot.done():
                    frozen = self.snapshot.result()
                    self.snapshot = None
                    self.launch = self.writer.submit(self.start, frozen)
                return
            now = time.time()
            if self.next_at is None:
                self.next_at = now + self.config.evaluation_seconds
            if now < self.next_at:
                return
            previous = read_evaluation(self.directory)
            other = _current_round(self.directory / "history-evaluations")
            if other and other["state"] in ("starting", "running"):
                self.next_at = now + 5
                return
            if (self.process is not None and self.process.poll() is None) or (
                previous and previous["state"] in ("starting", "running")
            ):
                self.next_at = now + 5
                return
            self.next_at = now + self.config.evaluation_seconds
            self.snapshot = local.submit("evaluation")
        except Exception as error:
            from .storage import atomic_json

            self.snapshot = self.launch = None
            self.next_at = time.time() + self.config.evaluation_seconds
            path = self.directory / "evaluations"
            path.mkdir(exist_ok=True)
            atomic_json(
                path / "status.json",
                {
                    "state": "failed",
                    "started_at": time.time(),
                    "error": str(error),
                },
            )

    def start(self, frozen):
        import torch
        from .storage import atomic_json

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
        return (
            self.shared.launch(directory, manifest)
            if self.shared
            else launch_round(directory, manifest)
        )

    def close(self):
        # 只等小型权重文件和进程启动完成，不等待对弈。
        self.writer.shutdown(wait=True)


class HistoryEvaluationSchedule:
    """归档时冻结双方，逐轮执行；尚未开始的轮次保留在磁盘，续训后接着排队。"""

    def __init__(self, directory, config, shared=None):
        self.shared = shared
        self.directory = Path(directory)
        self.config = config
        self.root = self.directory / "history-evaluations"
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="history-evaluation"
        )
        self.preparing = []
        self.process = None
        self.next_at = 0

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
        atomic_json(
            job / "status.json", {**manifest, "state": "queued", "round": job.name}
        )
        # 清单最后写入，排队读取者只会看到已冻结完整的轮次。
        atomic_json(job / "round.json", manifest)

    def tick(self):
        from .storage import atomic_json

        try:
            for future in list(self.preparing):
                if future.done():
                    self.preparing.remove(future)
                    future.result()
            if time.time() < self.next_at:
                return
            self.next_at = time.time() + 5
            previous = _current_round(self.root)
            other = read_evaluation(self.directory)
            if other and other["state"] in ("starting", "running"):
                return
            if (self.process is not None and self.process.poll() is None) or (
                previous and previous["state"] in ("starting", "running")
            ):
                return
            for path, _ in _pending_rounds(self.root):
                manifest = json.loads(path.read_text(encoding="utf-8"))
                self.process = (
                    self.shared.launch(path.parent, manifest)
                    if self.shared
                    else launch_round(path.parent, manifest)
                )
                return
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
        self.next_at = 0
        self.tick()
