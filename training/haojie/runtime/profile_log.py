"""按进程切分诊断区间，保留可与训练台时间轴核对的发布和保存事件。"""

from collections import Counter, deque
import json
import time
from uuid import uuid4

PROFILE_FILES = ("profile.jsonl", "profile-resources.jsonl")


def append_sample(path, record):
    try:
        if path.is_symlink():
            raise OSError(f"剖析日志不能是符号链接：{path}")
        line = json.dumps(record, separators=(",", ":"), allow_nan=False)
        with path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")
    except (OSError, ValueError) as error:
        return str(error)
    return None


def _counters(stats):
    # 只保留标量，避免在协调线程上复制各工作线程的完整直方图。
    counters = Counter()
    for key in ("commands", "updates", "trained_samples", "inference_queue_seconds"):
        counters[key] = stats.get(key, 0)
    for group, row in stats.get("inference_mix", {}).items():
        for key in ("batches", "requests"):
            counters["batch", group, key] = row[key]
    graphs = stats.get("cuda_graphs", {})
    state = graphs.get("state", {})
    for key in ("reuse", "batches", "capture_wall_seconds"):
        counters["graph", key] = state.get(key, 0)
    counters["graph", "switches"] = graphs.get("frozen_bucket_switches", 0)
    for key, value in state.get("shape", {}).items():
        counters["graph", key] = value
    native = stats.get("profile_native") or {}
    for worker in native.get("workers", []):
        for name, row in worker["phases"].items():
            counters["rust", name, "count"] += row["calls"]
            counters["rust", name, "ms"] += row["exclusive_ns"] / 1e6
    batching = native.get("batching") or {}
    for key in ("lock_ns", "wait_ns", "calls", "empty", "age_deadline", "full", "prefetch"):
        counters["queue", key] = batching.get(key, 0)
    for source in ("profile_gpu", "profile_coordinator"):
        report = stats.get(source, {})
        for name, row in report.get("host_stages", {}).items():
            counters["host", name, "count"] = row["count"]
            counters["host", name, "ms"] = row["exclusive_wall_seconds"] * 1000
        for name, row in report.get("stream_stages", {}).items():
            counters["stream", name, "count"] = row["count"]
            counters["stream", name, "ms"] = row["stream_elapsed_seconds"] * 1000
    return counters


class ProfileLog:
    """区间按单调时钟计算，时间戳使用 Unix 秒。诊断日志失败不阻断保存。"""

    def __init__(self, directory, initial):
        self.path = directory / "profile.jsonl"
        self.session = uuid4().hex
        self.previous = _counters(initial)
        self.elapsed = 0
        self.events = deque(maxlen=8)
        self.latest = None
        self.error = None

    def _append(self, record):
        self.error = append_sample(self.path, {"session": self.session, **record})

    def event(self, kind, started, updates, **detail):
        duration = time.perf_counter() - started
        event = dict(
            event=kind, time=time.time() - duration, updates=updates,
            ms=round(duration * 1000, 2), **detail,
        )
        self.events.appendleft(event)
        self._append(event)

    def snapshot(self, stats, elapsed, status):
        seconds = elapsed - self.elapsed
        if seconds > 0 and (self.latest is None or seconds >= 30 or status != "running"):
            current = _counters(stats)
            delta = current - self.previous
            self.previous, self.elapsed = current, elapsed
            rows = {"rust": {}, "host": {}, "stream": {}, "batch": {}, "graph": {}, "queue": {}}
            for key, value in delta.items():
                if isinstance(key, str):
                    rows[key] = value
                elif len(key) == 2:
                    rows[key[0]][key[1]] = round(value, 6)
                else:
                    group, name, field = key
                    row = rows[group].setdefault(name, {} if group == "batch" else {"ms": 0})
                    row[field] = round(value, 3)
            native = stats.get("profile_native") or {}
            self.latest = dict(
                time=time.time(), seconds=round(seconds, 3), status=status,
                backend=stats.get("backend"), graph_mode=stats.get("graph_mode"),
                rust_every=native.get("every", int(bool(native.get("enabled")))),
                end_updates=stats["updates"], **rows,
            )
            self._append(self.latest)
        return dict(
            session=self.session, interval=self.latest, events=list(self.events), error=self.error
        )
