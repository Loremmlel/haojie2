"""按进程切分诊断区间，保留可与训练台时间轴核对的发布和保存事件。"""

from collections import Counter, deque
import json
import math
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
    for key in ("commands", "samples", "policy_positions", "updates", "trained_samples",
                "supervised_samples", "completed", "truncated", "inference_queue_seconds"):
        counters[key] = stats.get(key, 0)
    observations = stats.get("profile_gpu", {}).get("observations", {})
    for phase, values in stats.get("replay_by_phase", {}).items():
        for name, value in values.items():
            counters["replay_by_phase", phase, name] = value
    for group, row in stats.get("inference_mix", {}).items():
        for key in ("batches", "requests"):
            counters["batch", group, key] = row[key]
        service = observations.get(f"state.service_us.{group}")
        if service:
            counters["batch", group, "delivered"] = service["count"]
            counters["batch", group, "service_ms"] = service["sum"] / 1000
    graphs = stats.get("cuda_graphs", {})
    state = graphs.get("state", {})
    for key in ("reuse", "batches", "capture_wall_seconds"):
        counters["graph", key] = state.get(key, 0)
    counters["graph", "switches"] = graphs.get("frozen", {}).get("switches", 0)
    for key, value in state.get("shape", {}).items():
        counters["graph", key] = value
    native = stats.get("profile_native") or {}
    for worker in native.get("workers", []):
        for name, row in worker["phases"].items():
            counters["rust", name, "count"] += row["calls"]
            counters["rust", name, "ms"] += row["exclusive_ns"] / 1e6
    batching = native.get("batching") or {}
    for key in ("lock_ns", "wait_ns", "calls", "empty", "age_deadline", "full", "prefetch",
                "mixed_batches", "mixed_requests", "mixed_groups"):
        counters["queue", key] = batching.get(key, 0)
    for group, row in batching.get("groups", {}).items():
        counters["batch", group, "queue_ms"] = row["wait_ns"] / 1e6
        for size, count in row["sizes"].items():
            counters["sizes", group, int(size)] = count
    for group, row in stats.get("profile_gpu", {}).get("inference_streams", {}).items():
        counters["batch", group, "timed_batches"] = row["count"]
        counters["batch", group, "device_ms"] = row["stream_elapsed_seconds"] * 1000
    for source in ("profile_gpu", "profile_coordinator"):
        report = stats.get(source, {})
        for name, row in report.get("host_stages", {}).items():
            counters["host", name, "count"] = row["count"]
            counters["host", name, "ms"] = row["exclusive_wall_seconds"] * 1000
        for name, row in report.get("stream_stages", {}).items():
            counters["stream", name, "count"] = row["count"]
            counters["stream", name, "ms"] = row["stream_elapsed_seconds"] * 1000
    return counters


def _batch_metrics(groups, histograms, every):
    """等待按出队请求计，前向按完成事件计。跨区间仍在飞的事件留给下一次采集。"""
    for name, sizes in histograms.items():
        row = groups.setdefault(name, {})
        # 采用同一原生队列快照的分母，避免与设备线程的状态更新时刻相差一批。
        batches = sum(sizes.values())
        row.update(sizes=sizes, batches=batches, requests=sum(n * count for n, count in sizes.items()))
        total = 0
        for n, count in sorted(sizes.items()):
            total += count
            if total >= math.ceil(batches * .5):
                row.setdefault("p50", n)
            if total >= math.ceil(batches * .95):
                row["p95"] = n
                break
    if not histograms:
        return
    total_wait = sum(row.get("queue_ms", 0) for row in groups.values())
    measured = {}
    for name, row in groups.items():
        if total_wait:
            row["queue_share"] = round(row.get("queue_ms", 0) / total_wait, 6)
        timed = row.get("timed_batches", 0)
        if timed:
            # 分层抽样按各组实际批数还原，避免低频小批首样本在总时间中过重。
            factor = row.get("batches", 0) / timed if every > 1 else 1
            measured[name] = row.get("device_ms", 0) * factor
    total_ms = sum(measured.values())
    if total_ms and all(name in measured for name in histograms):
        for name, ms in measured.items():
            groups[name]["device_share"] = round(ms / total_ms, 6)


def _metrics(counters, every):
    """区间和整次启动共用计数口径。分位数与占比从所选范围的原始计数计算。"""
    rows = {"rust": {}, "host": {}, "stream": {}, "batch": {}, "graph": {}, "queue": {},
            "replay_by_phase": {}}
    histograms = {}
    for key, value in counters.items():
        if isinstance(key, str):
            rows[key] = value
        elif key[0] == "sizes":
            histograms.setdefault(key[1], {})[key[2]] = value
        elif len(key) == 2:
            rows[key[0]][key[1]] = round(value, 6)
        else:
            group, name, field = key
            row = rows[group].setdefault(name, {"ms": 0} if group in ("rust", "host", "stream") else {})
            # 回放系数和平方和是可加的原始统计量，单行贡献可能只有 1/256。
            row[field] = value if group == "replay_by_phase" else round(value, 3)
    _batch_metrics(rows["batch"], histograms, every)
    return rows


class ProfileLog:
    """区间按单调时钟计算，时间戳使用 Unix 秒。诊断日志失败不阻断保存。"""

    def __init__(self, directory, initial):
        self.path = directory / "profile.jsonl"
        self.session = uuid4().hex
        self.start = self.previous = _counters(initial)
        self.elapsed = 0
        self.events = deque(maxlen=8)
        self.latest = None
        self.cumulative = None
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
            native = stats.get("profile_native") or {}
            sampling = stats.get("profile_gpu", {}).get("sampling", {})
            every = sampling.get("state", {}).get("every", 1)
            metadata = dict(
                time=time.time(), status=status,
                backend=stats.get("backend"), graph_mode=stats.get("graph_mode"),
                inference_every=every,
                rust_every=native.get("every", int(bool(native.get("enabled")))),
                end_updates=stats["updates"],
                run_first_game=stats.get("run_first_game"),
                # 水位、轮转队列与未消费额度取区间末值，不对相邻快照做差。
                replay={k: stats[k] for k in (
                    "replay_bytes", "replay_limit_bytes", "replay_games", "replay_terminal_queue", "replay_credit"
                ) if k in stats},
            )
            self.latest = dict(
                **metadata, seconds=round(seconds, 3), **_metrics(current - self.previous, every)
            )
            self.cumulative = dict(
                **metadata, seconds=round(elapsed, 3), **_metrics(current - self.start, every)
            )
            self.previous, self.elapsed = current, elapsed
            # 时间序列只追加不重叠的增量。累计视图随状态刷新，避免重复计费。
            self._append(self.latest)
        return dict(
            session=self.session, interval=self.latest, cumulative=self.cumulative,
            events=list(self.events), error=self.error,
        )
