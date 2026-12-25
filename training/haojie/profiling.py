"""可关闭的分段诊断；设备流区间与主机时间分别汇总，不添加同步。"""

from contextlib import nullcontext
import copy
import json
import os
from pathlib import Path
import time

import torch


class GraphStats:
    """按微批统计。捕获后的首次执行不计为已有桶复用。"""

    def __init__(self):
        self.seen = set()
        self.warming = set()
        self.counts = dict(reuse=0, first=0, recapture=0, eviction=0,
                           capture_attempts=0, capture_wall_seconds=0.)
        self.max_capture_wall_seconds = 0.
        self.fallback = {}
        self.shape = {}

    def miss(self, reason):
        self.fallback[reason] = self.fallback.get(reason, 0) + 1

    def capture(self, seconds):
        self.counts["capture_attempts"] += 1
        self.counts["capture_wall_seconds"] += seconds
        self.max_capture_wall_seconds = max(self.max_capture_wall_seconds, seconds)

    def warmed(self, key):
        # 首见及淘汰后首次再见均走常规推理，下次才允许捕获。
        if key in self.warming:
            self.warming.remove(key)
            return True
        self.warming.add(key)
        self.miss("cold")
        return False

    def executed(self, key, reused):
        kind = "reuse" if reused else "recapture" if key in self.seen else "first"
        self.counts[kind] += 1
        self.seen.add(key)
        b, n, m = key
        self.add_shape(bucket_entities=b*n, bucket_records=b*m, bucket_pairs=b*n*n)

    def add_shape(self, **sizes):
        for name, value in sizes.items():
            self.shape[name] = self.shape.get(name, 0) + value

    def report(self, *others):
        # 多个图槽独立预热和淘汰，只在报表中合计同名计数。
        others = [other for other in others if other is not None]

        def merged(name):
            result = getattr(self, name).copy()
            for other in others:
                for key, value in getattr(other, name).items():
                    result[key] = result.get(key, 0) + value
            return result

        counts, fallback = merged("counts"), merged("fallback")
        counts["max_capture_wall_seconds"] = max(
            (self.max_capture_wall_seconds, *(o.max_capture_wall_seconds for o in others))
        )
        total = sum(counts[k] for k in ("reuse", "first", "recapture")) + sum(fallback.values())
        return dict(counts, batches=total, reuse_rate=counts["reuse"]/max(1, total),
                    fallback=fallback, shape=merged("shape"))


class Profile:
    """每个实例只由所属线程使用；嵌套主机段同时记录包含和排除子段的时间。"""

    def __init__(self):
        mode = os.environ.get("HAOJIE_PROFILE")
        self.enabled = mode in ("1", "sample")
        self.inference_every = 1 if mode == "1" else 32
        self.annotate = False
        self.host_stages = {}
        self.stream_stages = {}
        self.inference_streams = {}
        self.sampling = {}
        self.pending = []
        self.stack = []
        self.observations = {}

    def observe(self, name, value):
        if not self.enabled:
            return
        row = self.observations.setdefault(
            name, {"count": 0, "sum": 0, "max": 0, "histogram": {}}
        )
        row["count"] += 1
        row["sum"] += value
        row["max"] = max(row["max"], value)
        bucket = value if value <= 32 else 1 << (value - 1).bit_length()
        key = str(bucket)
        row["histogram"][key] = row["histogram"].get(key, 0) + 1

    def stage(self, name, device_api=None, *, batch_group=None):
        if not self.enabled and not self.annotate:
            return nullcontext()
        return Stage(self, name, device_api if self.enabled else None, batch_group)

    def select(self, kind, every, items=1, *, index=None):
        if not self.enabled:
            return False
        value = self.sampling.setdefault(
            kind,
            {
                "every": every,
                "total_calls": 0,
                "sample_calls": 0,
                "total_items": 0,
                "sample_items": 0,
            },
        )
        selected = (value["total_calls"] if index is None else index) % every == 0
        value["total_calls"] += 1
        value["total_items"] += items
        if selected:
            value["sample_calls"] += 1
            value["sample_items"] += items
        return selected

    def collect(self):
        if not self.pending:
            return
        waiting = []
        for pending in self.pending:
            name, start, end, group = pending
            if not end.query():
                waiting.append(pending)
                continue
            elapsed = start.elapsed_time(end) / 1000
            # 同一对已完成事件同时计入阶段和提交时的模型分组，不再插入额外同步点。
            for table, key in ((self.stream_stages, name), (self.inference_streams, group)):
                if key is None:
                    continue
                value = table.setdefault(key, {"count": 0, "stream_elapsed_seconds": 0.0})
                value["count"] += 1
                value["stream_elapsed_seconds"] += elapsed
        self.pending = waiting

    def report(self):
        self.collect()
        return {
            "host_stages": copy.deepcopy(self.host_stages),
            "stream_stages": copy.deepcopy(self.stream_stages),
            "inference_streams": copy.deepcopy(self.inference_streams),
            "sampling": copy.deepcopy(self.sampling),
            "pending_events": len(self.pending),
            "observations": copy.deepcopy(self.observations),
            "stream_time_scope": "sampled current-stream intervals, including host launch gaps; not kernel active time",
        }


class Stage:
    def __init__(self, profile, name, device_api, batch_group):
        self.profile, self.name, self.device_api = profile, name, device_api
        self.batch_group = batch_group
        self.child_wall = self.child_cpu = 0.0
        self.annotation = None

    def __enter__(self):
        if self.profile.annotate:
            suffix = "." + self.batch_group if self.batch_group else ""
            self.annotation = torch.profiler.record_function("haojie." + self.name + suffix)
            self.annotation.__enter__()
        if self.profile.enabled:
            self.wall, self.cpu = time.perf_counter(), time.thread_time()
            self.profile.stack.append(self)
        if self.device_api is not None:
            self.start = self.device_api.Event(enable_timing=True)
            self.end = self.device_api.Event(enable_timing=True)
            self.start.record()
        return self

    def __exit__(self, *error):
        if self.device_api is not None:
            self.end.record()
            self.profile.pending.append((self.name, self.start, self.end, self.batch_group))
        if self.profile.enabled:
            wall, cpu = time.perf_counter() - self.wall, time.thread_time() - self.cpu
            self.profile.stack.pop()
            value = self.profile.host_stages.setdefault(
                self.name,
                {
                    "count": 0,
                    "inclusive_wall_seconds": 0.0,
                    "exclusive_wall_seconds": 0.0,
                    "inclusive_thread_cpu_seconds": 0.0,
                    "exclusive_thread_cpu_seconds": 0.0,
                },
            )
            value["count"] += 1
            value["inclusive_wall_seconds"] += wall
            value["exclusive_wall_seconds"] += max(0, wall - self.child_wall)
            value["inclusive_thread_cpu_seconds"] += cpu
            value["exclusive_thread_cpu_seconds"] += max(0, cpu - self.child_cpu)
            if self.profile.stack:
                self.profile.stack[-1].child_wall += wall
                self.profile.stack[-1].child_cpu += cpu
        if self.annotation is not None:
            self.annotation.__exit__(*error)


class TraceWindow:
    """独立短 trace：循环顶部第 64 次 step 开始，覆盖 32 个完整循环。"""

    def __init__(self, profile, device):
        self.profile = profile
        target = os.environ.get("HAOJIE_TRACE")
        self.path = Path(target) if target else None
        self.device = torch.device(device)
        self.calls = 0
        self.profiler = None
        self.started = None
        self.last_stats = None
        self.completed_loops = 0
        self.last_completed_iteration = None
        self.finished = False
        self.start_seconds = float(os.environ.get("HAOJIE_TRACE_START_SECONDS", "0"))
        self.first_step = None

    def step(self, stats):
        if self.path is None or self.finished:
            return
        self.calls += 1
        self.last_stats = copy.deepcopy(stats)
        now = time.perf_counter()
        if self.first_step is None:
            self.first_step = now
        ready = (
            now - self.first_step >= self.start_seconds
            if self.start_seconds
            else self.calls >= 64
        )
        if self.profiler is None and ready:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            elif self.device.type == "xpu":
                activities.append(torch.profiler.ProfilerActivity.XPU)
            self.profiler = torch.profiler.profile(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            self.profiler.start()
            self.profile.annotate = True
            self.started = {
                "iteration": self.calls,
                "wall_time": time.time(),
                "stats": self.last_stats,
            }
        elif self.completed_loops == 32:
            self.close()

    def complete(self, stats):
        if self.profiler is not None:
            self.completed_loops += 1
            self.last_completed_iteration = self.calls
            self.last_stats = copy.deepcopy(stats)

    def close(self, stats=None):
        if self.profiler is None:
            return
        if stats is not None:
            self.last_stats = copy.deepcopy(stats)
        ended_at = time.time()
        self.profile.annotate = False
        self.profiler.stop()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.profiler.export_chrome_trace(str(self.path))
        metadata = {
            "start": self.started,
            "end": {
                "iteration": self.calls,
                "wall_time": ended_at,
                "stats": self.last_stats,
            },
            "completed_loops": self.completed_loops,
            "last_completed_iteration": self.last_completed_iteration,
            "incomplete_iteration": self.calls
            if self.completed_loops < 32 and self.last_completed_iteration != self.calls
            else None,
            "partial": self.completed_loops < 32,
            "activities": ["cpu", self.device.type] if self.device.type != "cpu" else ["cpu"],
            "scope": "independent trace; profiler stop includes its own flush",
        }
        self.path.with_suffix(".meta.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.profiler = None
        self.finished = True
