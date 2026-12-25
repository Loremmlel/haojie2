"""独立于训练 GIL 和原生线程池的内存、进度及异常收尾保护。"""

import ctypes as C
import json
import multiprocessing
from contextlib import contextmanager
from pathlib import Path
import signal
import sys
import time

import psutil


GIB = 1 << 30
LOADING, TRAINING, SAVING, FINISHING = range(1, 5)


def host_memory_bytes():
    """容器内 psutil 可能返回整台宿主机内存，预设和守护进程共用实际配额。"""
    total = psutil.virtual_memory().total
    if sys.platform == "linux":
        for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                limit = int(Path(name).read_text(encoding="ascii"))
            except (OSError, ValueError):
                continue
            if limit > 0:
                total = min(total, limit)
    return total


@contextmanager
def training_writer(directory, *, clear_stop=False):
    """进程退出时操作系统释放锁。保留锁文件，避免两个写者锁住不同的文件。"""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".training.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (PermissionError, BlockingIOError) as error:
            raise RuntimeError(f"训练目录已被其他进程占用：{root}") from error
        if clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        yield


def cuda_fault(error):
    # GPU 后端共用现有恢复协议。显存不足、越界断言和规则错误不触发重试。
    if not isinstance(error, RuntimeError):
        return False
    text = str(error).lower()
    if "ze_result_error_device_lost" in text or "ur_result_error_device_lost" in text:
        return True
    return ("cuda" in text or "hip error" in text or "hiperror" in text) and any(token in text for token in (
        "the launch timed out", "unspecified launch failure", "an illegal memory access",
        "device has been lost", "device is lost", "driver shutting down",
        "context is destroyed", "context has been destroyed", "cuda error: unknown error",
        "cuda_error_launch_timeout", "cuda_error_launch_failed", "cuda_error_context_is_destroyed",
        "hiperrorillegaladdress", "hiperrorlaunchfailure", "hiperrorlaunchtimeout",
        "hiperrorcontextisdestroyed", "hip error: illegal memory access",
    ))


class Progress(C.Structure):
    # 单写者、定长共享内存。守护端只读，训练崩溃时也不用获取训练进程持有的锁。
    _fields_ = [(key, C.c_uint64) for key in (
        "phase", "cuda", "commands", "updates", "waves", "evaluations",
        "inference", "learning", "evaluating", "transfer", "cuda_error",
    )]

    def counts(self):
        return self.phase, self.commands, self.updates, self.waves, self.evaluations


class Heartbeat:
    def __init__(self, timeout):
        self.timeout = timeout
        self.last = None
        self.learning = None

    def check(self, progress, now):
        counts = progress.counts()
        # 学习流的事件可能一直未就绪，而独立推理流仍有回包。只计已提交的同一批次。
        learning = progress.updates if progress.learning and progress.phase == TRAINING else None
        if learning != self.learning:
            self.learning, self.submitted = learning, now
        elif learning is not None and now - self.submitted >= self.timeout:
            return "cuda_stall" if progress.cuda else "stall"
        if counts != self.last or not progress.phase:
            self.last, self.changed = counts, now
            return None
        # 只有实际完成的工作刷新时钟。加载、保存和评测单批允许额外等待，但仍有上限。
        slow = progress.phase != TRAINING or progress.evaluating
        if now - self.changed < (600 if slow else self.timeout):
            return None
        pending = progress.inference or progress.learning or progress.evaluating or progress.transfer
        if progress.cuda and pending and progress.phase != FINISHING:
            return "cuda_stall"
        return "stall"


def commit_free():
    """Windows 系统提交上限减已提交量，单位为字节。"""
    if sys.platform != "win32":
        return None
    info = _Performance()
    if not _psapi.GetPerformanceInfo(C.byref(info), C.sizeof(info)):
        raise C.WinError(C.get_last_error())
    return (info.limit - info.total) * info.page_size


if sys.platform == "win32":
    from ctypes import wintypes as W

    _psapi = C.WinDLL("psapi", use_last_error=True)

    class _Performance(C.Structure):
        _fields_ = [
            ("size", W.DWORD), ("total", C.c_size_t), ("limit", C.c_size_t),
            ("peak_physical_cache_kernel", C.c_size_t * 7), ("page_size", C.c_size_t),
            ("handles_processes_threads", W.DWORD * 3),
        ]

    class _BasicLimits(C.Structure):
        _fields_ = [
            ("times", C.c_longlong * 2), ("flags", W.DWORD), ("working_set", C.c_size_t * 2),
            ("processes", W.DWORD), ("affinity", C.c_size_t), ("priority_schedule", W.DWORD * 2),
        ]

    class _ExtendedLimits(C.Structure):
        _fields_ = [
            ("basic", _BasicLimits), ("io", C.c_ulonglong * 6), ("process_limit", C.c_size_t),
            ("job_limit_and_peaks", C.c_size_t * 3),
        ]


def limit_process(limit):
    """仅绑定当前训练进程。短于一次采样的突发分配也要由系统拒绝。"""
    if sys.platform != "win32":
        return
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = W.HANDLE
    kernel.GetCurrentProcess.restype = W.HANDLE
    kernel.SetInformationJobObject.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
    kernel.CloseHandle.argtypes = [W.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise C.WinError(C.get_last_error())
    try:
        limits = _ExtendedLimits()
        limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        limits.process_limit = limit
        if not kernel.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)):
            raise C.WinError(C.get_last_error())
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise C.WinError(C.get_last_error())
    finally:
        # 已分配的进程退出前，系统会保留作业及其限制。
        kernel.CloseHandle(job)


def sample(process=None):
    info = (process or psutil.Process()).memory_info()
    return dict(rss=info.rss, private=getattr(info, "private", None), commit_free=commit_free())


def reason(memory, limit, reserve):
    private = memory["private"]
    if (private if private is not None else memory["rss"]) >= limit:
        return "训练进程私有提交量超限" if private is not None else "训练进程常驻内存超限"
    if memory["commit_free"] is not None and memory["commit_free"] <= reserve:
        return "系统剩余可提交内存过低"
    return None


def _watch(directory, connection, failed, limit, reserve, grace, progress, timeout):
    # 父进程由 multiprocessing 绑定，外部参数和目录里的旧故障记录均不能指定终止对象。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    target = psutil.Process(parent.pid)
    deadline = None
    ready = False
    heartbeat = Heartbeat(timeout)
    while parent.is_alive():
        kind = "memory"
        try:
            memory = sample(target)
        except psutil.NoSuchProcess:
            return
        except (OSError, psutil.Error) as exc:
            memory, error = {}, f"内存监控失效 {exc}"
        else:
            error = reason(memory, limit, reserve)
        now = time.monotonic()
        if failed.is_set():
            if deadline is None:
                deadline = now + grace
            if now >= deadline and not error:
                kind = "cuda" if progress.cuda_error and progress.phase != FINISHING else "cleanup"
                error = "训练异常后线程收尾超时"
        elif not error:
            kind = heartbeat.check(progress, now)
            if kind:
                error = "GPU 任务长时间无进展" if kind == "cuda_stall" else "训练长时间无进展"
        if error:
            report = dict(error=error, pid=parent.pid, time=time.time(), memory=memory,
                          failure_kind=kind, progress={k: getattr(progress, k) for k, _ in progress._fields_},
                          limit=limit, reserve=reserve, grace=grace)
            try:
                path = directory / "failed-memory.json"
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                tmp.replace(path)
            finally:
                if parent.is_alive():
                    target.kill()
            print(json.dumps(dict(event="memory_guard", **report)), flush=True)
            return
        if not ready:
            connection.send(True)
            ready = True
        if connection.poll(.25):
            return


class MemoryGuard:
    def __init__(self, directory, *, limit=None, reserve=None, grace=10, timeout=180):
        self.directory = Path(directory)
        ram = host_memory_bytes()
        if sys.platform == "win32":
            ram = round(ram / GIB) * GIB
        self.limit = limit if limit is not None else ram * 3 // 4
        self.reserve = reserve if reserve is not None else min(4 * GIB, ram // 8)
        self.grace = grace
        self.timeout = timeout

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        ctx = multiprocessing.get_context("spawn")
        self.failed = ctx.Event()
        self.progress = ctx.RawValue(Progress)
        # 包括导入 PyTorch 和读取保存点。真正进入设备初始化后才允许归因于 CUDA。
        self.progress.phase = LOADING
        self.connection, child = ctx.Pipe()
        self.monitor = ctx.Process(
            name="haojie-memory", target=_watch, daemon=True,
            args=(self.directory, child, self.failed, self.limit, self.reserve, self.grace,
                  self.progress, self.timeout),
        )
        self.monitor.start()
        child.close()
        try:
            if not self.connection.poll(10) or not self.connection.recv():
                raise RuntimeError("训练内存保护未就绪")
            limit_process(self.limit + 2 * GIB)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        self.connection.close()
        self.monitor.join(2)
        if self.monitor.is_alive():
            self.monitor.kill()
            self.monitor.join()
        self.monitor.close()

    def __exit__(self, *_):
        self.close()
