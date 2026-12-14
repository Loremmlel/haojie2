"""独立于训练 GIL 和原生线程池的内存、异常收尾保护。"""

import ctypes as C
import json
import multiprocessing
from pathlib import Path
import signal
import sys
import time

import psutil


GIB = 1 << 30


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


def _watch(directory, connection, failed, limit, reserve, grace):
    # 父进程由 multiprocessing 绑定，外部参数和目录里的旧故障记录均不能指定终止对象。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    target = psutil.Process(parent.pid)
    deadline = None
    ready = False
    while parent.is_alive():
        try:
            memory = sample(target)
        except psutil.NoSuchProcess:
            return
        except (OSError, psutil.Error) as exc:
            memory, error = {}, f"内存监控失效 {exc}"
        else:
            error = reason(memory, limit, reserve)
        if failed.is_set():
            if deadline is None:
                deadline = time.monotonic() + grace
            if time.monotonic() >= deadline and not error:
                error = "训练异常后线程收尾超时"
        if error:
            report = dict(error=error, pid=parent.pid, time=time.time(), memory=memory,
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
    def __init__(self, directory, *, limit=None, reserve=None, grace=10):
        self.directory = Path(directory)
        ram = round(psutil.virtual_memory().total / GIB) * GIB
        self.limit = limit if limit is not None else ram * 3 // 4
        self.reserve = reserve if reserve is not None else min(4 * GIB, ram // 8)
        self.grace = grace

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        ctx = multiprocessing.get_context("spawn")
        self.failed = ctx.Event()
        self.connection, child = ctx.Pipe()
        self.monitor = ctx.Process(
            name="haojie-memory", target=_watch, daemon=True,
            args=(self.directory, child, self.failed, self.limit, self.reserve, self.grace),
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
