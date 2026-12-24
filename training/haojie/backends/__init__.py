"""训练执行接口。协调线程只交接批次、命令和 v9 快照，不持有设备张量。"""

from collections import deque
from concurrent.futures import Future
from queue import Empty, Queue
from typing import Protocol

from ..runtime.memory_guard import Progress


class DeviceQueue:
    """协调线程提交命令，设备所有者在批次边界执行，完成后回应 Future。"""

    def __init__(self, pool, progress=None):
        self.pool = pool
        self.progress = progress if progress is not None else Progress()
        self.commands = Queue(maxsize=4)
        self.pending = None
        self.completed = deque()
        self.error = None

    @property
    def learning(self):
        return self.pending is not None

    def submit(self, op, **payload):
        if self.error is not None:
            raise RuntimeError("设备执行已停止") from self.error
        future = Future()
        self.commands.put((op, payload, future))
        if self.error is not None:
            raise RuntimeError("设备执行已停止") from self.error
        self.pool.wake()
        return future

    def call(self, op, **payload):
        return self.submit(op, **payload).result()

    def learn(self, batch):
        if self.pending is not None:
            raise RuntimeError("上一学习批次尚未确认")
        self.pending = self.submit("learn", batch=batch)

    def collect(self, block=False):
        if self.pending is not None and (block or self.pending.done()):
            self.completed.append(self.pending.result())
            self.pending = None

    def publish(self, version):
        self.call("publish", version=version)

    def fail(self, error):
        self.error = error
        while True:
            try:
                _, _, future = self.commands.get_nowait()
            except Empty:
                return
            future.set_exception(error)


class TrainingBackend(Protocol):
    """由工厂接收目录、配置和初始状态。所有方法均在同一设备线程调用。"""

    def describe(self) -> dict: ...
    def connect(self, pool, progress) -> DeviceQueue: ...
    def step(self) -> None: ...
    def diagnostic(self) -> dict: ...
    def close(self, stats: dict) -> None: ...
