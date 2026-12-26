"""控制台拥有恢复权限。一次设备故障只允许一次探测，失败后等待人工处理。"""

import json
import multiprocessing
import time


COOLDOWN = 60
PROBE_TIMEOUT = 45
MAX_RESTARTS = 2


def record(path, event, message):
    with (path / "recovery.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(dict(time=time.time(), event=event, message=message), ensure_ascii=False) + "\n")


def recent_restarts(path):
    log = path / "recovery.jsonl"
    if not log.exists():
        return 0
    since = time.time() - 3600
    with log.open(encoding="utf-8") as stream:
        return sum(row["event"] == "restart" and row["time"] > since for row in map(json.loads, stream))


def _check_device(path, config, result):
    # 在一次性进程内走正式恢复校验。既不创建训练池，也不将 CUDA 上下文留在控制台。
    try:
        from ..runtime.memory_guard import MemoryGuard, limit_process, reason, sample

        limits = MemoryGuard(path)
        limit_process(limits.limit)
        error = reason(sample(), limits.limit, limits.reserve)
        if error:
            raise RuntimeError(error)
        import torch
        from ..runtime.compute import validate_weights
        from ..runtime.config import Config
        from ..runtime.trainer import Trainer

        trainer = Trainer(path, Config(**config), resume=True)
        validate_weights(trainer.initial["model"], master=trainer.initial["optimizer"]["master"])
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 设备不可用")
        x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
        product = x @ x
        torch.cuda.synchronize()
        if not (product == 32).all().item():
            raise RuntimeError("BF16 矩阵乘法结果异常")
        error = reason(sample(), limits.limit, limits.reserve)
        if error:
            raise RuntimeError(error)
        result.send(dict(updates=trainer.stats["updates"], completed=trainer.stats["completed"]))
    except Exception as error:
        result.send(dict(error=str(error)[:300]))
    finally:
        result.close()


def cancelled(path, cancel):
    return cancel.is_set() or (path / "STOP").exists()


def probe(path, config, cancel):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_check_device, args=(path, config, writer), daemon=True,
                        name="haojie-cuda-probe")
    child.start()
    writer.close()
    deadline = time.monotonic() + PROBE_TIMEOUT
    try:
        while child.is_alive():
            if cancelled(path, cancel):
                return None
            if time.monotonic() >= deadline:
                raise TimeoutError("CUDA 探测进程超时")
            child.join(.2)
        if child.exitcode or not reader.poll():
            raise RuntimeError(f"CUDA 探测进程异常退出（代码 {child.exitcode}）")
        report = reader.recv()
        if "error" in report:
            raise RuntimeError(report["error"])
        return report
    finally:
        reader.close()
        if child.is_alive():
            child.kill()
            child.join(2)
        child.close()


def remaining(config, initial, saved, elapsed):
    # 续训从最近完整保存点重算丢失的步数。冷却、探测计入本次墙钟时限。
    result = dict(config)
    if result["seconds"]:
        result["seconds"] -= elapsed
        if result["seconds"] <= 0:
            raise ValueError("本次训练时限已到")
    for field, counter in (("updates", "updates"), ("games", "completed")):
        if result[field] and initial:
            result[field] -= max(0, saved[counter] - initial[counter])
            if result[field] <= 0:
                raise ValueError("本次训练上限已到")
    return result
