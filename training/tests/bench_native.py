"""从可信保存点只取在途环境，固定反馈测 Rust 搜索。结果不代表神经训练吞吐。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import torch

from training.haojie.native_pool import NativePool
from training.haojie.runtime.config import Config
from training.tests.test_pipeline import feedback, frozen_head


def measure(config, lanes):
    commands = [[] for _ in lanes]
    requests = finished = natural = 0
    with NativePool(dict(vars(config), training_batches=True), record_window=2) as pool:
        started = time.perf_counter()
        cpu = time.process_time()
        for index, lane in enumerate(lanes):
            game = dict(id=index, seed=lane["game"]["seed"], learner=1, opponent="self")
            pool.assign(index, game, {"environment": lane["environment"]})
        while finished < len(lanes):
            batch = pool.take_requests(len(lanes), wait_ms=1, published=17)
            if batch:
                with batch:
                    requests += batch.count
                    feedback(batch)
            records = pool.take_records()
            for row in records:
                if row.get("blocked"):
                    raise RuntimeError(row["blocked"]["reason"])
                commands[row["lane"]].append(row["command"])
                if row["done"]:
                    finished += 1
                    natural += int(row["truncation"] is None)
            pool.ack_records([row["lane"] for row in records])
        elapsed = time.perf_counter() - started
        cpu = time.process_time() - cpu
        profile = pool.status()["profile"]
    phases = Counter()
    for worker in profile["workers"]:
        for name, row in worker["phases"].items():
            phases[name] += row["exclusive_ns"]
    return dict(
        seconds=elapsed,
        process_seconds=cpu,
        commands=sum(map(len, commands)),
        natural=natural,
        truncated=finished - natural,
        requests=requests,
        digest=hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest(),
        exclusive_ms={k: round(v / 1e6, 3) for k, v in phases.most_common()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--commands", type=int, default=64)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=0, help="同负载预热轮数，不纳入报告")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = Config.from_checkpoint(saved)
    lanes = [lane for group in saved["workers"].values() for lane in group]
    if not lanes or min(args.commands, args.trials) < 1 or args.warmups < 0:
        parser.error("需要在途局面、正数命令与轮次，预热次数须非负")
    # 单工作线程消除跨线程调度差异，重建搜索树和预算签，不携带历史冻结版本。
    config.workers = 1
    config.games_per_worker = len(lanes)
    config.max_commands = args.commands
    frozen_head(17, 0)
    for trial in range(-args.warmups, args.trials):
        result = measure(config, lanes)
        if trial >= 0:
            print(json.dumps(dict(trial=trial, **result)), flush=True)


if __name__ == "__main__":
    main()
