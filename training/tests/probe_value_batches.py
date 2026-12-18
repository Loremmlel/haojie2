"""冻结自对弈采集。只在新目录保存自然结束的普通局，供离线梯度与抽样对照。"""

import argparse
from pathlib import Path

import torch

from training.haojie.evaluation import checkpoint_weights
from training.haojie.runtime.config import Config
from training.haojie.runtime.memory_guard import MemoryGuard, training_writer
from training.haojie.runtime.trainer import Trainer


class Collector(Trainer):
    def event(self, event):
        super().event(event)
        if event["type"] != "done":
            return
        game = event["game"]
        data = event["data"]
        if event["winner"] is not None and data["chunks"] and data["chunks"][0]["steps"][0] == 0:
            name = f"game-{game['id']:06d}.pt"
            torch.save(data, self.directory / name)
        self.replay.discard(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--games", default=96, type=int)
    parser.add_argument("--seed", default=78123, type=int)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("采集盘数须为正")
    args.output.mkdir(parents=True)
    with training_writer(args.output), MemoryGuard(args.output) as guard:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = Config.from_checkpoint(saved)
        # 压缩搜索预算，保留快、慢、深三档。只生成监督，不发布新权重或启动评测。
        t = Collector(args.output, dict(
            seed=args.seed, games=args.games, sample_reuse=0., warmup=0, course_fraction=0.,
            history_fraction=0., evaluation_seconds=0, save_seconds=0,
            simulations=4, fast_simulations=2, local_step_limit=2,
            slow_search_fraction=cfg.slow_search_fraction, deep_final_fraction=cfg.deep_fraction,
            value_temperature=cfg.value_temperature, replay_mib=4096,
        ), initial_weights=checkpoint_weights(saved))
        t.endgames = saved["endgames"].copy()
        del saved
        t.memory_guard = guard
        t.run()
        assert t.stats["updates"] == 0


if __name__ == "__main__":
    main()
