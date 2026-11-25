"""普通局训练命令行。"""

import argparse
from dataclasses import fields
from pathlib import Path

from .runtime.config import Config


def main():
    parser = argparse.ArgumentParser(description="浩劫普通局搜索自对弈")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--directory", required=True)
    run.add_argument(
        "--forecast-reference",
        nargs=2,
        action="append",
        metavar=("NAME", "WEIGHTS"),
        help="在自然开局落子时用冻结参照同步登记胜率，可重复",
    )
    start = run.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument(
        "--init-weights", type=Path, help="在新目录只导入网络权重，优化器与进度从零开始"
    )
    start.add_argument(
        "--fork-from",
        type=Path,
        help="从 v4 恢复点另开自对弈，继承权重及训练用局面，更新重新计数",
    )
    for field in fields(Config):
        run.add_argument(
            "--" + field.name.replace("_", "-"),
            type=field.type,
        )
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--opponent", default="easy")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--games", type=int, default=20)
    evaluate.add_argument("--simulations", type=int, default=64)
    evaluate.add_argument("--depth", type=int, default=16)
    evaluate.add_argument("--turn-candidates", type=int, default=4)
    evaluate.add_argument("--prefix-pair-fraction", type=float, default=0)
    evaluate.add_argument(
        "--turn-pairs", type=int, default=0, help="冻结策略跨回合续走的共同情景对数"
    )
    evaluate.add_argument(
        "--turn-screen", type=float, default=0, help="跨回合搜索的首步候选筛选阈值"
    )
    evaluate.add_argument("--max-commands", type=int, default=20000)
    evaluate.add_argument("--seed", type=int, default=709901)
    evaluate.add_argument(
        "--seconds", type=float, default=0, help="限时并行完成配对，超时记录 unknown"
    )
    evaluate.add_argument("--device", default="cuda")
    evaluation_round = commands.add_parser(
        "evaluate-round", help="运行一轮三档配对评测"
    )
    evaluation_round.add_argument("--directory", required=True)
    evaluation_round.add_argument(
        "--next", action="append", default=[], help="本轮结束后顺序接管的冻结评测"
    )
    export = commands.add_parser("export-run", help="导出已保存训练和当前跨平台源码")
    export.add_argument("--directory", required=True)
    export.add_argument("--output", required=True)
    average = commands.add_parser(
        "average-weights", help="在 CPU 上平均最近四份权重，生成冻结评测候选"
    )
    average.add_argument("--directory", required=True)
    average.add_argument("--output", required=True)
    inspect = commands.add_parser(
        "inspect-run", help="同一留出集的价值误差、普通策略分歧及配对续走"
    )
    inspect.add_argument("--directory", required=True)
    inspect.add_argument("--baseline", required=True)
    inspect.add_argument("--output", required=True)
    inspect.add_argument("--continuation-games", type=int, default=0)
    inspect.add_argument("--scenarios", type=int, default=2)
    inspect.add_argument("--max-commands", type=int, default=3000)
    inspect.add_argument("--continuation-seconds", type=float, default=0)
    web = commands.add_parser("web", help="本地训练控制台")
    web.add_argument("--root", default="artifacts/training")
    web.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "run":
        from .runtime.trainer import Trainer

        fork = None
        if args.resume or args.fork_from:
            import torch

            saved = torch.load(
                args.fork_from or Path(args.directory) / "checkpoint.pt",
                map_location="cpu",
                weights_only=False,
            )
            config = Config.from_checkpoint(saved)
            if args.recipe is not None and config.recipe != args.recipe:
                raise ValueError("续训须沿用原训练方案")
            config.seconds = config.games = config.updates = 0
            if args.fork_from:
                if Path(args.directory).exists():
                    raise ValueError("分支须使用尚不存在的新目录")
                fork = saved
                config.warmup_games = config.warmup_updates = 0
            del saved
        else:
            config = Config.fresh(args.recipe or "classic")
        for field in fields(Config):
            value = getattr(args, field.name)
            if value is not None:
                setattr(config, field.name, value)
        initial = fork["model"] if fork else None
        if args.init_weights:
            from .evaluation import read_weights

            initial = read_weights(args.init_weights)
        trainer = Trainer(
            args.directory, config, args.resume, initial_weights=initial, fork=fork
        )
        if args.forecast_reference:
            from .evaluation import load

            for name, path in args.forecast_reference:
                if (
                    name in {"behavior", "public_only"}
                    or name in trainer.forecast_models
                ):
                    raise ValueError("事前参照名称重复")
                trainer.forecast_models[name] = load(path, "cpu").requires_grad_(False)
        del initial, fork
        trainer.run()
    elif args.command == "inspect-run":
        from .diagnostics import inspect_run

        result = inspect_run(
            args.directory,
            args.baseline,
            args.output,
            args.continuation_games,
            args.scenarios,
            args.max_commands,
            args.continuation_seconds,
        )
        print(result["holdout"]["summary"], flush=True)
    elif args.command == "average-weights":
        from .evaluation import average_recent_weights

        print(average_recent_weights(args.directory, args.output), flush=True)
    elif args.command == "export-run":
        import json
        from .transfer import export_run

        print(json.dumps(export_run(args.directory, args.output), ensure_ascii=False))
    elif args.command == "web":
        from .web.server import serve

        serve(args.root, args.port)
    elif args.command == "evaluate-round":
        from .evaluation import evaluate_round

        failures = []
        for directory in [args.directory, *args.next]:
            try:
                evaluate_round(directory)
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("冻结评测失败", failures)
    else:
        from .evaluation import evaluate

        evaluate(args)


if __name__ == "__main__":
    main()
