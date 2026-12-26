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
    run.add_argument("--control-stdin", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--clear-stop", action="store_true", help=argparse.SUPPRESS)
    start = run.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument(
        "--init-weights", type=Path, help="在新目录只导入网络权重，优化器与进度从零开始"
    )
    for field in fields(Config):
        run.add_argument(
            "--" + field.name.replace("_", "-"),
            type=field.type,
        )
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument(
        "--opponent", default="easy", help="easy、medium、hard、extreme 或冻结权重路径"
    )
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--games", type=int, default=20)
    evaluate.add_argument("--simulations", type=int, default=64)
    evaluate.add_argument("--depth", type=int, default=2)
    evaluate.add_argument("--value-temperature", type=float, default=Config.value_temperature)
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
    export = commands.add_parser("export-run", help="导出已保存训练和当前跨平台源码")
    export.add_argument("--directory", required=True)
    export.add_argument("--output", required=True)
    average = commands.add_parser(
        "average-weights", help="在 CPU 上平均最近多份权重，生成冻结评测候选"
    )
    average.add_argument("--directory", required=True)
    average.add_argument("--output", required=True)
    average.add_argument(
        "--count", type=int, default=4, help="包含当前保存点的总份数"
    )
    web = commands.add_parser("web", help="本地训练控制台")
    web.add_argument("--root", default="artifacts/training")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--open", action="store_true", help="自动打开页面，端口占用时只复用同版本训练台")
    args = parser.parse_args()
    if args.command == "run":
        from .runtime.memory_guard import MemoryGuard, training_writer

        # Web 与命令行共用本入口。先建立保护，再反序列化检查点和加载 CUDA。
        with (
            training_writer(args.directory, clear_stop=args.clear_stop),
            MemoryGuard(args.directory) as guard,
        ):
            if args.control_stdin:
                import json
                import os

                # 取得目录锁并清理旧 STOP 之后再告知控制台，避免关闭请求被本次启动吞掉。
                print(json.dumps(dict(event="writer_ready", pid=os.getpid())), flush=True)
            execute(parser, args, guard)
    else:
        execute(parser, args)


def execute(parser, args, guard=None):
    if args.command == "run":
        from .runtime.trainer import Trainer

        overrides = {
            field.name: value
            for field in fields(Config)
            if (value := getattr(args, field.name)) is not None
        }
        initial = None
        if args.init_weights:
            from .evaluation import read_weights
            from .model import Network

            initial = read_weights(args.init_weights)
            for name, size in zip(("width", "layers", "heads"), initial[Network.architecture_key].tolist()):
                if overrides.setdefault(name, size) != size:
                    parser.error(f"--{name} 与导入权重不匹配")
        trainer = Trainer(args.directory, overrides, args.resume, initial_weights=initial)
        trainer.memory_guard = guard
        if args.control_stdin:
            import sys

            trainer.control_input = sys.stdin
        del initial
        trainer.run()
    elif args.command == "average-weights":
        from .evaluation import average_recent_weights

        print(
            average_recent_weights(args.directory, args.output, args.count), flush=True
        )
    elif args.command == "export-run":
        import json
        from .transfer import export_run

        print(json.dumps(export_run(args.directory, args.output), ensure_ascii=False))
    elif args.command == "web":
        from .web.server import serve

        serve(args.root, args.port, open_browser=args.open)
    elif args.command == "evaluate-round":
        from .evaluation import evaluate_round

        evaluate_round(args.directory)
    else:
        from .evaluation import evaluate

        evaluate(args)


if __name__ == "__main__":
    import sys

    try:
        main()
    except RuntimeError as error:
        if sys.argv[1:2] != ["run"]:
            raise
        from .runtime.memory_guard import cuda_illegal_access

        if not cuda_illegal_access(error):
            raise
        # 设备非法访存后 CUDA 上下文已失效。训练线程与保存任务已收尾，
        # 仅在命令行进程跳过会再次调用 CUDA 的锁页分配器析构。
        import os
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
