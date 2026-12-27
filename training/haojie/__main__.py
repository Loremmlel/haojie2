"""普通局训练命令行。"""

import argparse
from contextlib import nullcontext
import os
from dataclasses import fields
from pathlib import Path

from .runtime.config import Config, requested_device
from .runtime.presets import PROFILE_CHOICES


def main():
    parser = argparse.ArgumentParser(description="浩劫普通局搜索自对弈")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--directory", required=True)
    run.add_argument("--backup-root", help="Cloud Storage 根目录 gs://桶名/前缀，按训练目录名隔离")
    run.add_argument("--backup-interval", type=float, default=30.)
    run.add_argument("--control-stdin", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--clear-stop", action="store_true", help=argparse.SUPPRESS)
    start = run.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument(
        "--init-weights", type=Path, help="在新目录只导入网络权重，优化器与进度从零开始"
    )
    run.add_argument(
        "--hardware-preset",
        choices=PROFILE_CHOICES,
        default=None,
        help="启动或续训时按实时检测到的 CPU/GPU 动态覆盖并发、批处理与内存缓存参数（显式同类参数优先）",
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
    evaluate.add_argument("--device")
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
    web.add_argument(
        "--colab-proxy",
        action="store_true",
        help="允许来自 Google Colab 内核端口代理（*-colab.googleusercontent.com / *.colab.dev 等）的控制请求",
    )
    web.add_argument(
        "--allowed-origin",
        action="append",
        default=[],
        help="额外允许的 HTTPS 控制台来源（可重复指定，例如 Colab proxyPort 返回的精确地址）",
    )
    web.add_argument(
        "--backup-root",
        default=None,
        help="可选本地持久目录或 gs://桶名/前缀，自动恢复并异步备份",
    )
    web.add_argument(
        "--backup-interval",
        type=float,
        default=30.0,
        help="后台异步镜像检查点至备份根目录的轮询间隔秒数",
    )
    web.add_argument(
        "--colab-preset",
        choices=("none", *PROFILE_CHOICES),
        default="none",
        help="按显卡档位预填新建训练默认参数，并启用续训时按当前硬件自动适配",
    )
    web.add_argument(
        "--auto-hardware",
        action="store_true",
        help="控制台每次续训时默认按当前 CPU/GPU 推荐档位自动适配硬件并发参数",
    )
    web.add_argument(
        "--model-preset",
        choices=("28m", "default"),
        default="28m",
        help="搭配 --colab-preset 使用的默认模型规模",
    )
    web.add_argument(
        "--search-mode",
        choices=("colab", "classic"),
        default="colab",
        help="搭配 --colab-preset 使用的默认搜索模式",
    )
    for command in (run, evaluate, evaluation_round, web):
        command.add_argument(
            "--backend", choices=("auto", "cuda", "rocm", "xpu", "tpu"),
            help="GPU 默认按 PyTorch 构建选择，tpu 使用单芯片 JAX 后端",
        )
    args = parser.parse_args()
    if getattr(args, "backend", None):
        os.environ["HAOJIE_BACKEND"] = args.backend
    requested = requested_device()
    if requested == "tpu" or getattr(args, "device", None) == "tpu":
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    if args.command in ("run", "evaluate"):
        if args.device is None:
            args.device = requested or (Config.device if args.command == "evaluate" else None)
        elif requested and args.device != requested and "tpu" in (requested, args.device):
            parser.error("所选后端和设备不一致，请检查 --backend、--device 及 HAOJIE_BACKEND")
    if args.command == "run":
        from .runtime.gcs import CloudBackup, is_gcs
        from .runtime.memory_guard import MemoryGuard, training_writer

        # Web 与命令行共用本入口。先建立保护，再反序列化检查点和加载 CUDA。
        with training_writer(args.directory, clear_stop=args.clear_stop):
            backup = None
            if args.backup_root:
                if not is_gcs(args.backup_root):
                    parser.error("run --backup-root 须为 gs://桶名/前缀")
                backup = CloudBackup(args.backup_root, args.directory, poll_seconds=args.backup_interval)
                if args.resume:
                    backup.restore()
                    if not backup.checkpoint.is_file():
                        parser.error("本地和指定的 Cloud Storage 前缀都没有同名检查点")
                elif backup.head:
                    parser.error("云端已有同名训练，请使用 --resume 或换目录")
            with MemoryGuard(args.directory) as guard:
                execute(parser, args, guard, backup)
    else:
        execute(parser, args)


def execute(parser, args, guard=None, backup=None):
    if args.command == "run":
        from .runtime.trainer import Trainer

        overrides = {
            field.name: value
            for field in fields(Config)
            if (value := getattr(args, field.name)) is not None
        }
        if args.hardware_preset:
            from .runtime.presets import detect_hardware, select_profile

            hw = detect_hardware(device=args.device)
            profile_name, preset_values = select_profile(
                hw, args.hardware_preset, include_session_defaults=False
            )
            for key, value in preset_values.items():
                overrides.setdefault(key, value)
            capacity = f", {hw.vram_gib:.1f} GiB" if hw.vram_gib else ""
            print(
                f"已按当前硬件实时适配运行参数：{profile_name} "
                f"({hw.gpu_name}{capacity}, {hw.vcpus} vCPU, {hw.ram_gib:.1f} GiB RAM)",
                flush=True,
            )
        initial = None
        if args.init_weights:
            from dataclasses import asdict
            from .evaluation import read_weights
            from .model import Network

            initial = read_weights(args.init_weights)
            arch = Network.config_from_weights(initial)
            for name, size in asdict(arch).items():
                if overrides.setdefault(name, size) != size:
                    parser.error(f"--{name.replace('_', '-')} 与导入权重不匹配")
        trainer = Trainer(
            args.directory, overrides, args.resume, initial_weights=initial,
            checkpoint_ready=backup.capture if backup else None,
        )
        trainer.memory_guard = guard
        if args.control_stdin:
            import sys

            trainer.control_input = sys.stdin
        del initial
        if backup and trainer.config.device == "tpu":
            backup.prepare_jax_cache()
        # 只有可以成功加载的训练目录才启动后台发布，避免将错误输入覆盖到云端。
        with backup or nullcontext():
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

        overrides = None
        if args.colab_preset != "none":
            from .runtime.presets import (
                MODEL_28M_PRESET,
                SEARCH_COLAB_PRESET,
                detect_hardware,
                select_profile,
            )

            hw = detect_hardware()
            profile_name, profile_args = select_profile(hw, args.colab_preset)
            overrides = dict(profile_args)
            if args.search_mode == "colab":
                overrides = {**SEARCH_COLAB_PRESET, **overrides}
            if args.model_preset == "28m":
                overrides = {**MODEL_28M_PRESET, **overrides}
            print(
                f"已加载硬件预设默认配置：{profile_name} / {args.model_preset} / {args.search_mode}",
                flush=True,
            )
        if requested := requested_device():
            overrides = dict(overrides or {}, device=requested)
        serve(
            args.root,
            args.port,
            colab_proxy=args.colab_proxy,
            allowed_origins=args.allowed_origin,
            backup_root=args.backup_root,
            backup_interval=args.backup_interval,
            default_overrides=overrides,
            auto_adapt_hardware=bool(args.auto_hardware or args.colab_preset != "none"),
        )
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
        message = str(error).lower()
        from .runtime.memory_guard import cuda_fault
        if (sys.argv[1:2] != ["run"] or not cuda_fault(error)
                or not ("illegal memory access" in message or "hiperrorillegaladdress" in message)):
            raise
        # 设备非法访存后上下文已失效。仅在命令行训练进程跳过锁页分配器析构。
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
