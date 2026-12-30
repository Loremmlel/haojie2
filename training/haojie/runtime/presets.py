"""跨显卡硬件预设与运行时动态适配配置。

统一供 Colab 启动器、命令行入口和 WebUI 控制台读取，
仅管理硬件并发、批处理与内存缓存等运行参数，不触碰模型架构与规则边界。
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

from .config import cpu_limit
from .memory_guard import host_memory_bytes


@dataclass(frozen=True)
class HardwareInfo:
    gpu_name: str
    vram_gib: float
    bf16_supported: bool
    vcpus: int
    ram_gib: float
    backend: str = "cuda"


# 各设备共用的并发、批量、图槽与缓存参数。
# 换卡续训或切换预设时不会改动模型架构、搜索策略、学习率与随机种子。
HARDWARE_PRESET_FIELDS = (
    "workers",
    "games_per_worker",
    "batch",
    "inference_batch",
    "inference_model_limit",
    "wave_slots",
    "record_window",
    "max_graphs",
    "frozen_capacity",
    "weights_cache_mib",
    "replay_compress",
    "replay_games",
    "replay_mib",
    "opponent_window",
)
# 高并发 TPU 预设同时控制学习权重的发布频率。
ALL_HARDWARE_PRESET_FIELDS = HARDWARE_PRESET_FIELDS + ("publish_updates",)


MODEL_28M_PRESET = dict(
    width=512,
    layers=8,
    heads=16,
    expansion=4,
    relation_width=64,
    value_width=512,
    value_heads=4,
    aux_width=256,
    unit_width=128,
)


SEARCH_COLAB_PRESET = dict(
    afterstate_turn=1,
    horizon_depth=3,
    horizon_candidates=4,
    horizon_scenarios=2,
)


PROFILE_SPECS = (
    dict(
        id="tpu-v6e",
        label="Cloud TPU v6e（单芯片）",
        summary="JAX · 40 线程 × 12 局，推理批 64，学习批 64，八槽，每 512 步发布",
    ),
    dict(
        id="tpu-v5e",
        label="Cloud TPU v5e（单芯片）",
        summary="JAX · 24 vCPU、48 GB 主机使用 16 线程 × 24 局，推理批 48，学习批 64，八槽，每 512 步发布",
    ),
    dict(
        id="home-6g",
        label="家用 6–8G",
        summary="RTX 3060 / 4060 档位 · 单状态图槽 + 压缩回放省内存",
    ),
    dict(
        id="home-12g",
        label="家用 12–16G",
        summary="RTX 4070 / 4080 / 5070 档位 · 双图槽 128 并发",
    ),
    dict(
        id="l4",
        label="Colab L4 (22G)",
        summary="72W 功耗墙实测平衡档 · 224 局双缓冲 + 双图槽",
    ),
    dict(
        id="a10",
        label="NVIDIA A10 (24G)",
        summary="600 GB/s · 8 核主机建议 144 局，双缓冲，推理批上限 128",
    ),
    dict(
        id="mi300x",
        label="AMD Instinct MI300X (192G)",
        summary="5.3 TB/s · 23 核主机建议 480 局，3 槽异步，推理批上限 256",
    ),
    dict(
        id="rtx4090",
        label="RTX 4090 (24G)",
        summary="1,008 GB/s 消费旗舰 · 3 槽并发按核数伸缩",
    ),
    dict(
        id="rtx5090",
        label="RTX 5090 (32G)",
        summary="1,792 GB/s Blackwell 消费旗舰 · 256 推理批 + 96 学习批",
    ),
    dict(
        id="a100",
        label="A100 40G",
        summary="1,555 GB/s HBM2e · 260 局起步，多核主机自动扩容",
    ),
    dict(
        id="a100-80g",
        label="A100 80G / L40S",
        summary="48–80 GiB 大显存计算卡 · 4 槽异步 + 320 图桶",
    ),
    dict(
        id="h100",
        label="H100 / H200 (80G+)",
        summary="HBM3 计算卡 · 高并发 4 槽 + 384 图桶",
    ),
    dict(
        id="g4",
        label="Colab G4 (PRO 6000 96G)",
        summary="48 核大内存旗舰档 · 640 局 4 槽满载",
    ),
)

PROFILE_NAMES = tuple(spec["id"] for spec in PROFILE_SPECS)
PROFILE_CHOICES = ("auto",) + PROFILE_NAMES


def system_ram_gib() -> float:
    return host_memory_bytes() / (1024**3)


def tpu_generation(devices=Path("/sys/bus/pci/devices")):
    # 与 JAX 的硬件识别表一致。只读取 PCI 标识，避免 Web 父进程提前占用设备。
    for entry in devices.glob("*"):
        try:
            if (entry / "vendor").read_text(encoding="ascii").strip() == "0x1ae0":
                device = (entry / "device").read_text(encoding="ascii").strip()
                if device in ("0x0063", "0x006f"):
                    return "v6e" if device == "0x006f" else "v5e"
        except OSError:
            continue
    return ""


def detect_hardware(*, allow_missing: bool = False, device: str | None = None) -> HardwareInfo:
    vcpus = cpu_limit()
    ram_gib = system_ram_gib()
    requested = os.environ.get("HAOJIE_BACKEND", "auto").lower()
    if device == "tpu" or (device is None and requested == "tpu"):
        # Web 父进程不能抢占 TPU。实际设备和 BF16 在单一设备所有者内验证。
        present = os.path.exists("/dev/vfio/0") or os.path.exists("/dev/accel0")
        name = f"Cloud TPU {tpu_generation()}".rstrip() if present else ""
        return HardwareInfo(name, 0., present, vcpus, ram_gib, "tpu")
    try:
        import torch
        from ..backends.pytorch import accelerator, torch_version
    except Exception:
        if allow_missing:
            return HardwareInfo("", 0.0, False, vcpus, ram_gib, "cpu")
        raise
    if device is None:
        # 控制台可以展示核显能力。运行入口仍需显式选择 XPU。
        use_xpu = requested == "xpu" or (
            allow_missing and requested == "auto" and not torch.cuda.is_available()
        )
        device = "xpu" if use_xpu else "cuda"
    api = getattr(torch, device, None) if device in ("cuda", "xpu") else None
    if api is None or not api.is_available():
        if allow_missing:
            return HardwareInfo("", 0.0, False, vcpus, ram_gib, "cpu")
        raise RuntimeError("未检测到可用 GPU，请检查 CUDA、ROCm 或 XPU 构建及设备分配。")
    torch_version()
    driver = accelerator(device)
    props = api.get_device_properties(api.current_device())
    gpu_name = (props.name or "").strip()
    if driver.NAME == "rocm" and not gpu_name:
        # 魔搭的 HIP 镜像可能只返回架构和显存，产品名为空。
        arch = (getattr(props, "gcnArchName", "") or "").split(":")[0].strip()
        gpu_name = arch or "ROCm GPU"
    return HardwareInfo(
        gpu_name=gpu_name,
        vram_gib=props.total_memory / (1024**3),
        bf16_supported=bool(driver.supports_bf16(torch)),
        vcpus=vcpus,
        ram_gib=ram_gib,
        backend=driver.NAME,
    )


def infer_profile_name(hw: HardwareInfo) -> str:
    if hw.backend == "tpu":
        return "tpu-v6e" if "v6" in hw.gpu_name.lower() else "tpu-v5e"
    upper = (hw.gpu_name or "").upper()
    if "MI300X" in upper or (hw.backend == "rocm" and hw.vram_gib >= 170):
        return "mi300x"
    if re.search(r"\bA10G?\b", upper):
        return "a10"
    if "PRO 6000" in upper or (
        hw.vram_gib >= 85.0
        and hw.vcpus >= 32
        and "H100" not in upper
        and "H200" not in upper
        and "A100" not in upper
    ):
        return "g4"
    if any(token in upper for token in ("H100", "H200", "B200")):
        return "h100"
    if "A100" in upper:
        return "a100-80g" if hw.vram_gib >= 70.0 else "a100"
    if "L40" in upper or 44.0 <= hw.vram_gib < 85.0:
        return "a100-80g"
    if "5090" in upper:
        return "rtx5090"
    if "4090" in upper:
        return "rtx4090"
    if "L4" in upper or 20.0 <= hw.vram_gib < 30.0:
        return "l4"
    if 30.0 <= hw.vram_gib < 44.0:
        return "rtx5090" if hw.vram_gib < 36.0 else "a100"
    if 11.0 <= hw.vram_gib < 20.0:
        return "home-12g"
    return "home-6g"


def _fit_games_per_worker(workers: int, target_games: int, *, minimum: int = 8) -> int:
    games = max(minimum, (target_games + workers - 1) // workers)
    while workers * games > 1024 and games > 1:
        games -= 1
    return max(1, games)


def hardware_preset(
    profile: str,
    hw: HardwareInfo,
    *,
    clamp_to_host: bool = True,
) -> dict:
    resolved = profile.lower()
    if resolved not in PROFILE_NAMES:
        raise ValueError(f"不支持的硬件预设：{profile}")

    vcpus = max(1, int(hw.vcpus))
    if resolved in ("tpu-v5e", "tpu-v6e"):
        v6 = resolved == "tpu-v6e"
        full_v5 = not v6 and vcpus >= 24 and hw.ram_gib >= 44
        # 给协调器、JAX 主线程和几何表拼批留出执行空间。回放局数须能容纳所有在途局。
        if v6:
            workers, games = min(40, max(1, vcpus - 4)), 12
        elif full_v5:
            workers, games = 16, 24
        else:
            workers, games = min(8, max(1, vcpus - 2)), 28
        base = dict(
            workers=workers,
            games_per_worker=games,
            inference_batch=64 if v6 else 48,
            batch=64,
            wave_slots=8,
            record_window=4,
            inference_model_limit=48 if v6 else 24,
            max_graphs=72,
            frozen_capacity=192 if v6 else 144,
            weights_cache_mib=8192 if v6 else 4096,
            replay_games=2048 if v6 else 512,
            replay_mib=61440 if v6 else 12288,
            # 仍按未压缩的 BF16 字节淘汰，给在途局和保存快照留出主存。
            replay_compress=2 if full_v5 else 0,
            opponent_window=4,
        )
        if v6 or full_v5:
            base["publish_updates"] = 512
    elif resolved == "home-6g":
        workers = max(1, min(8, vcpus - 2 if vcpus >= 6 else vcpus))
        games_per_worker = _fit_games_per_worker(workers, 64, minimum=4)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=64,
            batch=32,
            wave_slots=2,
            record_window=2,
            max_graphs=72,
            frozen_capacity=144,
            inference_model_limit=24,
            weights_cache_mib=256,
            replay_games=256,
            replay_mib=2048,
            replay_compress=1,
            opponent_window=4,
        )
    elif resolved == "home-12g":
        workers = max(1, min(12, vcpus - 2 if vcpus >= 6 else vcpus))
        games_per_worker = _fit_games_per_worker(workers, 128, minimum=6)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=128,
            batch=64,
            wave_slots=2,
            record_window=4,
            max_graphs=160,
            frozen_capacity=160,
            inference_model_limit=32,
            weights_cache_mib=1024,
            replay_games=384,
            replay_mib=6144,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "a10":
        # 8 核留两个给设备提交与协调，24 GB 显存避免大桶和过多冻结版本同时驻留。
        workers = max(1, min(8, vcpus - 2))
        base = dict(
            workers=workers,
            games_per_worker=24,
            inference_batch=128,
            batch=64,
            wave_slots=2,
            record_window=4,
            max_graphs=192,
            frozen_capacity=160,
            inference_model_limit=32,
            weights_cache_mib=2048,
            replay_games=384,
            replay_mib=8192,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "mi300x":
        # 以 23 核宿主的搜索供给为限。原生单批上限 256，适度增加在途波隐藏传输。
        workers = max(1, min(32, vcpus - 3))
        base = dict(
            workers=workers,
            games_per_worker=24,
            inference_batch=256,
            batch=128,
            wave_slots=3,
            record_window=6,
            max_graphs=320,
            frozen_capacity=320,
            inference_model_limit=64,
            weights_cache_mib=16384,
            replay_games=1024,
            replay_mib=49152,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "l4":
        # Colab L4 宿主机 12 vCPU 对应 6 个物理核：8 个工作线程给 GPU/协调线程留足核余量，
        # 搭配 2 槽双缓冲与 128 推理上限，防止中后期小批碎片与超大 B=256 图桶占满显存。
        workers = max(1, min(8, vcpus - 4 if vcpus >= 10 else max(1, vcpus - 2)))
        games_per_worker = _fit_games_per_worker(workers, 224)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=128,
            batch=64,
            wave_slots=2,
            record_window=4,
            max_graphs=256,
            frozen_capacity=192,
            inference_model_limit=48,
            weights_cache_mib=4096,
            replay_games=512,
            replay_mib=12288,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "rtx4090":
        workers = max(1, min(16, vcpus - 2 if vcpus >= 6 else vcpus))
        target_games = min(384, max(192, workers * 28))
        games_per_worker = _fit_games_per_worker(workers, target_games)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=192,
            batch=64,
            wave_slots=3,
            record_window=4,
            max_graphs=256,
            frozen_capacity=256,
            inference_model_limit=48,
            weights_cache_mib=4096,
            replay_games=512,
            replay_mib=16384,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "rtx5090":
        workers = max(1, min(24, vcpus - 2 if vcpus >= 6 else vcpus))
        target_games = min(512, max(256, workers * 28))
        games_per_worker = _fit_games_per_worker(workers, target_games)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=256,
            batch=96,
            wave_slots=3,
            record_window=6,
            max_graphs=256,
            frozen_capacity=256,
            inference_model_limit=64,
            weights_cache_mib=8192,
            replay_games=768,
            replay_mib=24576,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "a100":
        workers = max(1, min(24, vcpus - 2 if vcpus >= 4 else vcpus))
        target_games = min(512, max(256, workers * 26))
        games_per_worker = _fit_games_per_worker(workers, target_games)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=256,
            batch=64,
            wave_slots=3,
            record_window=4,
            max_graphs=256,
            frozen_capacity=256,
            inference_model_limit=48,
            weights_cache_mib=8192,
            replay_games=768,
            replay_mib=24576,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "a100-80g":
        workers = max(1, min(32, vcpus - 4 if vcpus >= 16 else max(1, vcpus - 2)))
        target_games = min(640, max(320, workers * 24))
        games_per_worker = _fit_games_per_worker(workers, target_games)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=256,
            batch=128,
            wave_slots=4,
            record_window=6,
            max_graphs=320,
            frozen_capacity=320,
            inference_model_limit=64,
            weights_cache_mib=12288,
            replay_games=1024,
            replay_mib=32768,
            replay_compress=0,
            opponent_window=4,
        )
    elif resolved == "h100":
        workers = max(1, min(40, vcpus - 4 if vcpus >= 16 else max(1, vcpus - 2)))
        target_games = min(768, max(384, workers * 24))
        games_per_worker = _fit_games_per_worker(workers, target_games)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=256,
            batch=128,
            wave_slots=4,
            record_window=8,
            max_graphs=384,
            frozen_capacity=384,
            inference_model_limit=64,
            weights_cache_mib=16384,
            replay_games=1024,
            replay_mib=49152,
            replay_compress=0,
            opponent_window=4,
        )
    else:
        # Colab G4 (RTX PRO 6000 Blackwell 96 GiB · 48 vCPU)。
        workers = max(1, min(40, vcpus - 6 if vcpus >= 12 else vcpus))
        games_per_worker = _fit_games_per_worker(workers, 640)
        base = dict(
            workers=workers,
            games_per_worker=games_per_worker,
            inference_batch=256,
            batch=128,
            wave_slots=4,
            record_window=8,
            max_graphs=256,
            frozen_capacity=384,
            inference_model_limit=64,
            weights_cache_mib=16384,
            replay_games=1024,
            replay_mib=49152,
            replay_compress=0,
            opponent_window=4,
        )

    if clamp_to_host:
        # 按实际宿主机内存封顶，避免低内存环境因无压缩回放触发 OOM。
        ram_mib = max(2048, int(hw.ram_gib * 1024))
        if hw.ram_gib < 28.0:
            base["replay_compress"] = 1
        base["replay_mib"] = max(1024, min(base["replay_mib"], int(ram_mib * 0.35)))
        base["weights_cache_mib"] = max(
            256, min(base["weights_cache_mib"], int(ram_mib * 0.15))
        )
    return base


def select_profile(
    hw: HardwareInfo,
    profile: str = "auto",
    *,
    include_session_defaults: bool = True,
) -> tuple[str, dict]:
    if not hw.bf16_supported:
        if hw.backend == "tpu":
            raise RuntimeError("未找到单芯片 TPU 设备，请检查 Cloud TPU VM 分配")
        if hw.backend == "xpu":
            raise RuntimeError("Intel XPU 未报告原生 BF16，兼容模式请显式指定 --device xpu 并省略硬件预设")
        raise RuntimeError(
            f"当前 GPU ({hw.gpu_name or '无'}) 不支持硬件原生 BF16（例如 T4）；"
            "请切换到支持原生 BF16 的显卡（如 A10 / MI300X / L4 / A100）。"
        )
    resolved = infer_profile_name(hw) if profile == "auto" else profile.lower()
    base = hardware_preset(resolved, hw, clamp_to_host=True)
    if include_session_defaults:
        base.update(
            save_seconds={"tpu-v5e": 300, "tpu-v6e": 300}.get(resolved, 600),
            evaluation_seconds=0,
            history_evaluation_games=0,
        )
    return resolved, base


def preset_catalog(hw: HardwareInfo | None = None) -> dict:
    """为控制台生成面向当前主机的全部硬件预设列表及自动推荐。"""
    if hw is None:
        hw = detect_hardware(allow_missing=True)
    recommended = infer_profile_name(hw) if hw.bf16_supported else None
    presets = [
        dict(
            id=spec["id"],
            label=spec["label"],
            summary=spec["summary"],
            recommended=spec["id"] == recommended,
            config=hardware_preset(spec["id"], hw, clamp_to_host=True),
        )
        for spec in PROFILE_SPECS
    ]
    return dict(
        hardware=dict(
            gpu_name=hw.gpu_name or None,
            backend=hw.backend,
            vram_gib=round(hw.vram_gib, 1),
            bf16_supported=hw.bf16_supported,
            vcpus=hw.vcpus,
            ram_gib=round(hw.ram_gib, 1),
        ),
        hardware_fields=list(next(
            (p["config"] for p in presets if p["recommended"]), HARDWARE_PRESET_FIELDS
        )),
        recommended_preset=recommended,
        presets=presets,
    )
