"""在独立进程验证当前网络架构的图捕获、换权和淘汰，不加载训练目录。"""

import json
import sys

import torch

from ..model import ModelConfig, Network
from ..native import RELATION_WIDTH, STATE_WIDTH
from ..native_pool import PackedInputs
from ..runtime.state_graph import StateGraphs


def _inputs(device, key):
    b, n, m = key
    bf = dict(device=device, dtype=torch.bfloat16)
    states = torch.randn(b, n, STATE_WIDTH, **bf)
    states[:, 3:10, 2] = 1
    states[:, 3:10, 4] = 0
    states[:, 3:10, 14] = 1
    ids = torch.zeros((b, n, 3), device=device, dtype=torch.long)
    ids[:, 3:10, 0] = 2
    ids[:, 10:, 0] = 3
    records = torch.zeros((b, m, 3), device=device, dtype=torch.long)
    records[:, ::2, 0] = 4
    mask = torch.ones((b, n), device=device, dtype=torch.bool)
    mask[0, -1] = False
    return (
        states, mask, torch.randn(b, m, STATE_WIDTH, **bf),
        torch.ones((b, m), device=device, dtype=torch.bool),
        torch.randint(n, (b, m), device=device), ids, records,
        torch.randn(b, n, n, RELATION_WIDTH, **bf),
    )


def _compare(actual, expected):
    if actual is None:
        raise RuntimeError("图未执行，实际回退到 Eager")
    (entities, records), value, wdl = actual
    for tensor in (entities, records, value, wdl):
        if not torch.isfinite(tensor).all().item():
            raise RuntimeError("图回放产生非有限值")
    try:
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    except AssertionError as error:
        raise RuntimeError("图回放与 Eager 输出不一致") from error


@torch.inference_mode()
def verify_replay(model, graphs):
    """使用正式图槽和模型前向，强制两次淘汰，重放仍存活的中盘图。"""
    device = graphs.device

    def capture(key):
        tensors = _inputs(device, key)
        expected = model.evaluate(*tensors)
        if graphs.evaluate(tensors, key) is not None:
            raise RuntimeError("首次遇到新形状时未按约定预热")
        _compare(graphs.evaluate(tensors, key), expected)

    middle = (8, 64, 96)
    capture((4, 32, 0))
    capture(middle)
    capture((4, 48, 64))
    # 同一张图换输入和权重，验证捕获后仍读取本槽最新参数。
    tensors = _inputs(device, middle)
    model.projection.bias.add_(0.5)
    model.value[-1].bias[0].add_(1.)
    graphs.publish(model)
    expected = model.evaluate(*tensors)
    _compare(graphs.evaluate(tensors, middle), expected)
    newest = (16, 80, 192)
    capture(newest)
    if graphs.stats.counts["eviction"] != 2 or middle not in graphs.buckets:
        raise RuntimeError("未覆盖多图淘汰路径")
    inputs = graphs.buckets[newest][0]
    before = tuple(x.clone() for x in inputs)
    torch.cuda.synchronize(device)
    # 覆盖小块复用和 MI300 的 128 MiB hipBLAS 工作区，留意同流存活图误写。
    with torch.cuda.stream(graphs.capture_stream):
        guards = [
            torch.full((size << 20,), 0x5A, dtype=torch.uint8, device=device)
            for size in (128, 76, 4, 4)
        ]
    graphs.capture_stream.synchronize()
    _compare(graphs.evaluate(tensors, middle), expected)
    if any(not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
           for a, b in zip(inputs, before, strict=True)):
        raise RuntimeError("图淘汰后回放误写了其他图的输入")
    if any((guard != 0x5A).any().item() for guard in guards):
        raise RuntimeError("图淘汰后回放误写了显存哨兵")
    del guards, before
    torch.cuda.empty_cache()
    _compare(graphs.evaluate(tensors, middle), expected)
    # 训练提交的是稀疏关系。复用写满的图桶，检查缩小三个维度后不会读到旧批数据。
    b, n, m = 7, 56, 88
    small = _inputs(device, (b, n, m))
    relations = small[7].view(-1, RELATION_WIDTH)
    indices = torch.arange(0, len(relations), 11, device=device)
    packed = small[:7] + (small[7][..., :8].contiguous(), indices, relations[indices, 8:])
    # 用同尺寸、独立补零的 Eager 作参照，避免不同矩阵形状的 BF16 归约次序影响判定。
    padded = tuple(torch.zeros_like(x) for x in tensors)
    for dst, src in zip(padded, PackedInputs.expand(packed), strict=True):
        dst[tuple(slice(size) for size in src.shape)].copy_(src)
    padded[1][b:, 0] = True
    (entities, records), value, wdl = model.evaluate(*padded)
    _compare(graphs.evaluate(packed, middle), ((entities[:b, :n], records[:b, :m]), value[:b], wdl[:b]))
    torch.cuda.synchronize(device)


def main(spec):
    if (not torch.version.hip or torch.version.hip != spec["hip"]
            or str(torch.__version__) != spec["torch"]):
        raise RuntimeError("子进程 PyTorch 或 HIP 构建与训练进程不一致")
    torch.set_num_threads(1)
    torch.cuda.set_device(spec["index"])
    torch.manual_seed(713)
    model = Network(ModelConfig(**spec["model"])).eval().to("cuda")
    graphs = StateGraphs(model, max_graphs=2, _hip_probe=True)
    verify_replay(model, graphs)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
    print("HIP_GRAPH_OK", flush=True)
