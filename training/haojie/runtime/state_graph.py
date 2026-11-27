"""活跃发布版本的状态评估图，只捕获显式选定的高频填充形状。"""

import copy
import torch


class StateGraphs:
    @classmethod
    def from_setting(cls, setting, model, device, maximum):
        if not setting or device.type != "cuda":
            return None
        shapes = dict.fromkeys(
            tuple(map(int, item.split("x"))) for item in setting.split(",")
        )
        for shape in shapes:
            if len(shape) != 3:
                raise ValueError("状态图形状需要 BxNxM")
            b, n, m = shape
            if not (0 < b <= maximum and n > 0 and m >= 0 and n % 8 == m % 8 == 0):
                raise ValueError("状态图批量超限或实体、记录填充未对齐")
        return cls(model, shapes)

    @torch.inference_mode()
    def __init__(self, model, shapes):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.buckets = {}
        self.hits = 0
        device = next(model.parameters()).device
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for b, n, m in shapes:
                bf, mask, ids = torch.bfloat16, torch.bool, torch.long
                layout = (
                    ((b, n, 128), bf),
                    ((b, n), mask),
                    ((b, m, 128), bf),
                    ((b, m), mask),
                    ((b, m), ids),
                    ((b, n, 3), ids),
                    ((b, m, 3), ids),
                    ((b, n, n, 8), bf),
                )
                inputs = tuple(
                    torch.zeros(shape, device=device, dtype=dtype)
                    for shape, dtype in layout
                )
                inputs[1].fill_(True)
                inputs[3].fill_(True)
                for _ in range(3):
                    self.model.evaluate(*inputs)
                side.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, stream=side, capture_error_mode="thread_local"
                ):
                    outputs = self.model.evaluate(*inputs)
                self.buckets[b, n, m] = inputs, graph, outputs, side.record_event()
            self.weights_ready = side.record_event()

    @torch.inference_mode()
    def publish(self, model):
        stream = torch.cuda.current_stream(self.weights_ready.device)
        for _, _, _, consumed in self.buckets.values():
            stream.wait_event(consumed)
        # 图独占这组地址，旧版本的普通推理模型仍供尚未换根的棋局使用。
        torch._foreach_copy_(list(self.model.parameters()), list(model.parameters()))
        self.weights_ready.record(stream)

    @torch.inference_mode()
    def evaluate(self, tensors, roots):
        key = (tensors[0].shape[0], tensors[0].shape[1], tensors[2].shape[1])
        bucket = self.buckets.get(key)
        if bucket is None:
            return None
        inputs, graph, (context, values, aux), consumed = bucket
        stream = torch.cuda.current_stream(tensors[0].device)
        stream.wait_event(self.weights_ready)
        stream.wait_event(consumed)
        for dst, src in zip(inputs, tensors, strict=True):
            dst.copy_(src)
        graph.replay()
        # 完整编码排在价值行之前，只复制调用者要保留的行，再允许另一条流覆写静态输出。
        result = (
            tuple(x[:roots].clone() for x in context),
            values.clone(),
            aux[:roots].clone(),
        )
        consumed.record(stream)
        self.hits += 1
        return result
