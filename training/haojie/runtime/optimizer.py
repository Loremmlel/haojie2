"""原生 BF16 AdamW。用 BF16 余量累积参数和两组动量中不足以单次舍入的变化。"""

import math

import torch


class CompensatedAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay):
        super().__init__(
            params, dict(lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
        )
        for group in self.param_groups:
            for p in group["params"]:
                if p.dtype != torch.bfloat16:
                    raise ValueError("补偿 AdamW 需要 BF16 参数")
                self.state[p] = {"step": torch.zeros((), dtype=torch.int64)}
                for name in (
                    "exp_avg",
                    "exp_avg_sq",
                    "avg_residual",
                    "sq_residual",
                    "param_residual",
                ):
                    self.state[p][name] = torch.zeros_like(p)

    @staticmethod
    def _apply_delta(values, residuals, delta):
        torch._foreach_add_(residuals, delta)
        previous = torch._foreach_sub(values, 0)
        torch._foreach_add_(values, residuals)
        torch._foreach_sub_(previous, values)
        torch._foreach_add_(residuals, previous)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for state in self.state.values():
            state["step"] = state["step"].to(device="cpu", dtype=torch.int64)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            by_step = {}
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["step"].add_(1)
                    by_step.setdefault(int(self.state[p]["step"]), []).append(p)
            beta1, beta2 = group["betas"]
            for step, params in by_step.items():
                states = [self.state[p] for p in params]
                grad = [p.grad for p in params]
                avg = [s["exp_avg"] for s in states]
                sq = [s["exp_avg_sq"] for s in states]
                delta = torch._foreach_sub(grad, avg)
                torch._foreach_mul_(delta, 1 - beta1)
                self._apply_delta(avg, [s["avg_residual"] for s in states], delta)
                delta = torch._foreach_mul(grad, grad)
                torch._foreach_sub_(delta, sq)
                torch._foreach_mul_(delta, 1 - beta2)
                self._apply_delta(sq, [s["sq_residual"] for s in states], delta)
                denom = torch._foreach_sqrt(sq)
                torch._foreach_div_(denom, math.sqrt(1 - beta2**step))
                torch._foreach_add_(denom, group["eps"])
                delta = torch._foreach_mul(params, -group["lr"] * group["weight_decay"])
                torch._foreach_addcdiv_(
                    delta, avg, denom, value=-group["lr"] / (1 - beta1**step)
                )
                self._apply_delta(params, [s["param_residual"] for s in states], delta)
        return loss
