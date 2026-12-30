from typing import Any, Callable

import torch
from torch.utils import flop_counter
from torch.utils._python_dispatch import TorchDispatchMode

aten = torch.ops.aten

MATRIX_OPS = set(getattr(flop_counter, "flop_registry", {}).keys())

NO_COMPUTE_OPS = {
    aten.view.default, aten._unsafe_view.default, aten.t.default,
    aten.transpose.int, aten.expand.default, aten.permute.default,
    aten.clone.default, aten.copy_.default, aten.detach.default,
    aten.alias.default, aten.slice.Tensor, aten.select.int,
    aten.unsqueeze.default, aten.squeeze.dim, aten.reshape.default,
    aten.empty.memory_format, aten.zeros.default, aten.ones.default,
    aten.fill_.Scalar, aten._to_copy.default, aten.lift_fresh.default,
    aten.as_strided.default, aten.cat.default, aten.stack.default,
}


class OperationCounter(TorchDispatchMode):

    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))

        if func in NO_COMPUTE_OPS:
            return output

        if func in MATRIX_OPS:
            if func.overloadpacket is aten.addmm:
                name = "add (bias)"
                self.counts[name] = self.counts.get(name, 0) + output.numel()
            return output

        if isinstance(output, torch.Tensor):
            name = func.overloadpacket.__name__
            self.counts[name] = self.counts.get(name, 0) + output.numel()

        return output


def count_flops(
        forecast: Callable[..., Any],
        *inputs: Any
    ) -> dict[str, Any]:

    matrix_counter = flop_counter.FlopCounterMode(display=False)
    operation_counter = OperationCounter()

    with torch.no_grad(), matrix_counter, operation_counter:
        forecast(*inputs)

    matrix_flops = int(matrix_counter.get_total_flops())
    other_flops = int(sum(operation_counter.counts.values()))

    return {
        "matrix": matrix_flops,
        "other": other_flops,
        "total": matrix_flops + other_flops,
        "by_operation": operation_counter.counts,
    }
