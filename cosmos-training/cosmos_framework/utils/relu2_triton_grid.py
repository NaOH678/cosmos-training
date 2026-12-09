"""Plain-grid Triton FusedReLU2 — faithful copy of shichaojian's
``migration/npu/triton_ops.py`` (their prod path via apply_compile when
COSMOS_NPU_COMPILE_WHOLE_BLOCK=0), as opposed to the 48-AIV persistent
variant in the shared ``ascend_triton_fusions.py``.

Their kernel launches one program per 8192-element tile (grid = cdiv(n, 8192)),
no persistent loop.  Gate: COSMOS_NPU_TRITONFUSE_RELU2_GRID=1, only meaningful
together with COSMOS_NPU_TRITONFUSE_RELU2=1 (which installs the ACT2FN override).
"""

import torch
import triton
import triton.language as tl

_BLOCK = 8192


@triton.jit
def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(y_ptr + offs, (r * r).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _GridFusedReLU2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n = x_c.numel()
        if n:
            _relu2_fwd_kernel[(triton.cdiv(n, _BLOCK),)](x_c, y, n, BLOCK=_BLOCK)
        ctx.save_for_backward(x_c)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        if n:
            _relu2_bwd_kernel[(triton.cdiv(n, _BLOCK),)](x_c, dy_c, dx, n, BLOCK=_BLOCK)
        return dx


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    return _GridFusedReLU2Fn.apply(x)
