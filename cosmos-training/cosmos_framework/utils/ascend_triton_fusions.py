"""General-purpose Triton-Ascend training fusion operators for Ascend 910B (48 AIV cores).

Contains five standalone, model-agnostic tensor fusion kernels designed for long-sequence
packed Transformer training in BF16 with FP32 internal accumulation:

1. `norm_rope`              : Fused QKNorm + RoPE (token-tiled 48-AIV persistent, custom_op)
2. `triton_add_rmsnorm`     : Fused Residual Add + RMSNorm (48-AIV persistent, FP32 exact)
3. `triton_rmsnorm`         : Standalone RMSNorm (48-AIV persistent, FP32 exact)
4. `FusedReLU2` / `fused_relu2_down_proj`:
                              Fused ReLU^2 activation + zero-extra-VRAM recompute-backward fusion
5. `fused_pack_scatter`     : Two-stream packed sequence scatter/gather replacing IndexPutV2

Target hardware: Huawei Ascend 910B (48 AI Vector cores, 192 KB UB per core).
Requirements   : torch, torch_npu, triton-ascend.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_AIV_PROGS = 48


# =============================================================================
# 1. Fused QKNorm + RoPE (head_dim=128, token-tiled 48-AIV persistent)
# =============================================================================

@triton.jit
def _norm_rope_fwd(
    X, W, C, S, Y,
    T_TOTAL,
    HEADS: tl.constexpr,
    EPS: tl.constexpr,
    TOK_TILE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Load cos/sin once per token tile and broadcast across all heads."""
    pid = tl.program_id(0)
    col = tl.arange(0, 64)
    h_idx = tl.arange(0, HEADS)
    t_rel = tl.arange(0, TOK_TILE)
    wa = tl.load(W + col).to(tl.float32)[None, None, :]
    wb = tl.load(W + col + 64).to(tl.float32)[None, None, :]
    total_tiles = tl.cdiv(T_TOTAL, TOK_TILE)
    for tile in range(pid, total_tiles, NUM_PROGS):
        t = tile * TOK_TILE + t_rel
        t_mask = t < T_TOTAL
        c_off = t[:, None] * 128 + col[None, :]
        ca = tl.load(C + c_off, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        cb = tl.load(C + c_off + 64, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        sa = tl.load(S + c_off, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        sb = tl.load(S + c_off + 64, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        x_off = (t[:, None, None] * HEADS + h_idx[None, :, None]) * 128 + col[None, None, :]
        x_mask = t_mask[:, None, None]
        a = tl.load(X + x_off, x_mask, 0).to(tl.float32)
        b = tl.load(X + x_off + 64, x_mask, 0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(a * a + b * b, 2) * (1.0 / 128) + EPS)[:, :, None]
        u = (a * rstd * wa).to(X.dtype.element_ty).to(tl.float32)
        v = (b * rstd * wb).to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + x_off, u * ca - v * sa, x_mask)
        tl.store(Y + x_off + 64, v * cb + u * sb, x_mask)


@triton.jit
def _norm_rope_bwd(
    X, W, C, S, DY, DX, DW,
    T_TOTAL,
    HEADS: tl.constexpr,
    EPS: tl.constexpr,
    TOK_TILE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, 64)
    h_idx = tl.arange(0, HEADS)
    t_rel = tl.arange(0, TOK_TILE)
    wa = tl.load(W + col).to(tl.float32)[None, None, :]
    wb = tl.load(W + col + 64).to(tl.float32)[None, None, :]
    acc_a = tl.zeros([64], dtype=tl.float32)
    acc_b = tl.zeros([64], dtype=tl.float32)
    total_tiles = tl.cdiv(T_TOTAL, TOK_TILE)
    for tile in range(pid, total_tiles, NUM_PROGS):
        t = tile * TOK_TILE + t_rel
        t_mask = t < T_TOTAL
        c_off = t[:, None] * 128 + col[None, :]
        ca = tl.load(C + c_off, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        cb = tl.load(C + c_off + 64, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        sa = tl.load(S + c_off, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        sb = tl.load(S + c_off + 64, t_mask[:, None], 0).to(tl.float32)[:, None, :]
        x_off = (t[:, None, None] * HEADS + h_idx[None, :, None]) * 128 + col[None, None, :]
        x_mask = t_mask[:, None, None]
        a = tl.load(X + x_off, x_mask, 0).to(tl.float32)
        b = tl.load(X + x_off + 64, x_mask, 0).to(tl.float32)
        da = tl.load(DY + x_off, x_mask, 0).to(tl.float32)
        db = tl.load(DY + x_off + 64, x_mask, 0).to(tl.float32)
        du = (da * ca + db * sb).to(X.dtype.element_ty).to(tl.float32)
        dv = (db * cb - da * sa).to(X.dtype.element_ty).to(tl.float32)
        inv = tl.rsqrt(tl.sum(a * a + b * b, 2) * (1.0 / 128) + EPS)[:, :, None]
        an, bn = a * inv, b * inv
        ga, gb = du * wa, dv * wb
        mean = tl.sum(ga * an + gb * bn, 2) * (1.0 / 128)
        tl.store(DX + x_off, (ga - an * mean[:, :, None]) * inv, x_mask)
        tl.store(DX + x_off + 64, (gb - bn * mean[:, :, None]) * inv, x_mask)
        acc_a += tl.sum(tl.sum(du * an, 0), 0)
        acc_b += tl.sum(tl.sum(dv * bn, 0), 0)
    tl.store(DW + pid * 128 + col, acc_a)
    tl.store(DW + pid * 128 + col + 64, acc_b)


def _select_tok_tile(heads: int) -> int:
    # Target ~64 rows per tile to fit safely in 192 KB UB on Ascend 910B
    return 4 if heads <= 16 else 2


@torch.library.custom_op("ascend_fusions::norm_rope", mutates_args=())
def norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused RMSNorm + RoPE for packed Q/K tensors of shape [T, H, 128]."""
    x, weight, cos, sin = (t.contiguous() for t in (x, weight, cos, sin))
    out = torch.empty_like(x)
    t_total, heads = x.shape[0], x.shape[1]
    if t_total:
        tok_tile = _select_tok_tile(heads)
        _norm_rope_fwd[(_NUM_AIV_PROGS,)](
            x, weight, cos, sin, out, t_total, heads, eps, tok_tile, _NUM_AIV_PROGS
        )
    return out


norm_rope.register_fake(
    lambda x, weight, cos, sin, eps: torch.empty_like(x, memory_format=torch.contiguous_format)
)


@torch.library.custom_op("ascend_fusions::norm_rope_backward", mutates_args=())
def norm_rope_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    grad: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, weight, cos, sin, grad = (t.contiguous() for t in (x, weight, cos, sin, grad))
    dx = torch.empty_like(x)
    t_total, heads = x.shape[0], x.shape[1]
    if not t_total:
        return dx, torch.zeros_like(weight)
    tok_tile = _select_tok_tile(heads)
    partial = torch.empty((_NUM_AIV_PROGS, 128), device=x.device, dtype=torch.float32)
    _norm_rope_bwd[(_NUM_AIV_PROGS,)](
        x, weight, cos, sin, grad, dx, partial, t_total, heads, eps, tok_tile, _NUM_AIV_PROGS
    )
    return dx, partial.sum(dim=0).to(weight.dtype)


@norm_rope_backward.register_fake
def _norm_rope_backward_fake(x, weight, cos, sin, grad, eps):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(weight),
    )


def _norm_rope_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.eps = inputs[4]


def _norm_rope_autograd(ctx, grad):
    dx, dw = norm_rope_backward(*ctx.saved_tensors, grad, ctx.eps)
    return dx, dw, None, None, None


norm_rope.register_autograd(_norm_rope_autograd, setup_context=_norm_rope_setup)


# =============================================================================
# 2 & 3. Pure Triton Add+RMSNorm & RMSNorm (D power-of-2 e.g. 2048, 48-AIV persistent)
# =============================================================================

@triton.jit
def _triton_add_rmsnorm_fwd_k(
    X, R, W, Y, S, T_TOTAL,
    D: tl.constexpr, EPS: tl.constexpr, ROWS: tl.constexpr, NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, D)
    w = tl.load(W + col).to(tl.float32)[None, :]
    total_tiles = tl.cdiv(T_TOTAL, ROWS)
    for tile in range(pid, total_tiles, NUM_PROGS):
        row = tile * ROWS + tl.arange(0, ROWS)
        mask = row[:, None] < T_TOTAL
        off = row[:, None] * D + col[None, :]
        x = tl.load(X + off, mask, 0).to(tl.float32)
        r = tl.load(R + off, mask, 0).to(tl.float32)
        s_bf16 = (x + r).to(X.dtype.element_ty)
        tl.store(S + off, s_bf16, mask)
        s = s_bf16.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(s * s, 1) * (1.0 / D) + EPS)[:, None]
        y = (s * rstd * w).to(Y.dtype.element_ty)
        tl.store(Y + off, y, mask)


@triton.jit
def _triton_add_rmsnorm_bwd_k(
    S, W, DY, DS, DX, DW, T_TOTAL,
    D: tl.constexpr, EPS: tl.constexpr, ROWS: tl.constexpr, NUM_PROGS: tl.constexpr,
    HAS_DS: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, D)
    w = tl.load(W + col).to(tl.float32)[None, :]
    acc_w = tl.zeros([D], dtype=tl.float32)
    total_tiles = tl.cdiv(T_TOTAL, ROWS)
    for tile in range(pid, total_tiles, NUM_PROGS):
        row = tile * ROWS + tl.arange(0, ROWS)
        mask = row[:, None] < T_TOTAL
        off = row[:, None] * D + col[None, :]
        s = tl.load(S + off, mask, 0).to(tl.float32)
        dy = tl.load(DY + off, mask, 0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(s * s, 1) * (1.0 / D) + EPS)[:, None]
        sn = s * rstd
        g = dy * w
        mean = tl.sum(g * sn, 1) * (1.0 / D)
        dx_norm = (g - sn * mean[:, None]) * rstd
        if HAS_DS:
            ds = tl.load(DS + off, mask, 0).to(tl.float32)
            dx_tot = (dx_norm.to(DX.dtype.element_ty).to(tl.float32) + ds).to(DX.dtype.element_ty)
            tl.store(DX + off, dx_tot, mask)
        else:
            tl.store(DX + off, dx_norm.to(DX.dtype.element_ty), mask)
        acc_w += tl.sum(dy * sn, 0)
    tl.store(DW + pid * D + col, acc_w)


@triton.jit
def _triton_rmsnorm_fwd_k(
    X, W, Y, T_TOTAL,
    D: tl.constexpr, EPS: tl.constexpr, ROWS: tl.constexpr, NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, D)
    w = tl.load(W + col).to(tl.float32)[None, :]
    total_tiles = tl.cdiv(T_TOTAL, ROWS)
    for tile in range(pid, total_tiles, NUM_PROGS):
        row = tile * ROWS + tl.arange(0, ROWS)
        mask = row[:, None] < T_TOTAL
        off = row[:, None] * D + col[None, :]
        x = tl.load(X + off, mask, 0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / D) + EPS)[:, None]
        y = (x * rstd * w).to(Y.dtype.element_ty)
        tl.store(Y + off, y, mask)


class _TritonAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        x = x.contiguous()
        residual = residual.contiguous()
        weight = weight.contiguous()
        y = torch.empty_like(x)
        s = torch.empty_like(x)
        t_total, d = x.shape[0], x.shape[1]
        if t_total:
            _triton_add_rmsnorm_fwd_k[(_NUM_AIV_PROGS,)](
                x, residual, weight, y, s, t_total, d, eps, 2, _NUM_AIV_PROGS
            )
        ctx.save_for_backward(s, weight)
        ctx.eps = eps
        return y, s

    @staticmethod
    def backward(ctx, grad_y, grad_s):
        s, weight = ctx.saved_tensors
        t_total, d = s.shape[0], s.shape[1]
        if not t_total:
            z = torch.zeros_like(s)
            return z, z, torch.zeros_like(weight), None
        if grad_y is None:
            return grad_s, grad_s, torch.zeros_like(weight), None
        grad_y = grad_y.contiguous()
        dx = torch.empty_like(s)
        partial = torch.empty((_NUM_AIV_PROGS, d), device=s.device, dtype=torch.float32)
        if grad_s is not None:
            grad_s = grad_s.contiguous()
            _triton_add_rmsnorm_bwd_k[(_NUM_AIV_PROGS,)](
                s, weight, grad_y, grad_s, dx, partial, t_total, d, ctx.eps, 2, _NUM_AIV_PROGS, True
            )
        else:
            _triton_add_rmsnorm_bwd_k[(_NUM_AIV_PROGS,)](
                s, weight, grad_y, grad_y, dx, partial, t_total, d, ctx.eps, 2, _NUM_AIV_PROGS, False
            )
        return dx, dx, partial.sum(dim=0).to(weight.dtype), None


def triton_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm for 2D tensors [T, D] (D power-of-2, e.g. 2048)."""
    return _TritonAddRMSNormFn.apply(x, residual, weight, eps)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        x = x.contiguous()
        weight = weight.contiguous()
        y = torch.empty_like(x)
        t_total, d = x.shape[0], x.shape[1]
        if t_total:
            _triton_rmsnorm_fwd_k[(_NUM_AIV_PROGS,)](
                x, weight, y, t_total, d, eps, 2, _NUM_AIV_PROGS
            )
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, weight = ctx.saved_tensors
        t_total, d = x.shape[0], x.shape[1]
        if not t_total:
            return torch.zeros_like(x), torch.zeros_like(weight), None
        grad_y = grad_y.contiguous()
        dx = torch.empty_like(x)
        partial = torch.empty((_NUM_AIV_PROGS, d), device=x.device, dtype=torch.float32)
        _triton_add_rmsnorm_bwd_k[(_NUM_AIV_PROGS,)](
            x, weight, grad_y, grad_y, dx, partial, t_total, d, ctx.eps, 2, _NUM_AIV_PROGS, False
        )
        return dx, partial.sum(dim=0).to(weight.dtype), None


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Standalone RMSNorm for 2D tensors [T, D] matching PyTorch FP32 reference."""
    return _TritonRMSNormFn.apply(x, weight, eps)


# =============================================================================
# 4. Fused ReLU^2 & Zero-extra-VRAM ReLU^2 + DownProj (fuses recompute + bwd)
# =============================================================================

@triton.jit
def _relu2_fwd_persistent(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr, NUM_PROGS: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.cdiv(n_elements, BLOCK)
    for tile in range(pid, total, NUM_PROGS):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + offs, (r * r).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _relu2_bwd_persistent(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr, NUM_PROGS: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.cdiv(n_elements, BLOCK)
    for tile in range(pid, total, NUM_PROGS):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _relu2_recomp_bwd_persistent(
    x_ptr, dy_ptr, y_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr, NUM_PROGS: tl.constexpr
):
    """Single-pass recompute y = relu(x)^2 and backward dx = 2*relu(x)*dy."""
    pid = tl.program_id(0)
    total = tl.cdiv(n_elements, BLOCK)
    for tile in range(pid, total, NUM_PROGS):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + offs, (r * r).to(y_ptr.dtype.element_ty), mask=mask)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedReLU2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n = x_c.numel()
        if n:
            _relu2_fwd_persistent[(_NUM_AIV_PROGS,)](x_c, y, n, 8192, _NUM_AIV_PROGS)
        ctx.save_for_backward(x_c)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        if n:
            _relu2_bwd_persistent[(_NUM_AIV_PROGS,)](x_c, dy_c, dx, n, 8192, _NUM_AIV_PROGS)
        return dx


class FusedReLU2(torch.nn.Module):
    """Drop-in replacement for `lambda x: F.relu(x).square()`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FusedReLU2Fn.apply(x)


class _FusedReLU2DownProjFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, weight, bias):
        u_c = u.contiguous()
        y = torch.empty_like(u_c)
        n = u_c.numel()
        if n:
            _relu2_fwd_persistent[(_NUM_AIV_PROGS,)](u_c, y, n, 8192, _NUM_AIV_PROGS)
        out = torch.nn.functional.linear(y, weight, bias)
        ctx.save_for_backward(u_c, weight)
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        u_c, weight = ctx.saved_tensors
        grad_out_c = grad_out.contiguous()
        dy_act = torch.matmul(grad_out_c, weight)
        y_buf = torch.empty_like(u_c)
        du = torch.empty_like(u_c)
        n = u_c.numel()
        if n:
            _relu2_recomp_bwd_persistent[(_NUM_AIV_PROGS,)](
                u_c, dy_act.contiguous(), y_buf, du, n, 8192, _NUM_AIV_PROGS
            )
        go_2d = grad_out_c.reshape(-1, grad_out_c.shape[-1])
        y_2d = y_buf.reshape(-1, y_buf.shape[-1])
        dw = torch.matmul(go_2d.t(), y_2d)
        db = go_2d.sum(dim=0) if ctx.has_bias else None
        return du, dw, db


def fused_relu2_down_proj(
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ReLU^2 + Linear(down_proj): saves only pre-activation `u` and fuses recompute+bwd."""
    return _FusedReLU2DownProjFn.apply(u, weight, bias)


# =============================================================================
# 5. Fused Two-Stream Packed Sequence Scatter / Gather (replaces IndexPutV2)
# =============================================================================

@triton.jit
def _scatter_rows_kernel(src_ptr, idx_ptr, out_ptr, N, D: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, D)
    for row in range(pid, N, num_progs):
        dst_row = tl.load(idx_ptr + row)
        val = tl.load(src_ptr + row * D + offs)
        tl.store(out_ptr + dst_row * D + offs, val)


@triton.jit
def _gather_rows_kernel(src_ptr, idx_ptr, out_ptr, N, D: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, D)
    for row in range(pid, N, num_progs):
        src_row = tl.load(idx_ptr + row)
        val = tl.load(src_ptr + src_row * D + offs)
        tl.store(out_ptr + row * D + offs, val)


class _FusedPackScatterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, seq_a, seq_b, idx_a, idx_b):
        n_a, n_b = idx_a.numel(), idx_b.numel()
        tail_shape = seq_a.shape[1:]
        a_flat = seq_a.contiguous().view(n_a, -1)
        b_flat = seq_b.contiguous().view(n_b, -1)
        d = a_flat.shape[1]
        out = seq_a.new_empty((n_a + n_b, d))
        _scatter_rows_kernel[(min(_NUM_AIV_PROGS, n_a),)](a_flat, idx_a, out, n_a, D=d)
        _scatter_rows_kernel[(min(_NUM_AIV_PROGS, n_b),)](b_flat, idx_b, out, n_b, D=d)
        ctx.save_for_backward(idx_a, idx_b)
        return out.view((n_a + n_b,) + tail_shape)

    @staticmethod
    def backward(ctx, grad_out):
        idx_a, idx_b = ctx.saved_tensors
        n_a, n_b = idx_a.numel(), idx_b.numel()
        tail_shape = grad_out.shape[1:]
        g_flat = grad_out.contiguous().view(n_a + n_b, -1)
        d = g_flat.shape[1]
        ga = grad_out.new_empty((n_a, d))
        gb = grad_out.new_empty((n_b, d))
        _gather_rows_kernel[(min(_NUM_AIV_PROGS, n_a),)](g_flat, idx_a, ga, n_a, D=d)
        _gather_rows_kernel[(min(_NUM_AIV_PROGS, n_b),)](g_flat, idx_b, gb, n_b, D=d)
        return ga.view((n_a,) + tail_shape), gb.view((n_b,) + tail_shape), None, None


def fused_pack_scatter(
    seq_a: torch.Tensor,
    seq_b: torch.Tensor,
    idx_a: torch.Tensor,
    idx_b: torch.Tensor,
) -> torch.Tensor:
    """Pack two token streams into a single buffer by row indices (D power-of-2 <= 4096)."""
    return _FusedPackScatterFn.apply(seq_a, seq_b, idx_a.contiguous(), idx_b.contiguous())


# =============================================================================
# Standalone Numerical Parity Verification (run on Ascend NPU)
# =============================================================================

if __name__ == "__main__":
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    dtype = torch.bfloat16
    torch.manual_seed(0)

    def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.float(), b.float()
        return (af - bf).norm().item() / (bf.norm().item() + 1e-12)

    # 1. triton_rmsnorm vs PyTorch FP32 reference
    T, D = 8192, 2048
    x = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn(T, D, device=device, dtype=dtype)
    y_tri = triton_rmsnorm(x, w, 1e-5)
    y_tri.backward(dy)
    dx_tri, dw_tri = x.grad.clone(), w.grad.clone()

    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    xf = x2.float()
    y_ref = (w2.float() * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype)
    y_ref.backward(dy)
    print(f"[triton_rmsnorm]     y={rel_l2(y_tri, y_ref):.6f}  dx={rel_l2(dx_tri, x2.grad):.6f}  dw={rel_l2(dw_tri, w2.grad):.6f}")

    # 2. triton_add_rmsnorm vs PyTorch FP32 reference
    r = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    ds = torch.randn(T, D, device=device, dtype=dtype)
    x.grad = w.grad = None
    y_tri, s_tri = triton_add_rmsnorm(x, r, w, 1e-5)
    (y_tri * dy + s_tri * ds).sum().backward()
    dx_tri, dr_tri, dw_tri = x.grad.clone(), r.grad.clone(), w.grad.clone()

    x2, r2, w2 = (t.detach().clone().requires_grad_(True) for t in (x, r, w))
    s_ref = x2 + r2
    sf = s_ref.float()
    y_ref = (w2.float() * sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype)
    (y_ref * dy + s_ref * ds).sum().backward()
    print(f"[triton_add_rmsnorm] y={rel_l2(y_tri, y_ref):.6f}  dx={rel_l2(dx_tri, x2.grad):.6f}  dw={rel_l2(dw_tri, w2.grad):.6f}")

    # 3. FusedReLU2 vs PyTorch reference
    u = torch.randn(4096, 4096, device=device, dtype=dtype, requires_grad=True)
    du_in = torch.randn_like(u)
    y_tri = FusedReLU2()(u)
    y_tri.backward(du_in)
    dx_tri = u.grad.clone()
    u2 = u.detach().clone().requires_grad_(True)
    y_ref = torch.relu(u2.float()).square().to(dtype)
    y_ref.backward(du_in)
    print(f"[FusedReLU2]         y={rel_l2(y_tri, y_ref):.6f}  dx={rel_l2(dx_tri, u2.grad):.6f}")

    # 4. norm_rope vs PyTorch reference
    H = 16
    q = torch.randn(4096, H, 128, device=device, dtype=dtype, requires_grad=True)
    wq = torch.randn(128, device=device, dtype=dtype, requires_grad=True)
    cos = torch.randn(4096, 128, device=device, dtype=dtype)
    sin = torch.randn(4096, 128, device=device, dtype=dtype)
    dq_in = torch.randn_like(q)
    y_tri = norm_rope(q, wq, cos, sin, 1e-5)
    y_tri.backward(dq_in)
    dq_tri, dw_tri = q.grad.clone(), wq.grad.clone()

    q2, wq2 = q.detach().clone().requires_grad_(True), wq.detach().clone().requires_grad_(True)
    qf = q2.float()
    qn = (wq2.float() * qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype)
    rot = torch.cat((-qn[..., 64:], qn[..., :64]), dim=-1)
    y_ref = qn * cos[:, None, :] + rot * sin[:, None, :]
    y_ref.backward(dq_in)
    print(f"[norm_rope]          y={rel_l2(y_tri, y_ref):.6f}  dx={rel_l2(dq_tri, q2.grad):.6f}  dw={rel_l2(dw_tri, wq2.grad):.6f}")

    # 5. fused_pack_scatter vs PyTorch scatter
    na, nb = 1024, 3072
    perm = torch.randperm(na + nb, device=device)
    ia, ib = perm[:na], perm[na:]
    sa = torch.randn(na, 2048, device=device, dtype=dtype, requires_grad=True)
    sb = torch.randn(nb, 2048, device=device, dtype=dtype, requires_grad=True)
    gout = torch.randn(na + nb, 2048, device=device, dtype=dtype)
    out_tri = fused_pack_scatter(sa, sb, ia, ib)
    out_tri.backward(gout)
    ga_tri, gb_tri = sa.grad.clone(), sb.grad.clone()

    sa2, sb2 = sa.detach().clone().requires_grad_(True), sb.detach().clone().requires_grad_(True)
    out_ref = torch.empty(na + nb, 2048, device=device, dtype=dtype)
    out_ref[ia] = sa2
    out_ref[ib] = sb2
    out_ref.backward(gout)
    print(f"[fused_pack_scatter] y={rel_l2(out_tri, out_ref):.6f}  ga={rel_l2(ga_tri, sa2.grad):.6f}  gb={rel_l2(gb_tri, sb2.grad):.6f}")
