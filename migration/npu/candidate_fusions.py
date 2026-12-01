"""Opt-in Ascend training fusions for the ab15 experiments."""

import torch
import triton
import triton.language as tl

_NUM_AIV_PROGS = 48


@triton.jit
def _norm_rope_fwd(
    X, W, C, S, Y,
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
    # Target ~64 rows per tile to fit safely in 192KB UB on Ascend 910B2
    if heads <= 16:
        return 4
    return 2


@torch.library.custom_op("cosmos_npu::norm_rope", mutates_args=())
def norm_rope(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float) -> torch.Tensor:
    x, weight, cos, sin = (t.contiguous() for t in (x, weight, cos, sin))
    out = torch.empty_like(x)
    t_total = x.shape[0]
    heads = x.shape[1]
    if t_total:
        tok_tile = _select_tok_tile(heads)
        _norm_rope_fwd[(_NUM_AIV_PROGS,)](x, weight, cos, sin, out, t_total, heads, eps, tok_tile, _NUM_AIV_PROGS)
    return out


norm_rope.register_fake(lambda x, weight, cos, sin, eps: torch.empty_like(x, memory_format=torch.contiguous_format))


@torch.library.custom_op("cosmos_npu::norm_rope_backward", mutates_args=())
def norm_rope_backward(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, grad: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, weight, cos, sin, grad = (t.contiguous() for t in (x, weight, cos, sin, grad))
    dx = torch.empty_like(x)
    t_total = x.shape[0]
    heads = x.shape[1]
    if not t_total:
        return dx, torch.zeros_like(weight)
    tok_tile = _select_tok_tile(heads)
    partial = torch.empty((_NUM_AIV_PROGS, 128), device=x.device, dtype=torch.float32)
    _norm_rope_bwd[(_NUM_AIV_PROGS,)](x, weight, cos, sin, grad, dx, partial, t_total, heads, eps, tok_tile, _NUM_AIV_PROGS)
    return dx, partial.sum(dim=0).to(weight.dtype)


@norm_rope_backward.register_fake
def _norm_rope_backward_fake(x, weight, cos, sin, grad, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(weight)


def _norm_rope_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.eps = inputs[4]


def _norm_rope_autograd(ctx, grad):
    dx, dw = norm_rope_backward(*ctx.saved_tensors, grad, ctx.eps)
    return dx, dw, None, None, None


norm_rope.register_autograd(_norm_rope_autograd, setup_context=_norm_rope_setup)


@torch.library.custom_op("cosmos_npu::residual_rmsnorm", mutates_args=())
def residual_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.npu.npu_add_rms_norm(x, residual, weight, eps)


@residual_rmsnorm.register_fake
def _residual_rmsnorm_fake(x, residual, weight, eps):
    return torch.empty_like(x), x.new_empty((*x.shape[:-1], 1), dtype=torch.float32), torch.empty_like(x)


@torch.library.custom_op("cosmos_npu::residual_rmsnorm_backward", mutates_args=())
def residual_rmsnorm_backward(
    grad: torch.Tensor, summed: torch.Tensor, weight: torch.Tensor, inv: torch.Tensor, grad_summed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx, dw = torch.ops.npu.npu_rms_norm_backward(grad, summed, weight, inv)
    return dx + grad_summed, dw


@residual_rmsnorm_backward.register_fake
def _residual_rmsnorm_backward_fake(grad, summed, weight, inv, grad_summed):
    return torch.empty_like(summed), torch.empty_like(weight)


def _residual_setup(ctx, inputs, output):
    _, inv, summed = output
    ctx.mark_non_differentiable(inv)
    ctx.save_for_backward(summed, inputs[2], inv)


def _residual_autograd(ctx, grad, grad_inv, grad_summed):
    dx, dw = residual_rmsnorm_backward(grad, *ctx.saved_tensors, grad_summed)
    return dx, dx, dw, None


residual_rmsnorm.register_autograd(_residual_autograd, setup_context=_residual_setup)


def local_norm_weight(norm):
    weight = norm.weight
    return weight.to_local() if hasattr(weight, "to_local") else weight


# ==================== Pure Triton Add+RMSNorm & RMSNorm (D=2048, 48p persistent) ====================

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
        t_total = x.shape[0]
        d = x.shape[1]
        if t_total:
            _triton_add_rmsnorm_fwd_k[(_NUM_AIV_PROGS,)](x, residual, weight, y, s, t_total, d, eps, 2, _NUM_AIV_PROGS)
        ctx.save_for_backward(s, weight)
        ctx.eps = eps
        return y, s

    @staticmethod
    def backward(ctx, grad_y, grad_s):
        s, weight = ctx.saved_tensors
        t_total = s.shape[0]
        d = s.shape[1]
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
            _triton_add_rmsnorm_bwd_k[(_NUM_AIV_PROGS,)](s, weight, grad_y, grad_s, dx, partial, t_total, d, ctx.eps, 2, _NUM_AIV_PROGS, True)
        else:
            _triton_add_rmsnorm_bwd_k[(_NUM_AIV_PROGS,)](s, weight, grad_y, grad_y, dx, partial, t_total, d, ctx.eps, 2, _NUM_AIV_PROGS, False)
        return dx, dx, partial.sum(dim=0).to(weight.dtype), None


def triton_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _TritonAddRMSNormFn.apply(x, residual, weight, eps)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        x = x.contiguous()
        weight = weight.contiguous()
        y = torch.empty_like(x)
        t_total = x.shape[0]
        d = x.shape[1]
        if t_total:
            _triton_rmsnorm_fwd_k[(_NUM_AIV_PROGS,)](x, weight, y, t_total, d, eps, 2, _NUM_AIV_PROGS)
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, weight = ctx.saved_tensors
        t_total = x.shape[0]
        d = x.shape[1]
        if not t_total:
            return torch.zeros_like(x), torch.zeros_like(weight), None
        grad_y = grad_y.contiguous()
        dx = torch.empty_like(x)
        partial = torch.empty((_NUM_AIV_PROGS, d), device=x.device, dtype=torch.float32)
        _triton_add_rmsnorm_bwd_k[(_NUM_AIV_PROGS,)](x, weight, grad_y, grad_y, dx, partial, t_total, d, ctx.eps, 2, _NUM_AIV_PROGS, False)
        return dx, partial.sum(dim=0).to(weight.dtype), None


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _TritonRMSNormFn.apply(x, weight, eps)


# ==================== Zero-extra-VRAM FusedReLU2 + DownProj (fuses SAC recompute + bwd) ====================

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
def _relu2_recomp_bwd_persistent(x_ptr, dy_ptr, y_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr, NUM_PROGS: tl.constexpr):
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
        # 1. dy_act = grad_out @ weight  ([..., H] @ [H, M] -> [..., M])
        dy_act = torch.matmul(grad_out_c, weight)
        # 2. Single fused Triton pass over u_c: recompute y = relu(u)^2 AND du = 2*relu(u)*dy_act
        y_buf = torch.empty_like(u_c)
        du = torch.empty_like(u_c)
        n = u_c.numel()
        if n:
            _relu2_recomp_bwd_persistent[(_NUM_AIV_PROGS,)](u_c, dy_act.contiguous(), y_buf, du, n, 8192, _NUM_AIV_PROGS)
        # 3. dW = grad_out^T @ y_buf
        go_2d = grad_out_c.reshape(-1, grad_out_c.shape[-1])
        y_2d = y_buf.reshape(-1, y_buf.shape[-1])
        dw = torch.matmul(go_2d.t(), y_2d)
        db = go_2d.sum(dim=0) if ctx.has_bias else None
        return du, dw, db


def fused_relu2_down_proj(u: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return _FusedReLU2DownProjFn.apply(u, weight, bias)
