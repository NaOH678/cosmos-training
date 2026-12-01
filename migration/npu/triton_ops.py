import os

import torch
import triton
import triton.language as tl

@triton.jit
def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    y = r * r
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

@triton.jit
def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

def _relu2_forward(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n:
        _relu2_fwd_kernel[(triton.cdiv(n, 8192),)](x, y, n, BLOCK=8192)
    return y


def _relu2_backward(x, dy):
    x = x.contiguous()
    dy = dy.contiguous()
    dx = torch.empty_like(x)
    n = x.numel()
    if n:
        _relu2_bwd_kernel[(triton.cdiv(n, 8192),)](x, dy, dx, n, BLOCK=8192)
    return dx


class FusedReLU2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _relu2_forward(x)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return _relu2_backward(x, dy)


class FusedReLU2(torch.nn.Module):
    def forward(self, x):
        return FusedReLU2Function.apply(x)


def patch_npu_inductor_ir():
    """Bypass buggy torch_npu._inductor.codegen.ir.detect_flattened_dims pass (KeyError: 1024 / FloorDiv*NoneType)."""
    import torch_npu._inductor.codegen.ir as npu_ir
    npu_ir.detect_flattened_dims = lambda kernel, index: {}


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


def _pack_scatter_forward(causal_seq, full_seq, causal_idx, full_idx):
    n_c, n_f = causal_idx.numel(), full_idx.numel()
    shape = causal_seq.shape[1:]
    c_flat = causal_seq.contiguous().view(n_c, -1)
    f_flat = full_seq.contiguous().view(n_f, -1)
    d = c_flat.shape[1]
    out = causal_seq.new_empty((n_c + n_f, d))
    if os.environ.get("COSMOS_NPU_PACK_TILED") == "1":
        _launch_pack_rows_tiled(c_flat, f_flat, causal_idx, full_idx, out, False)
    else:
        _scatter_rows_kernel[(min(48, n_c),)](c_flat, causal_idx, out, n_c, D=d)
        _scatter_rows_kernel[(min(48, n_f),)](f_flat, full_idx, out, n_f, D=d)
    return out.view((n_c + n_f,) + shape)


def _pack_scatter_backward(grad_out, causal_idx, full_idx):
    n_c, n_f = causal_idx.numel(), full_idx.numel()
    shape = grad_out.shape[1:]
    g_flat = grad_out.contiguous().view(n_c + n_f, -1)
    d = g_flat.shape[1]
    gc = grad_out.new_empty((n_c, d))
    gf = grad_out.new_empty((n_f, d))
    if os.environ.get("COSMOS_NPU_PACK_TILED") == "1":
        _launch_pack_rows_tiled(gc, gf, causal_idx, full_idx, g_flat, True)
    else:
        _gather_rows_kernel[(min(48, n_c),)](g_flat, causal_idx, gc, n_c, D=d)
        _gather_rows_kernel[(min(48, n_f),)](g_flat, full_idx, gf, n_f, D=d)
    return gc.view((n_c,) + shape), gf.view((n_f,) + shape)


class FusedPackScatterFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, causal_seq, full_seq, causal_idx, full_idx):
        ctx.save_for_backward(causal_idx, full_idx)
        return _pack_scatter_forward(causal_seq, full_seq, causal_idx, full_idx)

    @staticmethod
    def backward(ctx, grad_out):
        gc, gf = _pack_scatter_backward(grad_out, *ctx.saved_tensors)
        return gc, gf, None, None


def fused_pack_scatter(causal_seq, full_seq, causal_idx, full_idx, *, compiled=False):
    n_c = causal_idx.shape[0]
    n_f = full_idx.shape[0]
    if n_c == 0 or n_f == 0 or causal_seq.shape[0] < n_c or full_seq.shape[0] < n_f:
        return None
    d = 1
    for dim in causal_seq.shape[1:]:
        d *= dim
    if d == 0 or d > 4096 or (d & (d - 1)) != 0:
        return None
    if causal_seq.shape[0] != n_c:
        causal_seq = causal_seq[:n_c]
    if full_seq.shape[0] != n_f:
        full_seq = full_seq[:n_f]
    if compiled:
        from migration.npu.compiled_fusions import pack_scatter

        return pack_scatter(causal_seq, full_seq, causal_idx, full_idx)
    return FusedPackScatterFunction.apply(causal_seq, full_seq, causal_idx, full_idx)


@triton.jit
def _pack_rows_tiled(C, F, CI, FI, Packed, NC, NF, D: tl.constexpr, ROWS: tl.constexpr, GATHER: tl.constexpr):
    causal_tiles = tl.cdiv(NC, ROWS)
    tiles = causal_tiles + tl.cdiv(NF, ROWS)
    lane = tl.arange(0, ROWS)
    col = tl.arange(0, D)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        if tile < causal_tiles:
            row = tile * ROWS + lane
            packed_row = tl.load(CI + row, row < NC, 0)
            offset = row[:, None] * D + col[None, :]
            packed_offset = packed_row[:, None] * D + col[None, :]
            if GATHER:
                val = tl.load(Packed + packed_offset, row[:, None] < NC, 0)
                tl.store(C + offset, val, row[:, None] < NC)
            else:
                val = tl.load(C + offset, row[:, None] < NC, 0)
                tl.store(Packed + packed_offset, val, row[:, None] < NC)
        else:
            row = (tile - causal_tiles) * ROWS + lane
            packed_row = tl.load(FI + row, row < NF, 0)
            offset = row[:, None] * D + col[None, :]
            packed_offset = packed_row[:, None] * D + col[None, :]
            if GATHER:
                val = tl.load(Packed + packed_offset, row[:, None] < NF, 0)
                tl.store(F + offset, val, row[:, None] < NF)
            else:
                val = tl.load(F + offset, row[:, None] < NF, 0)
                tl.store(Packed + packed_offset, val, row[:, None] < NF)


def _launch_pack_rows_tiled(causal, full, causal_idx, full_idx, packed, gather):
    nc, nf = causal_idx.numel(), full_idx.numel()
    width = packed.numel() // (nc + nf)
    rows = min(8, 8192 // width)
    tiles = triton.cdiv(nc, rows) + triton.cdiv(nf, rows)
    _pack_rows_tiled[(min(48, tiles),)](
        causal, full, causal_idx.contiguous(), full_idx.contiguous(), packed, nc, nf, width, rows, gather,
    )
