# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""COSMOS_NPU_HYOPS_*: route fused QK-norm+RoPE / add+RMSNorm / pack-scatter
through the 48-core AscendC op set in combined_op (``hyops_ext.so``).

Three independent gates, each degrade-safe (any missing build dir, custom-op
path, dtype or shape mismatch falls back to the caller's existing vendor or
eager path, so they are safe to leave on):

* ``COSMOS_NPU_HYOPS_QKROPE=1`` -- ``qk_norm_rope`` fuses per-head RMSNorm
  (optional) + GPT-NeoX half-rotation RoPE.  Op bench T=52368, 48 cores:
  fwd 1.12 ms vs 1.40 ms vendor chain, bwd 2.62 ms vs 4.49 ms.
* ``COSMOS_NPU_HYOPS_ADDRMS=1`` -- ``add_rms_norm`` fuses ``x + residual``
  with the following RMSNorm (op bench T=8192 H=2048: fwd 0.66 vs 1.33 ms).
  The backward is ``rms_norm_grad`` plus the incoming residual-stream grad.
* ``COSMOS_NPU_HYOPS_PACK=1`` -- ``pack_scatter`` replaces the two
  ``out[idx] = src`` scatters in ``sequence_packing.runtime`` (fwd 0.16 vs
  0.59 ms at 8k rows x 1024); the backward stays vendor ``index_select``,
  which already sits at the HBM bandwidth ceiling.
* ``COSMOS_NPU_HYOPS_CROSSADD=1`` -- cross-layer variant of ADDRMS: instead
  of summing ``residual + mlp_out`` at the end of every layer and re-reading
  that sum in the next layer's input RMSNorm, ``(residual, mlp_out)`` is
  carried across the boundary and the same ``add_rms_norm`` kernel fuses the
  add into the input norm (one elementwise add kernel fewer per layer and
  stream).  The sum is materialised once, after the last layer.  Backward is
  the same ``rms_norm_grad`` + incoming residual grad.

The Ascend op master reads ASCEND_CUSTOM_OPP_PATH when it first initialises,
so the env is registered at IMPORT time (same pattern as ``rmsnorm_npu.py``);
import this module before the first NPU kernel launch (the call sites do).
All ops run on the current NPU stream.  Weights are the model's fp32
``nn.Parameter`` norm weights; FSDP2 DTensor params are passed as
``to_local()`` -- norm weights are replicated, exactly like the
COSMOS_NPU_RMSNORM paths.
"""

import os
import sys

import torch

from cosmos_framework.utils import gate_probe

_STATE = {"tried": False, "ext": None}

_BUILD_DIR = os.environ.get(
    "HYOPS_BUILD_DIR", "/deeplink/hongyijun/cosmos/hyops_tests/build"
)
_OPP = os.environ.get(
    "HYOPS_OPP_PATH",
    "/deeplink/hongyijun/cosmos/combined_op/custom_opp/vendors/customize",
)
_BLOCKS = int(os.environ.get("COSMOS_NPU_HYOPS_BLOCKS", "48"))

GATE_QKROPE = os.environ.get("COSMOS_NPU_HYOPS_QKROPE") == "1"
GATE_ADDRMS = os.environ.get("COSMOS_NPU_HYOPS_ADDRMS") == "1"
GATE_PACK = os.environ.get("COSMOS_NPU_HYOPS_PACK") == "1"
# Cross-layer variant of ADDRMS: the previous layer's (residual, mlp_out) pair
# is carried into this layer's input RMSNorm instead of the pre-summed tensor.
GATE_CROSS = os.environ.get("COSMOS_NPU_HYOPS_CROSSADD") == "1"

_COUNT = {}
_DEBUG = os.environ.get("COSMOS_NPU_HYOPS_DEBUG") == "1"
if _DEBUG:
    import atexit

    atexit.register(
        lambda: sys.stderr.write(f"[hyops-dbg] calls={_COUNT}\n") or sys.stderr.flush()
    )


def _count(name):
    if _DEBUG:
        _COUNT[name] = _COUNT.get(name, 0) + 1


def _register_env():
    """Register the custom opp into the process env at IMPORT time.

    Mirrors ``cosmos_framework/utils/rmsnorm_npu.py``: setting
    ASCEND_CUSTOM_OPP_PATH lazily (at the first fused forward) leaves the
    ops unregistered and the aclnn GetWorkspaceSize call fails.
    """
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = _OPP + ":" + os.environ.get(
        "ASCEND_CUSTOM_OPP_PATH", ""
    )
    lib = _OPP + "/op_api/lib"
    if lib not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = lib + ":" + os.environ.get(
            "LD_LIBRARY_PATH", ""
        )
    if _BUILD_DIR not in sys.path:
        sys.path.insert(0, _BUILD_DIR)


if GATE_QKROPE or GATE_ADDRMS or GATE_PACK or GATE_CROSS:
    _register_env()


def _load():
    if _BUILD_DIR not in sys.path:
        sys.path.insert(0, _BUILD_DIR)
    import torch_npu  # noqa: F401 - PrivateUse1 runtime must be loaded
    import hyops_ext

    sys.stderr.write(f"[hyops_npu] fused AscendC ops active ({_BUILD_DIR})\n")
    sys.stderr.flush()
    return hyops_ext


def enabled() -> bool:
    if not (GATE_QKROPE or GATE_ADDRMS or GATE_PACK or GATE_CROSS):
        return False
    if not _STATE["tried"]:
        _STATE["tried"] = True
        try:
            _STATE["ext"] = _load()
        except Exception as exc:  # noqa: BLE001 - gate must degrade, not crash
            sys.stderr.write(f"[hyops_npu] load failed, using fallback: {exc}\n")
            sys.stderr.flush()
    return _STATE["ext"] is not None


def _stream():
    return torch.npu.current_stream().npu_stream


def _norm_weight(mod):
    """fp32 local weight of an RMSNorm module, or None for nn.Identity."""
    if isinstance(mod, torch.nn.Identity):
        return None
    weight = getattr(mod, "weight", None)
    if weight is None:
        return None
    if hasattr(weight, "to_local"):  # FSDP2 DTensor; norm weights are replicated
        weight = weight.to_local()
    weight = weight.contiguous()
    if weight.dtype != torch.float32:
        weight = weight.float()
    return weight


def _norm_eps(mod):
    # Nemotron RMSNorm exposes ``variance_epsilon``; other families use ``eps``.
    eps = getattr(mod, "variance_epsilon", None)
    if eps is None:
        eps = getattr(mod, "eps", 1e-5)
    return float(eps)


_DUMMY_W = {}


def _dummy_w(dim, device):
    key = (dim, device)
    w = _DUMMY_W.get(key)
    if w is None:
        w = torch.zeros(dim, dtype=torch.float32, device=device)
        _DUMMY_W[key] = w
    return w


def _qk_ok(q, k, cos, sin):
    return (
        q.dim() == 3
        and k.dim() == 3
        and q.shape[0] > 0
        and q.shape[0] == k.shape[0]
        and q.shape[2] == k.shape[2]
        and cos.dim() == 2
        and cos.shape == sin.shape
        and cos.shape[0] == q.shape[0]
        and cos.shape[1] == q.shape[2]
        and k.shape[2] == 128
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


class _QkNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, qw, kw, cos, sin, eps, normq, normk):
        qo, ko = _STATE["ext"].qk_norm_rope(
            q, k, qw, kw, cos, sin, float(eps),
            int(normq), int(normk), 1, 1, 1, _BLOCKS, _stream(),
        )
        ctx.save_for_backward(q, k, qw, kw, cos, sin)
        ctx.cfg = (float(eps), int(normq), int(normk))
        return qo, ko

    @staticmethod
    def backward(ctx, gq, gk):
        q, k, qw, kw, cos, sin = ctx.saved_tensors
        eps, normq, normk = ctx.cfg
        dq, dk, dqw, dkw = _STATE["ext"].qk_norm_rope_grad(
            gq.contiguous(), gk.contiguous(), q, k, qw, kw, cos, sin, eps,
            normq, normk, 1, 1, 1, _BLOCKS, _stream(),
        )
        return (
            dq, dk,
            dqw.sum(0).to(qw.dtype) if normq else None,
            dkw.sum(0).to(kw.dtype) if normk else None,
            None, None, None, None, None,
        )


class _QkNormRopeKFn(torch.autograd.Function):
    """K-only norm+RoPE (q side disabled); one input tensor k."""

    @staticmethod
    def forward(ctx, k, kw, cos, sin, eps):
        dummy_w = _dummy_w(k.shape[2], k.device)
        _, ko = _STATE["ext"].qk_norm_rope(
            k, k, dummy_w, kw, cos, sin, float(eps),
            0, 1, 0, 1, 1, _BLOCKS, _stream(),
        )
        ctx.save_for_backward(k, kw, cos, sin)
        ctx.eps = float(eps)
        return ko

    @staticmethod
    def backward(ctx, gk):
        k, kw, cos, sin = ctx.saved_tensors
        dummy_w = _dummy_w(k.shape[2], k.device)
        _, dk, _, dkw = _STATE["ext"].qk_norm_rope_grad(
            gk.contiguous(), gk.contiguous(), k, k, dummy_w, kw, cos, sin,
            ctx.eps, 0, 1, 0, 1, 1, _BLOCKS, _stream(),
        )
        return dk, dkw.sum(0).to(kw.dtype), None, None, None


def qk_norm_rope_packed(qn, kn, q, k, cos, sin):
    """Fused per-head RMSNorm (per module; Identity = skip) + RoPE on packed
    tokens.  q [T,Hq,D], k [T,Hk,D], cos/sin [T,D] bf16.  Returns
    ``(qo, ko)`` or None when the vendor chain must run instead."""
    if not GATE_QKROPE or not enabled():
        return None
    qw = _norm_weight(qn)
    kw = _norm_weight(kn)
    if not _qk_ok(q, k, cos, sin):
        return None
    if (qw is not None and qw.numel() != q.shape[2]) or (
        kw is not None and kw.numel() != k.shape[2]
    ):
        return None
    normq, normk = qw is not None, kw is not None
    if qw is None:
        qw = _dummy_w(q.shape[2], q.device)
    if kw is None:
        kw = _dummy_w(k.shape[2], k.device)
    eps = _norm_eps(qn) if normq else _norm_eps(kn)
    _count("qk")
    return _QkNormRopeFn.apply(q, k, qw, kw, cos, sin, eps, normq, normk)


def qk_norm_rope_k(kn, k, cos, sin):
    """K-only fused RMSNorm + RoPE (used for the und K pack that feeds
    gen->und cross attention).  Returns ``ko`` or None."""
    if not GATE_QKROPE or not enabled():
        return None
    kw = _norm_weight(kn)
    if kw is None or kw.numel() != k.shape[2]:
        return None
    if not _qk_ok(k, k, cos, sin):
        return None
    _count("qk_k")
    return _QkNormRopeKFn.apply(k, kw, cos, sin, _norm_eps(kn))


class _AddRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, w, eps):
        y, s = _STATE["ext"].add_rms_norm(
            x, residual, w, float(eps), _BLOCKS, _stream()
        )
        # s == x + residual is returned as well so the caller can keep the
        # residual stream; its grad comes in as ``gs``.
        ctx.save_for_backward(s, w)
        ctx.eps = float(eps)
        return y, s

    @staticmethod
    def backward(ctx, gy, gs):
        s, w = ctx.saved_tensors
        ds, dw = _STATE["ext"].rms_norm_grad(
            gy.contiguous(), s, w, ctx.eps, _stream()
        )
        dx = ds + gs if gs is not None else ds
        return dx, dx, dw.sum(0).to(w.dtype), None


def _add_rms_norm(mod, x, residual, tag):
    w = _norm_weight(mod)
    if w is None or x.dim() != 2 or residual.shape != x.shape:
        return None
    if x.shape[0] == 0 or x.shape[1] != w.numel():
        return None
    if not (
        x.dtype == residual.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.is_contiguous()
    ):
        return None
    _count(tag)
    gate_probe.hit("hyops_kernel_" + tag)
    y, s = _AddRmsNormFn.apply(x, residual, w, _norm_eps(mod))
    return y, s


def add_rms_norm_packed(mod, x, residual):
    """Fused ``y = rmsnorm(x + residual) * w``; also returns ``s = x+residual``
    for the residual stream.  Returns ``(y, s)`` or None."""
    if not GATE_ADDRMS or not enabled():
        return None
    return _add_rms_norm(mod, x, residual, "addrms")


def add_rms_norm_cross(mod, x, residual):
    """Same op as :func:`add_rms_norm_packed` but gated by
    ``COSMOS_NPU_HYOPS_CROSSADD`` -- used at the layer input, where ``x`` is
    the previous layer's MLP output and ``residual`` its pre-add stream."""
    if not GATE_CROSS or not enabled():
        return None
    return _add_rms_norm(mod, x, residual, "crossadd")


class _PackFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src1, idx1, src2, idx2):
        gate_probe.hit("hyops_pack_kernel")
        out = _STATE["ext"].pack_scatter(src1, idx1, src2, idx2, _BLOCKS, _stream())
        ctx.save_for_backward(idx1, idx2)
        return out

    @staticmethod
    def backward(ctx, g):
        # Fused gather bwd is HBM-bound and slower than index_select
        # (0.188 vs 0.109 ms), so the scatter stays one-way.
        idx1, idx2 = ctx.saved_tensors
        return (
            torch.index_select(g, 0, idx1.long()), None,
            torch.index_select(g, 0, idx2.long()), None,
        )


def pack_scatter(src1, idx1, src2, idx2):
    """out[idx1] = src1; out[idx2] = src2; rows in [n1+n2].  int32 indices on
    NPU, bf16 rows.  Returns the packed tensor or None."""
    if not GATE_PACK or not enabled():
        _count("pack_skip_gate")
        return None
    if idx1.dtype not in (torch.int32, torch.int64):
        _count("pack_skip_idxdtype")
        return None
    if idx1.device.type != "npu" or src1.device.type != "npu":
        _count("pack_skip_device")
        return None
    if not (src1.is_contiguous() and src2.is_contiguous()):
        _count("pack_skip_contig")
        return None
    if idx1.dtype != torch.int32:
        idx1 = idx1.to(torch.int32)
    if idx2.dtype != torch.int32:
        idx2 = idx2.to(torch.int32)
    n1 = int(idx1.numel())
    n2 = int(idx2.numel())
    if src1.shape[0] < n1 or src2.shape[0] < n2:
        _count("pack_skip_rows")
        return None
    src1 = src1[:n1] if src1.shape[0] != n1 else src1
    src2 = src2[:n2] if src2.shape[0] != n2 else src2
    if src1.shape[0] == 0 and src2.shape[0] == 0:
        _count("pack_skip_empty")
        return None
    _count("pack")
    return _PackFn.apply(src1, idx1, src2, idx2)
