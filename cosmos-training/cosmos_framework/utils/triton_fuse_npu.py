# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""COSMOS_NPU_TRITONFUSE_*: route fused QK-norm+RoPE / add+RMSNorm / relu2
through shichaojian's 48-AIV persistent Triton kernels
(``ascend_triton_fusions.py``, the file shared as
``ascend_triton_fusions_shared.py``, parity-verified against the NVIDIA
reference in their parity jobs).

The kernels are plain ``triton.jit`` (no custom CANN op package): they need
``triton_ascend`` importable, which the image's ``/opt/cosmos-npu-env`` does
not ship.  Put a triton-ascend install on ``PYTHONPATH`` (tested with
``/intern-delivery-shared/duyuanbo/xtuner/xtuner-ncp1125/triton_envs/
triton_ascend-3.2.2.post2``); this adapter imports lazily and degrades to the
caller's fallback when triton is missing.

Gates (master ``COSMOS_NPU_TRITONFUSE=1`` turns all three on; each sub-gate
``COSMOS_NPU_TRITONFUSE_QKROPE/ADDRMS/RELU2`` explicitly ``0`` disables it):

* QKROPE -- ``norm_rope``: per-head RMSNorm (weight fp32, exact fp32 norm,
  bf16 rounding exactly where the vendor chain does it) + GPT-NeoX RoPE in
  one kernel per tensor, fwd and bwd.
* ADDRMS -- ``triton_add_rmsnorm``: ``y = rmsnorm(x + residual) * w`` plus the
  sum ``s = x + residual`` for the residual stream, one kernel.
* RELU2 -- ``FusedReLU2`` as ``ACT2FN['relu2']`` (weaker variant of, and
  mutually exclusive with, the aclnnSquaredRelu path in ``relu2_npu``).

The API mirrors ``hyops_npu`` (same module/weight handling, same "return None
-> fall back" contract) so the call sites can try Triton first and then the
AscendC gates.
"""

import os
import sys

import torch

from cosmos_framework.utils import gate_probe

_STATE = {"tried": False, "af": None}


def _gate(name):
    v = os.environ.get(name)
    if v is not None:
        return v == "1"
    return os.environ.get("COSMOS_NPU_TRITONFUSE") == "1"


GATE_QKROPE = _gate("COSMOS_NPU_TRITONFUSE_QKROPE")
GATE_ADDRMS = _gate("COSMOS_NPU_TRITONFUSE_ADDRMS")
GATE_RELU2 = _gate("COSMOS_NPU_TRITONFUSE_RELU2")

_COUNT = {}
_DEBUG = os.environ.get("COSMOS_NPU_TRITONFUSE_DEBUG") == "1"
if _DEBUG:
    import atexit

    atexit.register(
        lambda: sys.stderr.write(f"[tritonfuse-dbg] calls={_COUNT}\n") or sys.stderr.flush()
    )


def _count(name):
    if _DEBUG:
        _COUNT[name] = _COUNT.get(name, 0) + 1


def _load():
    import torch_npu  # noqa: F401 - PrivateUse1 runtime must be loaded
    from cosmos_framework.utils import ascend_triton_fusions

    sys.stderr.write("[triton_fuse_npu] Triton persistent fusions active\n")
    sys.stderr.flush()
    return ascend_triton_fusions


def enabled() -> bool:
    if not (GATE_QKROPE or GATE_ADDRMS or GATE_RELU2):
        return False
    if not _STATE["tried"]:
        _STATE["tried"] = True
        try:
            _STATE["af"] = _load()
        except Exception as exc:  # noqa: BLE001 - gate must degrade, not crash
            sys.stderr.write(f"[triton_fuse_npu] load failed, using fallback: {exc}\n")
            sys.stderr.flush()
    return _STATE["af"] is not None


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
    eps = getattr(mod, "variance_epsilon", None)
    if eps is None:
        eps = getattr(mod, "eps", 1e-5)
    return float(eps)


def _qk_ok(q, k, cos, sin):
    # Their kernel hardcodes head_dim=128 and GPT-NeoX halves.
    return (
        q.dim() == 3
        and k.dim() == 3
        and q.shape[0] > 0
        and q.shape[0] == k.shape[0]
        and q.shape[2] == 128
        and k.shape[2] == 128
        and cos.dim() == 2
        and cos.shape == sin.shape
        and cos.shape[0] == q.shape[0]
        and cos.shape[1] == 128
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


def qk_norm_rope_packed(qn, kn, q, k, cos, sin):
    """Fused per-head RMSNorm + RoPE on packed q/k [T,H,128].

    Returns ``(qo, ko)`` or None when the vendor chain must run (Identity
    norm, non-128 head_dim, non-bf16, non-contiguous).
    """
    if not GATE_QKROPE or not enabled():
        return None
    qw = _norm_weight(qn)
    kw = _norm_weight(kn)
    if qw is None or kw is None:  # their op cannot emulate a skipped norm
        return None
    if qw.numel() != 128 or kw.numel() != 128:
        return None
    if not _qk_ok(q, k, cos, sin):
        return None
    af = _STATE["af"]
    _count("qk")
    gate_probe.hit("triton_fuse_qkrope")
    qo = af.norm_rope(q, qw, cos, sin, _norm_eps(qn))
    ko = af.norm_rope(k, kw, cos, sin, _norm_eps(kn))
    return qo, ko


def qk_norm_rope_k(kn, k, cos, sin):
    """K-only fused RMSNorm + RoPE (und K pack feeding gen->und attention)."""
    if not GATE_QKROPE or not enabled():
        return None
    kw = _norm_weight(kn)
    if kw is None or kw.numel() != 128:
        return None
    if not _qk_ok(k, k, cos, sin):
        return None
    _count("qk_k")
    return _STATE["af"].norm_rope(k, kw, cos, sin, _norm_eps(kn))


def _row_norm_ok(x, residual, d):
    # Their kernels index rows with tl.arange(0, D): D must be a power of 2.
    return (
        x.dim() == 2
        and residual.shape == x.shape
        and x.shape[0] > 0
        and x.shape[1] == d
        and d > 0
        and (d & (d - 1)) == 0
        and x.dtype == residual.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.is_contiguous()
    )


def add_rms_norm_packed(mod, x, residual):
    """Fused ``y = rmsnorm(x + residual) * w``; also returns ``s = x+residual``
    for the residual stream.  Returns ``(y, s)`` or None."""
    if not GATE_ADDRMS or not enabled():
        return None
    w = _norm_weight(mod)
    if w is None:
        return None
    if not _row_norm_ok(x, residual, w.numel()):
        return None
    _count("addrms")
    gate_probe.hit("triton_fuse_addrms")
    return _STATE["af"].triton_add_rmsnorm(x, residual, w, _norm_eps(mod))


def relu2(x):
    if x.device is None or x.device.type != "npu":
        return torch.nn.functional.relu(x).square()
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return torch.nn.functional.relu(x).square()
    _count("relu2")
    gate_probe.hit("triton_fuse_relu2")
    if os.environ.get("COSMOS_NPU_TRITONFUSE_RELU2_GRID") == "1":
        # Faithful copy of their prod kernel (apply_compile -> triton_ops.FusedReLU2):
        # plain grid, one program per 8192-element tile.
        from cosmos_framework.utils import relu2_triton_grid

        return relu2_triton_grid.fused_relu2(x)
    return _STATE["af"].FusedReLU2()(x)


class _Relu2Act(object):
    """ACT2FN entry; zero-arg call returns self (some configs do ACT2FN[k]())."""

    def __call__(self, *a):
        return self if not a else relu2(a[0])


def install() -> None:
    """Override ACT2FN['relu2'] with the Triton kernel when the gate is on."""
    if not GATE_RELU2 or not enabled():
        return
    from transformers.activations import ACT2FN

    ACT2FN["relu2"] = _Relu2Act()
    sys.stderr.write("[triton_fuse_npu] ACT2FN['relu2'] -> Triton FusedReLU2\n")
    sys.stderr.flush()
