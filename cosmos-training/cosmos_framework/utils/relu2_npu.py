# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""COSMOS_NPU_RELU2=1: route the 'relu2' activation through the CANN
aclnnSquaredRelu custom op.

The geometric (diffusion) expert MLP activates with ``relu2`` =
``F.relu(x).square()``, which on Ascend lowers to three kernels per call
(Relu + Pows in forward, ReluGrad in backward; profiled ~260 ms/step at
8x910B, batch 16/rank).  The custom op fuses forward to one kernel and
uses a dedicated SquaredReluGrad kernel in backward (op-level bench:
fwd 2.04x, bwd 4.89x, bit-identical across bf16/fp16/fp32).

The extension is loaded lazily; any failure (missing build dir, CANN
custom-op path unset, dtype not covered) falls back to the eager
``F.relu(x).square()`` formulation, so the gate is safe to leave on.

Wiring: ``install()`` registers the fused callable in
``transformers.activations.ACT2FN`` before model construction.  The
official source of the relu2 fallback is
``model/generator/reasoner/nemotron_3_dense_vl/nemotron_3_dense_vl.py``
(``if "relu2" not in ACT2FN``), which will not overwrite an existing
entry, and ``modeling_utils.MLPconnector`` captures ``ACT2FN[hidden_act]``
at construction time -- so whichever import runs first, the fused version
wins when the gate is on.
"""

import os
import sys

import torch

from cosmos_framework.utils import gate_probe

_STATE = {"tried": False, "fn": None}


def _load():
    build_dir = os.environ.get(
        "RELU2_BUILD_DIR", "/deeplink/hongyijun/cosmos/relu2_op/build"
    )
    # Default to the COMBINED vendors dir, not relu2_op's own copy: both ship
    # a libcust_opapi.so with the same SONAME.  If relu2's copy is loaded
    # first, hyops_ext resolves its aclnnHy* dependency against it and fails
    # with "undefined symbol: aclnnHyQkNormRope" (silently degrading the
    # hyops gates to eager).  The combined lib exports every symbol of both.
    opp = os.environ.get(
        "RELU2_OPP_PATH",
        "/deeplink/hongyijun/cosmos/combined_op/custom_opp/vendors/customize",
    )
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = opp + ":" + os.environ.get(
        "ASCEND_CUSTOM_OPP_PATH", ""
    )
    lib = opp + "/op_api/lib"
    if lib not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = lib + ":" + os.environ.get(
            "LD_LIBRARY_PATH", ""
        )
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    # Preload the combined libcust_opapi.so (exports every aclnn* symbol of
    # both the relu2 and hyops op sets) so it claims the "libcust_opapi.so"
    # SONAME before any extension import.  relu2_ext and hyops_ext each carry
    # a RUNPATH pointing at their OWN vendor dir's libcust_opapi.so (same
    # SONAME, different symbol tables): whichever loads first wins the SONAME
    # for the whole process and the loser fails symbol resolution (seen as
    # hyops_ext "undefined symbol: aclnnHyQkNormRope" when relu2 loads first).
    import ctypes

    ctypes.CDLL(lib + "/libcust_opapi.so", mode=ctypes.RTLD_GLOBAL)
    import relu2_ext

    class _Relu2Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return relu2_ext.relu2(
                x.contiguous(), torch.npu.current_stream().npu_stream
            )

        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.saved_tensors
            return relu2_ext.relu2_grad(
                x, g.contiguous(), torch.npu.current_stream().npu_stream
            )

    return _Relu2Fn


def enabled() -> bool:
    if os.environ.get("COSMOS_NPU_RELU2") != "1":
        return False
    if not _STATE["tried"]:
        _STATE["tried"] = True
        try:
            _STATE["fn"] = _load()
        except Exception as exc:  # noqa: BLE001 - gate must degrade, not crash
            sys.stderr.write(f"[relu2_npu] load failed, using eager fallback: {exc}\n")
            sys.stderr.flush()
    return _STATE["fn"] is not None


def relu2(x):
    fn = _STATE["fn"]
    if (
        fn is not None
        and getattr(x, "device", None) is not None
        and x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        gate_probe.hit("relu2")
        return fn.apply(x)
    return torch.nn.functional.relu(x).square()


class _Relu2Act(object):
    """ACT2FN entry; zero-arg call returns self (some configs do ACT2FN[k]())."""

    def __call__(self, *a):
        return self if not a else relu2(a[0])


def install() -> None:
    """Register the fused activation in ACT2FN when the gate is on."""
    if not enabled():
        return
    from transformers.activations import ACT2FN

    ACT2FN["relu2"] = _Relu2Act()
    sys.stderr.write("[relu2_npu] ACT2FN['relu2'] -> aclnnSquaredRelu\n")
    sys.stderr.flush()
