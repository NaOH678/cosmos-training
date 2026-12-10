# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Firing counters for env-gated optimizations.

Why this exists
---------------
An env-gated fast path that is unreachable (the gate condition never becomes
true, or the read site is passed a copied dict/list that lost the key) is
indistinguishable from "the optimization has no benefit" in an A/B: both arms
run the same code and measure the same time.  We hit exactly that with
``COSMOS_NPU_PACK_FN``/``HYOPS_PACK``/``TRITON_SCATTER``: the packed dict had
``attn_modes`` popped, so the fast path was never entered and the arms were
no-ops.

Every lever arm must therefore come with *firing evidence*: proof that the
gated branch executed.  Wrap the branch in ``hit("<name>")`` and run the arm
with ``COSMOS_NPU_GATE_DBG=1``; the counts are dumped once at interpreter exit
(rank 0).  A lever arm whose counter is 0 is a broken gate, not a null result.

Cost when disabled: one ``os.environ.get`` at import time and one boolean
check per call site.
"""

import atexit
import os
from collections import Counter

_ENABLED = os.environ.get("COSMOS_NPU_GATE_DBG") == "1"
_COUNTS: Counter = Counter()
_INSTALLED = False


def hit(name: str, n: int = 1) -> None:
    """Record that the named gated branch executed."""
    if _ENABLED:
        install()
        _COUNTS[name] += n


def _dump() -> None:
    if not (_ENABLED and _COUNTS):
        return
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
    except Exception:  # pragma: no cover - best effort
        pass
    try:
        from cosmos_framework.utils import log

        log.info(
            "[gate] " + " ".join(f"{k}={v}" for k, v in sorted(_COUNTS.items())),
            rank0_only=False,
        )
    except Exception:  # pragma: no cover - best effort
        print("[gate] " + " ".join(f"{k}={v}" for k, v in sorted(_COUNTS.items())))


def install() -> None:
    global _INSTALLED
    if _ENABLED and not _INSTALLED:
        atexit.register(_dump)
        _INSTALLED = True
