"""Ascend attention with explicit packed-sequence and causal-mask semantics.

The BF16/FP16 forward/backward path uses TorchNPU's fusion operator. FP32,
empty segments and differentiable LSE use a chunked PyTorch reference path.
CUDA attention selection and kernels are unaffected.
"""

from __future__ import annotations

import os

import torch
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.attention.masks import CausalType


def _host_ints(t):
    """``tolist()`` with a per-object memo.

    Packed-sequence offsets are step-constant metadata: the same tensors are
    passed to every layer's attention in forward and again in SAC backward
    recompute, so without the memo each of those ~58 calls pays a D2H copy
    plus a full stream synchronize (~1400 forced syncs per training step).
    Only the first access per tensor object syncs; later ones read the cached
    host list.  Batch boundaries get fresh tensors, so staleness is impossible
    unless someone mutates offsets in place, which nothing does.  Gated by
    COSMOS_NPU_SYNC_CACHE=1 (probe switch for A/B attribution).
    """
    if os.environ.get("COSMOS_NPU_SYNC_CACHE") != "1":
        return t.tolist()
    cached = getattr(t, "_host_list_cache", None)
    if cached is None:
        cached = t.tolist()
        try:
            t._host_list_cache = cached
        except (AttributeError, TypeError):
            pass
    return cached


def _segments(query, key, value, cumulative_seqlen_Q=None, cumulative_seqlen_KV=None, seqlens_Q=None, seqlens_KV=None, build_views=True):
    if (
        query.device != key.device
        or query.device != value.device
        or query.dtype != key.dtype
        or query.dtype != value.dtype
    ):
        raise ValueError("Q/K/V must share their device and dtype")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("attention expects BSHD tensors")
    if query.shape[0] != key.shape[0] or key.shape[:3] != value.shape[:3]:
        raise ValueError("incompatible Q/K/V batch or sequence shapes")
    if key.shape[-2] < 1 or query.shape[-2] < 1 or query.shape[-1] != key.shape[-1] or query.shape[-2] % key.shape[-2]:
        raise ValueError("incompatible attention head dimensions")
    if (cumulative_seqlen_Q is None) != (cumulative_seqlen_KV is None):
        raise ValueError("both cumulative offsets must be provided")
    if (seqlens_Q is None) != (seqlens_KV is None):
        raise ValueError("both sequence lengths must be provided")
    for offsets in (cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV):
        if offsets is not None and (offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64)):
            raise ValueError("sequence lengths and offsets must be 1-D integer tensors")
    if cumulative_seqlen_Q is not None and seqlens_Q is not None:
        raise ValueError("provide cumulative offsets or sequence lengths, not both")
    if cumulative_seqlen_Q is None and seqlens_Q is not None:
        cumulative_seqlen_Q = torch.nn.functional.pad(seqlens_Q.cumsum(0), (1, 0))
        cumulative_seqlen_KV = torch.nn.functional.pad(seqlens_KV.cumsum(0), (1, 0))
    if cumulative_seqlen_Q is None:
        return [(query[b], key[b], value[b]) for b in range(query.shape[0])], False
    if query.shape[0] != 1:
        raise ValueError("packed attention requires batch dimension 1")
    qoff, koff = _host_ints(cumulative_seqlen_Q), _host_ints(cumulative_seqlen_KV)
    if len(qoff) != len(koff) or len(qoff) < 2 or qoff[0] != 0 or koff[0] != 0:
        raise ValueError("invalid packed offsets")
    if qoff[-1] > query.shape[1] or koff[-1] > key.shape[1]:
        raise ValueError("packed offsets exceed the tensor length")
    if any(b < a for a, b in zip(qoff, qoff[1:])) or any(b < a for a, b in zip(koff, koff[1:])):
        raise ValueError("packed offsets must be nondecreasing")
    if not build_views:
        # Validations done; skip the per-segment view constructions (the
        # TND fast paths never read them).
        return None, True
    return [
        (query[0, qa:qb], key[0, ka:kb], value[0, ka:kb]) for qa, qb, ka, kb in zip(qoff, qoff[1:], koff, koff[1:])
    ], True



_CAUSAL_TND_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def _causal_tnd_mask(device: torch.device) -> torch.Tensor:
    mask = _CAUSAL_TND_MASK_CACHE.get(device)
    if mask is None:
        mask = torch.triu(torch.ones((2048, 2048), device=device, dtype=torch.bool), diagonal=1)
        _CAUSAL_TND_MASK_CACHE[device] = mask
    return mask


def _expand_kv(query, key, value):
    factor = query.shape[-2] // key.shape[-2]
    if factor > 1:
        key = key.repeat_interleave(factor, dim=-2)
        value = value.repeat_interleave(factor, dim=-2)
    return key, value


def _assemble(values, query, packed, *, fill=0):
    if not packed:
        return torch.stack(values)
    output = values[0] if len(values) == 1 else torch.cat(values)
    # Cosmos may append padding after all real packed tokens. Padding is not
    # an extra sample and must never become a key for a real query.
    missing = query.shape[1] - output.shape[0]
    if missing:
        output = torch.cat([output, output.new_full((missing, *output.shape[1:]), fill)])
    return output.unsqueeze(0)


def _check_causal(segments, is_causal, causal_type):
    if segments is None:
        # Lazy-segments mode: DontCare's equal-length check runs on the
        # packed endpoints in npu_attention before this point.
        return
    if is_causal and not isinstance(causal_type, CausalType):
        raise ValueError("causal_type must be a CausalType for causal attention")
    if is_causal and causal_type == CausalType.DontCare and any(q.shape[0] != k.shape[0] for q, k, _ in segments):
        raise ValueError("DontCare causal masking requires equal Q/K lengths in every segment")


def _reference_segment(q, k, v, scale, is_causal, causal_type, chunk_size):
    k, v = _expand_kv(q, k, v)
    if q.shape[0] == 0 or k.shape[0] == 0:
        anchor = (q.sum() + k.sum() + v.sum()) * 0
        output = q.new_zeros((q.shape[0], q.shape[1], v.shape[-1])) + anchor
        return output, q.new_full(q.shape[:2], float("-inf"), dtype=torch.float32)
    outputs, lses = [], []
    for start in range(0, q.shape[0], chunk_size):
        stop = min(start + chunk_size, q.shape[0])
        positions = torch.arange(start, stop, device=q.device)
        shift = k.shape[0] - q.shape[0] if causal_type == CausalType.BottomRight else 0
        allowed = positions[:, None] + shift >= torch.arange(k.shape[0], device=q.device)[None, :]
        if not is_causal:
            allowed = torch.ones_like(allowed)

        def compute(qc, key, val, mask):
            scores = torch.einsum("qhd,khd->hqk", qc.float(), key.float()) * scale
            scores = scores.masked_fill(~mask[None], float("-inf"))
            valid = mask.any(-1)[None, :, None]
            safe = torch.where(valid, scores, torch.zeros_like(scores))
            weights = safe.softmax(-1) * valid
            out = torch.einsum("hqk,khd->qhd", weights, val.float()).to(qc.dtype)
            lse = torch.where(valid.squeeze(-1), safe.logsumexp(-1), float("-inf")).transpose(0, 1)
            return out, lse

        # Checkpoint chunks so the reference LSE path does not retain every
        # full attention matrix until backward.
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            out, lse = checkpoint(compute, q[start:stop], k, v, allowed, use_reentrant=False)
        else:
            out, lse = compute(q[start:stop], k, v, allowed)
        outputs.append(out)
        lses.append(lse)
    return torch.cat(outputs), torch.cat(lses)


def reference_attention(
    query,
    key,
    value,
    *,
    scale=None,
    is_causal=False,
    causal_type=None,
    return_lse=False,
    cumulative_seqlen_Q=None,
    cumulative_seqlen_KV=None,
    seqlens_Q=None,
    seqlens_KV=None,
    chunk_size=128,
    **kwargs,
):
    if is_causal and causal_type is None:
        raise ValueError("causal_type is required for causal attention")
    segments, packed = _segments(query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV)
    _check_causal(segments, is_causal, causal_type)
    results = [
        _reference_segment(
            q, k, v, scale if scale is not None else query.shape[-1] ** -0.5, is_causal, causal_type, chunk_size
        )
        for q, k, v in segments
    ]
    if not results:
        raise ValueError("attention requires at least one segment")
    out = _assemble([r[0] for r in results], query, packed)
    lse = _assemble([r[1] for r in results], query, packed, fill=float("-inf"))
    return (out, lse) if return_lse else out


def _maybe_disable_dynamo(fn):
    if os.environ.get("COSMOS_NPU_DISABLE_ATTN_DYNAMO") == "1":
        return torch._dynamo.disable(fn)
    return fn


@_maybe_disable_dynamo
def npu_attention(
    query,
    key,
    value,
    *,
    scale=None,
    is_causal=False,
    causal_type=None,
    return_lse=False,
    cumulative_seqlen_Q=None,
    cumulative_seqlen_KV=None,
    seqlens_Q=None,
    seqlens_KV=None,
    deterministic=False,
    backend_kwargs=None,
    **kwargs,
):
    if backend_kwargs:
        raise ValueError("NPU attention has no backend_kwargs overrides")
    if (
        os.environ.get("COSMOS_NPU_PACKED_CUSTOM_OP") == "1"
        and cumulative_seqlen_Q is not None
        and cumulative_seqlen_KV is not None
        and not return_lse
        and not deterministic
        and query.dtype in (torch.bfloat16, torch.float16)
        and (not is_causal or causal_type in (CausalType.TopLeft, CausalType.DontCare))
    ):
        from migration.npu.packed_attention import packed_attention
        _scale = float(scale if scale is not None else query.shape[-1] ** -0.5)
        _qo = getattr(cumulative_seqlen_Q, "_host_tensor_cache", cumulative_seqlen_Q)
        _ko = getattr(cumulative_seqlen_KV, "_host_tensor_cache", cumulative_seqlen_KV)
        return packed_attention(query, key, value, _qo, _ko, _scale, bool(is_causal), False)[0]
    if is_causal and causal_type is None:
        raise ValueError("causal_type is required for causal attention")
    if deterministic:
        # Do not claim a fused kernel's deterministic backward without a
        # backend guarantee; the mathematical reference remains available.
        return reference_attention(
            query,
            key,
            value,
            scale=scale,
            is_causal=is_causal,
            causal_type=causal_type,
            return_lse=return_lse,
            cumulative_seqlen_Q=cumulative_seqlen_Q,
            cumulative_seqlen_KV=cumulative_seqlen_KV,
            seqlens_Q=seqlens_Q,
            seqlens_KV=seqlens_KV,
        )
    if return_lse or query.dtype not in {torch.bfloat16, torch.float16}:
        segments, packed = _segments(query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV)
        _check_causal(segments, is_causal, causal_type)
        return reference_attention(
            query,
            key,
            value,
            scale=scale,
            is_causal=is_causal,
            causal_type=causal_type,
            return_lse=return_lse,
            cumulative_seqlen_Q=cumulative_seqlen_Q,
            cumulative_seqlen_KV=cumulative_seqlen_KV,
            seqlens_Q=seqlens_Q,
            seqlens_KV=seqlens_KV,
        )
    # Env-gated lazy segments (COSMOS_NPU_SEGMENTS_LAZY=1): the TND fast
    # paths below read only the packed endpoints, never the per-segment
    # view list, but stock flow builds ~21k as_strided views per 2 steps
    # (profiled host gap: the device idles while slices are constructed).
    # With the gate on, run the offset validations without building views
    # and materialize segments only if a fallback path is actually taken.
    lazy_segments = os.environ.get("COSMOS_NPU_SEGMENTS_LAZY") == "1" and cumulative_seqlen_Q is not None
    if lazy_segments:
        segments, packed = _segments(query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV, build_views=False)
        _check_causal(None, is_causal, causal_type)
        if causal_type is CausalType.DontCare:
            qoff, koff = _host_ints(cumulative_seqlen_Q), _host_ints(cumulative_seqlen_KV)
            if qoff[1:] != koff[1:]:
                raise ValueError("DontCare causal masking requires equal Q/K lengths in every segment")
        qoff, koff = _host_ints(cumulative_seqlen_Q), _host_ints(cumulative_seqlen_KV)
        if any(b == a for a, b in zip(qoff, qoff[1:])) or any(b == a for a, b in zip(koff, koff[1:])):
            # Zero-length segment: the fused path rejects it; route through
            # the chunked reference like the stock empty-segment check.
            segments, packed = _segments(query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV)
            return reference_attention(
                query,
                key,
                value,
                scale=scale,
                is_causal=is_causal,
                causal_type=causal_type,
                return_lse=return_lse,
                cumulative_seqlen_Q=cumulative_seqlen_Q,
                cumulative_seqlen_KV=cumulative_seqlen_KV,
                seqlens_Q=seqlens_Q,
                seqlens_KV=seqlens_KV,
            )
    else:
        segments, packed = _segments(query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV)
        _check_causal(segments, is_causal, causal_type)
        if any(q.shape[0] == 0 or k.shape[0] == 0 for q, k, v in segments):
            return reference_attention(
                query,
                key,
                value,
                scale=scale,
                is_causal=is_causal,
                causal_type=causal_type,
                return_lse=return_lse,
                cumulative_seqlen_Q=cumulative_seqlen_Q,
                cumulative_seqlen_KV=cumulative_seqlen_KV,
                seqlens_Q=seqlens_Q,
                seqlens_KV=seqlens_KV,
            )
    import torch_npu

    scale = scale if scale is not None else query.shape[-1] ** -0.5
    # Full noncausal attention over packed segments is a single TND call.
    if packed and not is_causal:
        qends = _host_ints(cumulative_seqlen_Q)[1:] if cumulative_seqlen_Q is not None else _host_ints(seqlens_Q.cumsum(0))
        kends = _host_ints(cumulative_seqlen_KV)[1:] if cumulative_seqlen_KV is not None else _host_ints(seqlens_KV.cumsum(0))
        q = query.squeeze(0) if qends[-1] == query.shape[1] else query[0, : qends[-1]]
        k_s = key.squeeze(0) if kends[-1] == key.shape[1] else key[0, : kends[-1]]
        v_s = value.squeeze(0) if kends[-1] == value.shape[1] else value[0, : kends[-1]]
        if os.environ.get('COSMOS_NPU_NATIVE_GQA') == '1' and query.dtype in (torch.bfloat16, torch.float16):
            k, v = k_s, v_s  # FA handles GQA natively
        else:
            k, v = _expand_kv(q, k_s, v_s)
        out = torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            head_num=query.shape[-2],
            input_layout="TND",
            scale=scale,
            keep_prob=1.0,
            actual_seq_qlen=qends,
            actual_seq_kvlen=kends,
            sparse_mode=0,
        )[0]
        return _assemble([out], query, packed)
    # Env-gated fast path: packed CAUSAL attention as a single TND call with
    # sparse_mode=3 (bottom-right-aligned causal, i.e. plain causal for the
    # equal-Q/K segments produced by sequence packing).  Replaces the default
    # per-segment loop whose per-call arange/Greater dense mask, GQA
    # repeat_interleave and Q/K/V transposes are the dominant elementwise
    # chain around each FlashAttentionScore in eager profiles.  Falls back to
    # the generic path whenever a segment shape/semantics does not map 1:1.
    if (
        packed
        and is_causal
        and causal_type in (CausalType.TopLeft, CausalType.DontCare)
        and os.environ.get("COSMOS_NPU_FA_TND") == "1"
        and query.dtype in (torch.bfloat16, torch.float16)
    ):
        qends = _host_ints(cumulative_seqlen_Q)[1:]
        kends = _host_ints(cumulative_seqlen_KV)[1:]
        # TopLeft with equal Q/K lengths == sparse_mode 3; bail out otherwise.
        if all(a == b for a, b in zip(qends, kends)):
            q = query.squeeze(0) if qends[-1] == query.shape[1] else query[0, : qends[-1]]
            k = key.squeeze(0) if kends[-1] == key.shape[1] else key[0, : kends[-1]]
            v = value.squeeze(0) if kends[-1] == value.shape[1] else value[0, : kends[-1]]  # FA handles GQA natively
            out = torch_npu.npu_fusion_attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                head_num=query.shape[-2],
                input_layout="TND",
                scale=scale,
                keep_prob=1.0,
                atten_mask=_causal_tnd_mask(q.device),
                actual_seq_qlen=qends,
                actual_seq_kvlen=kends,
                sparse_mode=3,
            )[0]
            return _assemble([out], query, packed)
    outputs = []
    if segments is None:
        segments, packed = _segments(query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, seqlens_Q, seqlens_KV)
    for q, k, v in segments:
        k, v = _expand_kv(q, k, v)
        mask = None
        if is_causal:
            shift = k.shape[0] - q.shape[0] if causal_type == CausalType.BottomRight else 0
            mask = (
                torch.arange(k.shape[0], device=q.device)[None, :]
                > torch.arange(q.shape[0], device=q.device)[:, None] + shift
            )
            if mask.all(-1).any():
                outputs.append(_reference_segment(q, k, v, scale, is_causal, causal_type, 128)[0])
                continue
        output = torch_npu.npu_fusion_attention(
            q.transpose(0, 1).unsqueeze(0).contiguous(),
            k.transpose(0, 1).unsqueeze(0).contiguous(),
            v.transpose(0, 1).unsqueeze(0).contiguous(),
            head_num=q.shape[-2],
            input_layout="BNSD",
            atten_mask=mask,
            scale=scale,
            keep_prob=1.0,
            sparse_mode=0,
        )[0]
        outputs.append(output[0].transpose(0, 1))
    return _assemble(outputs, query, packed)


def merge_reference(outputs, lse_tensors):
    if len(outputs) != len(lse_tensors) or len(outputs) < 2:
        raise ValueError("merge requires matching output/LSE lists with at least two entries")
    stacked = torch.stack([x.float() for x in lse_tensors])
    valid = torch.isfinite(stacked).any(0)
    # logsumexp(-inf, -inf) has an undefined backward, even when a later
    # where masks its result. Keep that operation finite for empty rows.
    safe_total = torch.where(valid.unsqueeze(0), stacked, torch.zeros_like(stacked)).logsumexp(0)
    total = torch.where(valid, safe_total, float("-inf"))
    safe_total = torch.where(valid, safe_total, torch.zeros_like(safe_total))
    weights = (stacked - safe_total).exp()
    out = sum(x.float() * w.unsqueeze(-1) for x, w in zip(outputs, weights))
    return out.to(outputs[0].dtype), total
