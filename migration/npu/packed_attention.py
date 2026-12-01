"""Compile-safe training FlashAttention with tensor-valued packed offsets.

Only this opaque operator reads offset values. Dynamo/AOTAutograd see tensor
inputs, fixed output ranks, and a separately registered backward operator.
CPU offsets are prepared once per batch, avoiding per-layer device syncs.
"""

import torch
import torch_npu


def _ends(offsets, limit):
    if offsets.device.type != "cpu":
        raise ValueError("Packed attention requires CPU offset tensors")
    values = offsets.tolist()
    if len(values) < 2 or values[0] != 0:
        raise ValueError("Offsets must start at zero and contain a segment")
    if any(b <= a for a, b in zip(values, values[1:])) or values[-1] > limit:
        raise ValueError("Offsets must be increasing and fit the input")
    return values[1:]


def _inputs(q, k, v, qo, ko, causal, expand_kv):
    qe, ke = _ends(qo, q.shape[1]), _ends(ko, k.shape[1])
    if len(qe) != len(ke) or (causal and qe != ke):
        raise ValueError("Causal TND requires equal Q/K segment boundaries")
    q1, k1, v1 = q[0, :qe[-1]], k[0, :ke[-1]], v[0, :ke[-1]]
    if q.shape[0] != 1 or k.shape[0] != 1 or k.shape != v.shape:
        raise ValueError("Expected packed BSHD inputs with batch=1 and equal K/V shapes")
    if q.shape[2] % k.shape[2]:
        raise ValueError("Q heads must be divisible by KV heads")
    factor = q.shape[2] // k.shape[2] if expand_kv else 1
    if factor != 1:
        k1, v1 = k1.repeat_interleave(factor, 1), v1.repeat_interleave(factor, 1)
    return q1.contiguous(), k1.contiguous(), v1.contiguous(), qe, ke, factor


def _pad(x, length):
    if x.shape[0] == length:
        return x
    return torch.cat((x, x.new_zeros((length - x.shape[0], *x.shape[1:]))), 0)


@torch.library.custom_op("cosmos_npu::packed_attention", mutates_args=())
def packed_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    qo: torch.Tensor, ko: torch.Tensor, scale: float, causal: bool,
    expand_kv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q1, k1, v1, qe, ke, _ = _inputs(q, k, v, qo, ko, causal, expand_kv)
    out, sm_max, sm_sum, _, _, _, _ = torch_npu.npu_fusion_attention(
        q1, k1, v1, q.shape[2], "TND", scale=scale, keep_prob=1.,
        actual_seq_qlen=qe, actual_seq_kvlen=ke, sparse_mode=3 if causal else 0,
    )
    return _pad(out, q.shape[1]).unsqueeze(0), _pad(sm_max, q.shape[1]), _pad(sm_sum, q.shape[1])


@packed_attention.register_fake
def _fake(q, k, v, qo, ko, scale, causal, expand_kv):
    out = q.new_empty((1, q.shape[1], q.shape[2], v.shape[3]))
    aux = (q.shape[1], q.shape[2], 8)
    return out, q.new_empty(aux, dtype=torch.float32), q.new_empty(aux, dtype=torch.float32)


@torch.library.custom_op("cosmos_npu::packed_attention_backward", mutates_args=())
def packed_attention_backward(
    dy: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    qo: torch.Tensor, ko: torch.Tensor, out: torch.Tensor,
    sm_max: torch.Tensor, sm_sum: torch.Tensor, scale: float,
    causal: bool, expand_kv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q1, k1, v1, qe, ke, factor = _inputs(q, k, v, qo, ko, causal, expand_kv)
    dq, dk, dv, _, _ = torch_npu.npu_fusion_attention_grad(
        q1, k1, v1, dy[0, :qe[-1]].contiguous(), q.shape[2], "TND",
        softmax_max=sm_max[:qe[-1]].contiguous(),
        softmax_sum=sm_sum[:qe[-1]].contiguous(),
        attention_in=out[0, :qe[-1]].contiguous(), scale_value=scale,
        keep_prob=1., actual_seq_qlen=qe, actual_seq_kvlen=ke,
        sparse_mode=3 if causal else 0,
    )
    if factor != 1:
        dk = dk.reshape(dk.shape[0], k.shape[2], factor, k.shape[3]).sum(2)
        dv = dv.reshape(dv.shape[0], v.shape[2], factor, v.shape[3]).sum(2)
    return (_pad(dq, q.shape[1]).unsqueeze(0),
            _pad(dk, k.shape[1]).unsqueeze(0),
            _pad(dv, v.shape[1]).unsqueeze(0))


@packed_attention_backward.register_fake
def _fake_backward(dy, q, k, v, qo, ko, out, sm_max, sm_sum, scale, causal, expand_kv):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup(ctx, inputs, output):
    q, k, v, qo, ko, ctx.scale, ctx.causal, ctx.expand_kv = inputs
    out, sm_max, sm_sum = output
    ctx.save_for_backward(q, k, v, qo, ko, out, sm_max, sm_sum)
    ctx.mark_non_differentiable(sm_max, sm_sum)


def _backward(ctx, dy, _dmax, _dsum):
    q, k, v, qo, ko, out, sm_max, sm_sum = ctx.saved_tensors
    dq, dk, dv = packed_attention_backward(
        dy, q, k, v, qo, ko, out, sm_max, sm_sum,
        ctx.scale, ctx.causal, ctx.expand_kv,
    )
    return dq, dk, dv, None, None, None, None, None


packed_attention.register_autograd(_backward, setup_context=_setup)
