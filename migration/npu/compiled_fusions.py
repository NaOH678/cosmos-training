"""Expose the existing hand-written Triton fusions to Dynamo and AOTAutograd."""

import torch

from migration.npu.triton_ops import (
    _pack_scatter_backward,
    _pack_scatter_forward,
    _relu2_backward,
    _relu2_forward,
)


@torch.library.custom_op("cosmos_npu::relu2", mutates_args=())
def relu2(x: torch.Tensor) -> torch.Tensor:
    return _relu2_forward(x)


@relu2.register_fake
def _relu2_fake(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("cosmos_npu::relu2_backward", mutates_args=())
def relu2_backward(x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return _relu2_backward(x, grad)


relu2_backward.register_fake(lambda x, grad: _relu2_fake(x))


def _relu2_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _relu2_autograd(ctx, grad):
    (x,) = ctx.saved_tensors
    return relu2_backward(x, grad)


relu2.register_autograd(_relu2_autograd, setup_context=_relu2_setup)


class CompiledReLU2(torch.nn.Module):
    def forward(self, x):
        return relu2(x)


@torch.library.custom_op("cosmos_npu::pack_scatter", mutates_args=())
def pack_scatter(
    causal: torch.Tensor, full: torch.Tensor, causal_idx: torch.Tensor, full_idx: torch.Tensor,
) -> torch.Tensor:
    return _pack_scatter_forward(causal, full, causal_idx, full_idx)


@pack_scatter.register_fake
def _pack_scatter_fake(causal, full, causal_idx, full_idx):
    return causal.new_empty((causal_idx.numel() + full_idx.numel(), *causal.shape[1:]))


@torch.library.custom_op("cosmos_npu::pack_scatter_backward", mutates_args=())
def pack_scatter_backward(
    grad: torch.Tensor, causal_idx: torch.Tensor, full_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pack_scatter_backward(grad, causal_idx, full_idx)


@pack_scatter_backward.register_fake
def _pack_scatter_backward_fake(grad, causal_idx, full_idx):
    return (grad.new_empty((causal_idx.numel(), *grad.shape[1:])),
            grad.new_empty((full_idx.numel(), *grad.shape[1:])))


def _pack_scatter_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[2], inputs[3])


def _pack_scatter_autograd(ctx, grad):
    causal, full = pack_scatter_backward(grad, *ctx.saved_tensors)
    return causal, full, None, None


pack_scatter.register_autograd(_pack_scatter_autograd, setup_context=_pack_scatter_setup)
