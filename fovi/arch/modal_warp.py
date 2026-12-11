"""Fused modal pooling on Torch's CUDA stream, without sorting or per-neighbor temporaries."""

from __future__ import annotations

from functools import cache

import torch
import warp as wp

from .grid_pool_warp import _stream

# Values are compared and copied as same-width signed integers, so every dtype votes bitwise.
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@cache
def _kernel(dtype: torch.dtype):
    scalar = wp.dtype_from_torch(dtype)

    @wp.kernel(module="unique")
    def pool(
        samples: wp.array3d(dtype=scalar),
        neighbors: wp.array2d(dtype=wp.int64),
        visible: wp.array2d(dtype=wp.bool),
        result: wp.array3d(dtype=scalar),
    ):
        env, output = wp.tid()
        num_inputs = samples.shape[2]
        best = wp.int64(-1)
        best_votes = int(0)  # noqa: UP018, RUF046 - Warp dynamic loop variable
        for slot in range(neighbors.shape[0]):
            source = neighbors[slot, output]
            votes = int(0)  # noqa: UP018, RUF046 - Warp dynamic loop variable
            if source < num_inputs:
                if visible:
                    if visible[env, source]:
                        votes = 1
                else:
                    votes = 1
            # Count this value's voters from its first occurrence; a repeat was counted there.
            other_slot = int(0)  # noqa: UP018, RUF046 - Warp dynamic loop variable
            while votes > 0 and other_slot < neighbors.shape[0]:
                other = neighbors[other_slot, output]
                voter = other < num_inputs and other_slot != slot
                if voter:
                    if visible:
                        voter = visible[env, other]
                if voter:
                    same = bool(True)  # noqa: UP018 - Warp dynamic loop variable
                    for channel in range(samples.shape[1]):
                        if samples[env, channel, source] != samples[env, channel, other]:
                            same = False
                    if same:
                        if other_slot < slot:
                            votes = 0
                        else:
                            votes += 1
                other_slot += 1
            # Strictly more votes: equally common values keep the earliest first occurrence.
            if votes > best_votes:
                best_votes = votes
                best = source
        for channel in range(samples.shape[1]):
            if best >= wp.int64(0):
                result[env, channel, output] = samples[env, channel, best]
            else:
                result[env, channel, output] = scalar(0)

    return pool


def fusable(values: torch.Tensor) -> bool:
    """Whether :func:`pool_forward` can pool these values: CUDA inference on 1-, 2-, 4- or 8-byte elements."""
    return (
        values.is_cuda
        and values.element_size() in _BITS
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and values.requires_grad)
        # Warp has no Torch transform rules and cannot unwrap BatchedTensors.
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad.unpack_dual(values).tangent is None
    )


def pool_forward(values: torch.Tensor, neighbors: torch.Tensor, visible: torch.Tensor | None) -> torch.Tensor:
    """Modal-pool eligible ``(B, C, N_in)`` CUDA storage; :func:`~fovi.arch.modal.modal_pool` validates and dispatches."""
    bits = _BITS[values.element_size()]
    # A same-width view keeps the strides, so strided views of HWC storage are read in place.
    samples = values if values.dtype == bits else values.view(bits)
    result = torch.empty((*values.shape[:2], neighbors.shape[1]), dtype=bits, device=values.device)
    stream = _stream(values.device, torch.cuda.current_stream(values.device).cuda_stream)
    wp.launch(
        _kernel(bits),
        dim=(values.shape[0], neighbors.shape[1]),
        inputs=[
            # Inference may receive requires_grad tensors under no_grad/inference_mode.
            wp.from_torch(samples, requires_grad=False),
            wp.from_torch(neighbors.to(device=values.device, dtype=torch.int64)),
            None if visible is None else wp.from_torch(visible.to(device=values.device, dtype=torch.bool)),
        ],
        outputs=[wp.from_torch(result)],
        device=str(values.device),
        stream=stream,
    )
    return result if values.dtype == bits else result.view(values.dtype)
