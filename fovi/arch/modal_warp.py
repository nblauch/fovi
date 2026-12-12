"""Fused modal pooling on Torch's CUDA stream, without sorting or per-neighbor temporaries."""

from __future__ import annotations

from functools import cache

import torch
import warp as wp

from ._fused import capture_ready, check_image_size, inference_tensor, mark_loaded
from .grid_pool_warp import _stream

# Values are compared and copied as same-width signed integers, so every dtype votes bitwise.
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

MAX_NEIGHBORS = 16
"""Larger neighborhoods vote in Torch: the kernel compares every pair of neighbors, which outgrows sorting them."""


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
            # Indices outside [0, N_in) are excluded: N_in is the pad token, and nothing outside is read.
            if source >= 0 and source < num_inputs:
                if visible:
                    if visible[env, source]:
                        votes = 1
                else:
                    votes = 1
            # Count this value's voters from its first occurrence; a repeat was counted there.
            other_slot = int(0)  # noqa: UP018, RUF046 - Warp dynamic loop variable
            while votes > 0 and other_slot < neighbors.shape[0]:
                other = neighbors[other_slot, output]
                voter = other >= 0 and other < num_inputs and other_slot != slot
                if voter:
                    if visible:
                        voter = visible[env, other]
                if voter:
                    same = bool(True)  # noqa: UP018 - Warp dynamic loop variable
                    for channel in range(samples.shape[1]):
                        if samples[env, channel, source] != samples[env, channel, other]:
                            same = False
                            break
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


def kernel_key(values: torch.Tensor) -> tuple:
    """The fused kernel that votes over ``values``, on their device."""
    return ("modal", _BITS[values.element_size()], values.device)


def fusable(values: torch.Tensor, neighbors: torch.Tensor) -> bool:
    """Whether :func:`pool_forward` votes over these values: CUDA inference on 1-, 2-, 4- or 8-byte elements with at
    most :data:`MAX_NEIGHBORS` neighbors per output, outside a graph capture that would first load the kernel."""
    return (
        values.element_size() in _BITS
        and neighbors.shape[0] <= MAX_NEIGHBORS
        and inference_tensor(values)
        and capture_ready(kernel_key(values), "modal pooling")
    )


def pool_forward(values: torch.Tensor, neighbors: torch.Tensor, visible: torch.Tensor | None) -> torch.Tensor:
    """Modal-pool eligible ``(B, C, N_in)`` CUDA storage; :func:`~fovi.arch.modal.modal_pool` validates and dispatches."""
    check_image_size(values, "modal pooling")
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
    mark_loaded(kernel_key(values))
    return result if values.dtype == bits else result.view(values.dtype)
