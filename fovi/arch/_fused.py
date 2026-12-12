"""Eligibility shared by fovi's fused Warp inference kernels (grid pooling and the modal vote)."""

from __future__ import annotations

import warnings

import torch

# Warp array strides are 32-bit byte counts.
_MAX_STRIDE_BYTES = 2**31

# Kernels an uncaptured call has loaded, keyed by kernel and device; CUDA graph capture can record only these.
_LOADED: set = set()
_WARNED: set = set()


def inference_tensor(values: torch.Tensor) -> bool:
    """Whether Warp can read ``values`` in place at inference.

    That needs a plain CUDA tensor with materialized bits, outside autograd, ``torch.func``
    transforms, tracing and compilation, which Warp launches would bypass.
    """
    return (
        # First: Dynamo cannot trace the tensor queries below.
        not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and values.is_cuda
        # Fake and other subclass tensors have no storage Warp can read.
        and type(values) is torch.Tensor
        and not values.is_conj()
        and not values.is_neg()
        and not (torch.is_grad_enabled() and values.requires_grad)
        # Warp has no Torch transform rules and cannot unwrap BatchedTensors.
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad.unpack_dual(values).tangent is None
    )


def capture_ready(key: tuple, name: str) -> bool:
    """Whether the fused kernel ``key`` can launch now.

    Loading a Warp module inside CUDA graph capture fails, so a capture can record only kernels
    that an earlier, uncaptured call loaded on that device. Otherwise the caller takes its Torch
    path, which captures, and this warns once that a warm-up call would record the fused kernel.
    """
    if key in _LOADED or not torch.cuda.is_current_stream_capturing():
        return True
    warn_cold_capture(key, name)
    return False


def warn_cold_capture(key: tuple, name: str) -> None:
    """Warn once per kernel that a CUDA graph capture records the Torch path instead of a fused kernel it would load."""
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(
            f"fovi's fused {name} first ran inside CUDA graph capture, so the graph records the Torch path; "
            "call it once with the same shapes before capturing to record the fused kernel.",
            stacklevel=3,
        )


def mark_loaded(key: tuple) -> None:
    """Record that an uncaptured launch loaded the fused kernel ``key``."""
    if not torch.cuda.is_current_stream_capturing():
        _LOADED.add(key)


def check_image_size(values: torch.Tensor, name: str) -> None:
    """Reject inputs a fused kernel cannot address: Warp's byte strides limit one image to 2 GiB."""
    if any(size > 1 and stride * values.element_size() >= _MAX_STRIDE_BYTES
           for size, stride in zip(values.shape, values.stride())):
        raise ValueError(
            f"fovi's fused {name} reads one image of at most 2 GiB; got {tuple(values.shape)} {values.dtype} "
            f"with strides {values.stride()}"
        )
