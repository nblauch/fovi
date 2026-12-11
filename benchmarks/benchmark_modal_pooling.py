"""Compare fused and Torch modal pooling of label maps in separate, reproducible processes.

Run each backend separately for isolated allocator peaks, for example:
    python benchmarks/benchmark_modal_pooling.py --backend warp --output /tmp/modal-warp.json
    python benchmarks/benchmark_modal_pooling.py --backend torch --output /tmp/modal-torch.json

The inputs are strided ``(B, C, N)`` views of HWC label storage with a visibility mask, as a
segmentation camera publishes them: colorized uint8 RGBA (``--labels color``) or int32 IDs
(``--labels ids``). Timings include synchronized pooling and exclude setup. Memory is PyTorch's
peak allocated bytes during measurement, not total device memory.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from fovi.arch import modal
from fovi.arch.pooling import GridPoolingLayer
from fovi.sensing.coords import SamplingCoords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("warp", "torch"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--res-mult", type=int, default=2)
    parser.add_argument("--labels", choices=("color", "ids"), default="color")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch, args.resolution, args.res_mult, args.repeats) < 1 or args.seconds <= 0:
        parser.error("batch, resolution, res-mult, seconds and repeats must be positive")
    torch.cuda.set_device(0)
    low = SamplingCoords(
        90, 0.591, args.resolution, style="warped_cartesian_as_grid", field_geometry="spherical", device="cuda"
    )
    high = low.clone(resolution=args.res_mult * args.resolution)
    pool = GridPoolingLayer(None, high, low, mode="modal")
    generator = torch.Generator(device="cuda").manual_seed(42)
    # Blocky label maps: a few objects per window, so votes have repeats and ties.
    blocks = torch.randint(0, 12, (args.batch, len(high) // 8 + 1), device="cuda", generator=generator)
    ids = blocks.repeat_interleave(8, dim=1)[:, : len(high)]
    if args.labels == "color":
        palette = torch.randint(0, 256, (12, 4), dtype=torch.uint8, device="cuda", generator=generator)
        storage = palette[ids]  # (B, N, 4)
    else:
        storage = (ids.to(torch.int32) + 1)[..., None]  # (B, N, 1)
    values = storage.transpose(1, 2)
    visible = torch.rand((args.batch, len(high)), device="cuda", generator=generator) > 0.1

    def torch_vote() -> torch.Tensor:
        fusable, modal.modal_fusable = modal.modal_fusable, lambda _: False
        try:
            return pool(values, visible)
        finally:
            modal.modal_fusable = fusable

    expected = torch_vote()
    actual = pool(values, visible)
    assert pool.last_backend == "warp_modal"
    assert torch.equal(actual, expected)
    del expected, actual
    operation = torch_vote if args.backend == "torch" else lambda: pool(values, visible)
    for _ in range(20):
        operation()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    windows = []
    for _ in range(args.repeats):
        seconds, calls = 0.0, 0
        while seconds < args.seconds:
            torch.cuda.synchronize()
            start = time.perf_counter()
            operation()
            torch.cuda.synchronize()
            seconds += time.perf_counter() - start
            calls += 1
        windows.append({"updates": calls, "seconds": seconds, "mean_ms": seconds * 1000 / calls})
    summary = {
        "gpu": torch.cuda.get_device_name(),
        "backend": args.backend,
        "batch": args.batch,
        "labels": args.labels,
        "input_shape": list(values.shape),
        "input_stride": list(values.stride()),
        "output_samples": len(low),
        "neighbors": pool.neighbor_table.shape[0],
        "warmup_updates": 20,
        "windows": windows,
        "median_ms": statistics.median(w["mean_ms"] for w in windows),
        "torch_baseline_allocated_mib": baseline / 2**20,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
