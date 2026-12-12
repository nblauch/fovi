"""The fused CUDA modal vote agrees bitwise with the Torch vote it replaces at inference."""

import pytest
import torch

from fovi.arch.knn import KNNPoolingLayer
from fovi.arch.pooling import GridPoolingLayer
from fovi.sensing.coords import SamplingCoords

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# One dtype of every element width, signed and unsigned, integer, float and bool.
DTYPES = [
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.uint16, torch.float16,
    torch.int32, torch.uint32, torch.float32, torch.int64, torch.uint64, torch.float64,
]


def _labels(shape, dtype, generator):
    """Few distinct labels, so neighborhoods hold repeats and ties; the extremes keep every bit in play."""
    pick = torch.randint(0, 4, shape, generator=generator)
    if dtype == torch.bool:
        return pick % 2 == 1
    if dtype.is_floating_point:
        palette = torch.tensor([0.0, -0.0, 1.5, float("nan")], dtype=dtype)
    else:
        info = torch.iinfo(dtype)
        palette = torch.tensor([info.min, info.max, 1, info.max - 1], dtype=dtype)
    return palette[pick]


def _cpu_vote(values, table, visible):
    from fovi.arch.modal import modal_pool

    return modal_pool(values.cpu(), table.cpu(), None if visible is None else visible.cpu())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("channels", [1, 4])
@pytest.mark.parametrize("masked", [False, True])
def test_fused_vote_matches_torch_bitwise_on_strided_views(dtype, channels, masked) -> None:
    from fovi.arch.modal import modal_vote

    generator = torch.Generator().manual_seed(channels + 10 * DTYPES.index(dtype))
    batch, num_inputs, num_outputs, k = 3, 50, 40, 9
    # Pad tokens (num_inputs) are excluded slots; a repeated index votes once per slot it fills.
    table = torch.randint(0, num_inputs + 1, (k, num_outputs), generator=generator)
    table[:, -1] = num_inputs
    hwc = _labels((batch, num_inputs, channels), dtype, generator).cuda()
    values = hwc.transpose(1, 2)  # (B, C, N_in) strided view of HWC storage
    visible = (torch.rand(batch, num_inputs, generator=generator) > 0.3).cuda() if masked else None
    actual, backend = modal_vote(values, table.cuda(), visible)
    assert backend == "warp_modal"
    expected = _cpu_vote(values, table, visible)
    assert actual.dtype == dtype and actual.shape == (batch, channels, num_outputs)
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[dtype.itemsize]
    view = (lambda t: t.to(torch.int8)) if dtype == torch.bool else (lambda t: t.view(bits))
    assert torch.equal(view(actual.cpu()), view(expected))


def test_ties_go_to_the_earliest_first_occurrence() -> None:
    from fovi.arch.modal import modal_pool

    # Output 0: labels 7, 9, 9, 7 -> both twice, 7 first. Output 1: 9, 7, 9, 7 -> 9 first.
    # Output 2: hidden 5 at slot 0, then 9, 7, 7 -> 7. Output 3: every voter hidden -> zero.
    labels = torch.tensor([[[7, 9, 9, 7, 5]]], dtype=torch.int32).cuda()
    table = torch.tensor([[0, 1, 4, 4], [1, 0, 1, 4], [2, 2, 0, 5], [3, 3, 3, 5]]).cuda()
    visible = torch.tensor([[True, True, True, True, False]]).cuda()
    pooled = modal_pool(labels, table, visible)
    assert pooled.cpu().tolist() == [[[7, 9, 7, 0]]]
    assert torch.equal(pooled.cpu(), _cpu_vote(labels, table, visible))


def test_poolers_report_the_fused_backend_and_fall_back_for_autograd() -> None:
    low = SamplingCoords(fov=90.0, cmf_a=9.0, res=6, style="warped_cartesian_as_grid", field_geometry="spherical")
    high = low.clone(resolution=12)
    grid = GridPoolingLayer(4, high, low, mode="modal").cuda()
    labels = torch.randint(0, 3, (2, 1, len(high)), dtype=torch.int32, device="cuda")
    grid(labels)
    assert grid.last_backend == "warp_modal"
    scores = torch.rand(2, 1, len(high), device="cuda", requires_grad=True)
    grid(scores).sum().backward()
    assert grid.last_backend == "modal" and scores.grad is not None
    with torch.no_grad():
        grid(scores)
    assert grid.last_backend == "warp_modal"
    iso_low = SamplingCoords(fov=90.0, cmf_a=9.0, res=6, style="isotropic", field_geometry="spherical")
    knn = KNNPoolingLayer(4, iso_low.clone(resolution=12), iso_low, mode="modal", device="cuda")
    knn(torch.randint(0, 3, (2, 1, len(iso_low.clone(resolution=12))), device="cuda"))
    assert knn.last_backend == "warp_modal"


@pytest.mark.parametrize(("batch", "k", "backend"), [(1, 1, "warp_modal"), (2, 16, "warp_modal"), (2, 17, "modal")])
def test_neighbor_counts_up_to_16_fuse_and_larger_vote_in_torch(batch, k, backend) -> None:
    from fovi.arch.modal import modal_vote

    generator = torch.Generator().manual_seed(k)
    table = torch.randint(0, 31, (k, 20), generator=generator)
    values = _labels((batch, 2, 30), torch.int16, generator).cuda()
    actual, used = modal_vote(values, table.cuda())
    assert used == backend
    assert torch.equal(actual.cpu(), _cpu_vote(values, table, None))


def test_nan_payloads_are_distinct_labels() -> None:
    from fovi.arch.modal import modal_vote

    # Two quiet NaNs differing in one payload bit: the second is the majority.
    bits = torch.tensor([[[0x7FC00000, 0x7FC00001, 0x7FC00001]]], dtype=torch.int32)
    values = bits.view(torch.float32).cuda()
    table = torch.tensor([[0], [1], [2]]).cuda()
    pooled, backend = modal_vote(values, table)
    assert backend == "warp_modal"
    assert pooled.view(torch.int32).item() == 0x7FC00001


def test_conjugate_views_vote_in_torch() -> None:
    from fovi.arch.modal import modal_vote

    generator = torch.Generator().manual_seed(0)
    table = torch.randint(0, 9, (3, 4), generator=generator)
    values = torch.randn(2, 1, 8, dtype=torch.complex64, generator=generator).cuda().conj()
    pooled, backend = modal_vote(values, table.cuda())
    assert backend == "modal"
    assert torch.equal(pooled.cpu(), _cpu_vote(values.resolve_conj(), table, None))


def test_images_over_2_gib_are_rejected() -> None:
    from fovi.arch._fused import check_image_size

    # Meta tensors carry shapes and strides without memory.
    check_image_size(torch.empty_strided((1, 1, 4), (2**29, 4, 1), device="meta"), "test")
    with pytest.raises(ValueError, match="at most 2 GiB"):
        check_image_size(torch.empty_strided((2, 1, 4), (2**29, 4, 1), device="meta"), "test")


def test_knn_modal_matches_the_cpu_vote() -> None:
    iso_low = SamplingCoords(fov=90.0, cmf_a=9.0, res=6, style="isotropic", field_geometry="spherical")
    iso_high = iso_low.clone(resolution=12)
    knn = KNNPoolingLayer(4, iso_high, iso_low, mode="modal", device="cuda")
    labels = torch.randint(0, 3, (2, 2, len(iso_high)), dtype=torch.int32, device="cuda")
    pooled = knn(labels)
    assert knn.last_backend == "warp_modal"
    assert torch.equal(pooled.cpu(), _cpu_vote(labels, knn.knn_indices_pad_token, None))
    with pytest.raises(ValueError, match="shape"):
        knn(labels[..., :-1])


def _grid_modal():
    low = SamplingCoords(fov=90.0, cmf_a=9.0, res=6, style="warped_cartesian_as_grid", field_geometry="spherical")
    high = low.clone(resolution=12)
    grid = GridPoolingLayer(4, high, low, mode="modal").cuda()
    labels = torch.randint(0, 3, (2, 1, len(high)), dtype=torch.int32, device="cuda")
    return grid, labels


def _captured(layer, values):
    """Capture ``layer(values)`` into a CUDA graph, replay it and return its output and the backend it recorded."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(values)
    graph.replay()
    torch.cuda.synchronize()
    return out, layer.last_backend


def test_graph_capture_records_torch_until_warm_then_the_fused_kernel(monkeypatch) -> None:
    from fovi.arch import _fused

    grid, labels = _grid_modal()
    expected = _cpu_vote(labels, grid.neighbor_table, None)
    # As in a fresh process: no fused kernel loaded yet.
    monkeypatch.setattr(_fused, "_LOADED", set())
    monkeypatch.setattr(_fused, "_WARNED", set())
    with pytest.warns(UserWarning, match="before capturing"):
        out, backend = _captured(grid, labels)
    assert backend == "modal" and torch.equal(out.cpu(), expected)
    grid(labels)
    assert grid.last_backend == "warp_modal"
    out, backend = _captured(grid, labels)
    assert backend == "warp_modal" and torch.equal(out.cpu(), expected)


def test_grid_average_capture_falls_back_until_warm(monkeypatch) -> None:
    from fovi.arch import _fused

    low = SamplingCoords(fov=90.0, cmf_a=9.0, res=6, style="warped_cartesian_as_grid", field_geometry="spherical")
    grid = GridPoolingLayer(4, low.clone(resolution=12), low, mode="avg").cuda()
    image = torch.randint(0, 256, (2, 3, len(grid.in_coords)), dtype=torch.uint8, device="cuda")
    monkeypatch.setattr(_fused, "_LOADED", set())
    monkeypatch.setattr(_fused, "_WARNED", set())
    with pytest.warns(UserWarning, match="before capturing"):
        cold, backend = _captured(grid, image)
    assert backend == "torch_grid2d"
    expected = grid(image)
    assert grid.last_backend == "warp_grid2d"
    warm, backend = _captured(grid, image)
    assert backend == "warp_grid2d" and torch.equal(warm, expected)
    assert torch.allclose(cold.float(), expected.float(), atol=1)


def test_knn_average_capture_falls_back_until_warm() -> None:
    pytest.importorskip("cupy")
    iso_low = SamplingCoords(fov=90.0, cmf_a=9.0, res=6, style="isotropic", field_geometry="spherical")
    knn = KNNPoolingLayer(4, iso_low.clone(resolution=12), iso_low, mode="avg", device="cuda")
    image = torch.rand(2, 3, len(iso_low.clone(resolution=12)), device="cuda")
    with pytest.warns(UserWarning, match="before capturing"):
        cold, backend = _captured(knn, image)
    assert backend == "baseline"
    expected = knn(image)
    assert knn.last_backend == "cuda"
    warm, backend = _captured(knn, image)
    assert backend == "cuda" and torch.equal(warm, expected)
    assert torch.allclose(cold, expected, atol=1e-6, equal_nan=True)
