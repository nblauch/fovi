"""Arithmetic retinal pooling reduces over the photoreceptors that read the source image."""

import pytest
import torch
from fovi.arch.pooling import GridPoolingLayer
from fovi.sensing.projection import CameraModel, gaze_rotation
from fovi.sensing.samplers import PoolingGridSampler

LEVEL = 100.0
STYLES = ["warped_cartesian", "warped_cartesian_as_grid"]  # KNN and 2D grid poolers


def calibrated_sampler(mode: str, style: str, device: str = "cpu", backend: str = "torch") -> PoolingGridSampler:
    return PoolingGridSampler(
        50,
        5,
        8,
        res_mult=2,
        style=style,
        pool_mode=mode,
        gauss_sigma=0.5,
        device=device,
        backend=backend,
        field_geometry="spherical",
        camera_model=CameraModel("fisheye", (48, 64), (35, 35, 31.5, 23.5)),
        gaze_convention="pan_tilt",
    )


def planar_sampler(mode: str, style: str) -> PoolingGridSampler:
    return PoolingGridSampler(16, 5, 8, res_mult=2, style=style, pool_mode=mode, gauss_sigma=0.5, device="cpu")


def edge_gaze(explicit_rotation: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """A fixation, or the rotation that replaces it, that puts part of the retina off the image."""
    fixation = torch.tensor([[0.5, 0.98]])
    if explicit_rotation:
        return fixation, gaze_rotation(torch.tensor([[0.9, 0.0, 1.0]]), "pan_tilt")
    return fixation, None


def neighborhood_visibility(sampler: PoolingGridSampler, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each output's count of pooled photoreceptors and of those that are visible, both (N_low,)."""
    pooler = sampler.pooler
    table = pooler.neighbor_table if isinstance(pooler, GridPoolingLayer) else pooler.knn_indices_pad_token
    pooled = table < visible.shape[-1]
    seen = torch.nn.functional.pad(visible[0], (0, 1))[table]
    return pooled.sum(0), seen.sum(0)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("mode", ["avg", "gaussian"])
@pytest.mark.parametrize("explicit_rotation", [False, True])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_calibrated_samples_off_the_image_do_not_darken_the_pool(
    style: str, mode: str, explicit_rotation: bool, dtype: torch.dtype
) -> None:
    sampler = calibrated_sampler(mode, style)
    image = torch.full((1, 3, 48, 64), LEVEL).to(dtype)
    fixation, rotation = edge_gaze(explicit_rotation)

    pooled = sampler(image, fixation, rotation=rotation)

    # The fixture is only a test of the border if some neighborhood is partly on the image.
    visible = sampler.input_sampler.sample_visibility(image, fixation, rotation=rotation)
    count, seen = neighborhood_visibility(calibrated_sampler("avg", style), visible)
    assert ((seen > 0) & (seen < count)).any()
    lit = pooled > 0
    assert lit.any() and not lit.all()
    torch.testing.assert_close(pooled[lit], torch.full_like(pooled[lit], LEVEL))


@pytest.mark.parametrize("style", [*STYLES, "isotropic", "logpolar"])
@pytest.mark.parametrize("mode", ["avg", "gaussian"])
# A gaze on the image's edge puts on-axis samples exactly on it, where the sampler's rounding
# and the visibility mask's can disagree about a sample.
@pytest.mark.parametrize("gaze", [(0.5, 0.9), (0.0, 0.5), (0.5, 0.0)])
def test_planar_samples_off_the_image_do_not_darken_the_pool(
    style: str, mode: str, gaze: tuple[float, float]
) -> None:
    sampler = planar_sampler(mode, style)
    image = torch.full((1, 3, 64, 64), LEVEL)
    fixation = torch.tensor([gaze])

    pooled = sampler(image, fixation, fixation_size=32)

    lit = pooled > 0
    assert lit.any() and not lit.all()
    torch.testing.assert_close(pooled[lit], torch.full_like(pooled[lit], LEVEL))


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_average_pooling_wholly_on_the_image_is_the_plain_pool(style: str, dtype: torch.dtype) -> None:
    sampler = calibrated_sampler("avg", style)
    image = torch.arange(48 * 64).remainder(251).reshape(1, 1, 48, 64).expand(2, 3, -1, -1).to(dtype)
    fixation = torch.tensor([[0.5, 0.5], [0.45, 0.55]])

    visible = sampler.input_sampler.sample_visibility(image, fixation)
    assert torch.equal(visible, sampler.highres_valid_mask.expand_as(visible))
    plain = sampler.pooler(sampler.input_sampler(image, fixation).float())
    pooled = sampler(image, fixation)
    # Torch's grid pool scales a partial window's mean by a stored normalizer, which rounds
    # differently from the sum over the count; whole windows take the same division.
    count, _ = neighborhood_visibility(sampler, visible)
    whole = count == sampler.k
    assert whole.any()
    assert torch.equal(pooled[..., whole], plain[..., whole])
    torch.testing.assert_close(pooled, plain)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_cuda_average_pooling_wholly_on_the_image_is_the_plain_pool(style: str, dtype: torch.dtype) -> None:
    sampler = calibrated_sampler("avg", style, "cuda", "cuda")
    image = torch.arange(48 * 64, device="cuda").remainder(251).reshape(1, 1, 48, 64).expand(2, 3, -1, -1).to(dtype)
    fixation = torch.tensor([[0.5, 0.5], [0.45, 0.55]], device="cuda")

    with torch.inference_mode():
        plain = sampler.pooler(sampler.input_sampler(image, fixation).float())
        assert torch.equal(sampler(image, fixation), plain)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("mode", ["avg", "gaussian"])
@pytest.mark.parametrize("explicit_rotation", [False, True])
def test_cuda_pooling_off_the_image_matches_eager(style: str, mode: str, explicit_rotation: bool) -> None:
    sampler = calibrated_sampler(mode, style, "cuda", "cuda")
    image = torch.arange(48 * 64, device="cuda").remainder(251).to(torch.uint8).reshape(1, 1, 48, 64)
    fixation, rotation = edge_gaze(explicit_rotation)
    fixation = fixation.cuda()
    rotation = None if rotation is None else rotation.cuda()

    with torch.inference_mode():
        expected = sampler(image, fixation, direct=True, rotation=rotation)
        actual = sampler(image, fixation, rotation=rotation)
    torch.testing.assert_close(actual, expected)
    reference = calibrated_sampler(mode, style)(image.cpu(), fixation.cpu(), rotation=None if rotation is None else rotation.cpu())
    torch.testing.assert_close(actual.cpu(), reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("style", STYLES)
def test_pooling_off_the_image_replays_in_a_cuda_graph(style: str) -> None:
    sampler = calibrated_sampler("avg", style, "cuda", "cuda")
    image = torch.full((1, 3, 48, 64), LEVEL, device="cuda").to(torch.uint8)
    fixation = torch.tensor([[0.5, 0.5]], device="cuda")
    rotation = gaze_rotation(torch.tensor([[0.0, 0.0, 1.0]]), "pan_tilt").cuda()

    with torch.inference_mode():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                sampler(image, fixation, rotation=rotation)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pooled = sampler(image, fixation, rotation=rotation)
        rotation.copy_(gaze_rotation(torch.tensor([[0.9, 0.0, 1.0]]), "pan_tilt"))
        graph.replay()
        expected = sampler(image, fixation, rotation=rotation)

    lit = pooled > 0
    assert lit.any() and not lit.all()
    torch.testing.assert_close(pooled[lit], torch.full_like(pooled[lit], LEVEL))
    assert torch.equal(pooled, expected)


@pytest.mark.parametrize("style", STYLES)
def test_max_pooling_ignores_samples_off_the_image(style: str) -> None:
    sampler = calibrated_sampler("max", style)
    image = torch.full((1, 1, 48, 64), -LEVEL)
    fixation, _ = edge_gaze(False)

    pooled = sampler(image, fixation)

    visible = sampler.input_sampler.sample_visibility(image, fixation)
    count, seen = neighborhood_visibility(sampler, visible)
    partly = (seen > 0) & (seen < count)
    assert partly.any()
    torch.testing.assert_close(pooled[..., partly], torch.full_like(pooled[..., partly], -LEVEL))
    assert torch.count_nonzero(pooled[..., seen == 0]) == 0
