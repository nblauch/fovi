from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoConfig
try:
    from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTRotaryEmbedding
except ImportError:  # transformers < 5.26 names the same module DINOv3ViTRopePositionEmbedding.
    from transformers.models.dinov3_vit.modeling_dinov3_vit import (
        DINOv3ViTRopePositionEmbedding as DINOv3ViTRotaryEmbedding,
    )
import os
from omegaconf import open_dict

from ..sensing.coords import SamplingCoords, SamplingCoordsBank, is_cmf_sequence
from ..utils.lora import apply_lora
from ..utils import add_to_all
from .knnvit import KNNPatchEmbedding, PartitioningPatchEmbedding, KNNPartitioningPatchEmbedding, FoviDinoV3RoPE, resample_patch_embed_conv
from .omni_isotropic import OmniIsotropicPatchEmbedding, POSITION_SPACES, is_omni_isotropic
from transformers.modeling_outputs import BaseModelOutputWithPooling

__all__ = []


@add_to_all(__all__)
def configure_dinov3_positions(
    model: nn.Module,
    *,
    sensor_coords: SamplingCoords | SamplingCoordsBank,
    patch_size: int,
    position_coordinate_space: str | None = None,
) -> None:
    """Configure dense DINO RoPE using a Fovi sensor's native or visual positions.

    Args:
        model: Loaded Hugging Face DINOv3 model with its dense patch embedding.
        sensor_coords: Full-resolution grid sensor, before patch embedding.
        patch_size: Square convolutional patch size in sensor pixels.
        position_coordinate_space: ``cortical`` for ordinary image positions or
            ``cartesian`` for visual-field patch positions. None preserves saved
            model metadata, or selects cortical for an ordinary pretrained model.

    The resolved setting and sensor parameters are saved in the model config.
    No model weights or patch convolution are changed by this function.
    """
    if not sensor_coords.style.endswith('_as_grid'):
        raise ValueError("Dense DINO positions require an _as_grid sensor")
    space = position_coordinate_space
    if space is None:
        space = getattr(model.config, 'position_coordinate_space', 'cortical')
    # A checkpoint trained across levels keeps that requirement when reconfigured for one level.
    saved_cmf_a = getattr(model.config, 'fovi_sensor', {}).get('cmf_a')
    multi_level = isinstance(sensor_coords, SamplingCoordsBank) or is_cmf_sequence(saved_cmf_a)
    if multi_level and space != 'cortical':
        raise ValueError('Multi-level cmf_a requires cortical ViT positions; Cartesian positions are unsupported')
    if space not in ('cortical', 'cartesian'):
        raise ValueError("position_coordinate_space must be 'cortical' or 'cartesian'")
    if isinstance(patch_size, bool) or not isinstance(patch_size, int) or patch_size <= 0 or sensor_coords.resolution % patch_size:
        raise ValueError("Sensor resolution must be divisible by positive patch_size")
    patch_embedding = model.embeddings.patch_embeddings
    expected_shape = (patch_size, patch_size)
    if patch_embedding.kernel_size != expected_shape or patch_embedding.stride != expected_shape:
        raise ValueError("patch_size must match the dense patch convolution kernel and stride")
    model.config.patch_size = patch_size
    model.config.image_size = sensor_coords.resolution
    model.config.position_coordinate_space = space
    model.config.fovi_sensor = {
        'fov': sensor_coords.fov, 'cmf_a': list(sensor_coords.cmf_a) if isinstance(sensor_coords, SamplingCoordsBank) else sensor_coords.cmf_a,
        'resolution': sensor_coords.resolution, 'style': sensor_coords.style,
        'fov_type': sensor_coords.fov_type, 'field_geometry': sensor_coords.field_geometry,
        'radius_norm': sensor_coords.radius_norm,
    }
    device = model.embeddings.patch_embeddings.weight.device
    native_rope = DINOv3ViTRotaryEmbedding(model.config).to(device)
    native_rope.inv_freq.copy_(model.rope_embeddings.inv_freq)
    native_rope.train(model.training)
    if space == 'cortical':
        model.rope_embeddings = native_rope
    elif space == 'cartesian':
        patches = sensor_coords.clone(
            resolution=sensor_coords.resolution // patch_size, device=device)
        positions = patches.as_grid(patches.cartesian_rowcol, sample_dim=0).reshape(-1, 2)
        rope = FoviDinoV3RoPE(
            model.config.rope_theta,
            model.config.hidden_size // model.config.num_attention_heads,
            positions, device=device, position_config=model.config)
        # Use the upstream frequency initialization exactly, including rounding.
        rope.inv_freq.copy_(native_rope.inv_freq)
        rope.train(model.training)
        model.rope_embeddings = rope


def _get_dinov3_layers(model):
    """Return transformer blocks across supported Transformers layouts."""
    if hasattr(model, 'layer'):
        return model.layer
    if hasattr(model, 'model') and hasattr(model.model, 'layer'):
        return model.model.layer
    if hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):
        return model.encoder.layer
    raise AttributeError(
        f"Cannot locate transformer layers on {type(model).__name__}"
    )


def _remap_dinov3_layer_keys(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    local_metadata: dict[str, int],
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Translate known Transformers block paths before recursive strict loading.

    Rename the whole block prefix so ordinary weights and LoRA parametrizations
    move together. Unknown keys and tensor shape errors remain PyTorch errors.
    """
    layouts = ('layer', 'model.layer', 'encoder.layer')
    layers = _get_dinov3_layers(module)
    target = next(name for name, child in module.named_modules() if child is layers)
    if target not in layouts:
        raise RuntimeError(f'Unsupported DINOv3 layer path: {target!r}')
    sources = [
        layout for layout in layouts
        if any(key.startswith(f'{prefix}{layout}.') for key in state_dict)
    ]
    if len(sources) > 1:
        raise RuntimeError(f'Checkpoint contains multiple DINOv3 layer layouts: {sources}')
    if not sources or sources[0] == target:
        return
    source_prefix = f'{prefix}{sources[0]}.'
    target_prefix = f'{prefix}{target}.'
    for key in tuple(state_dict):
        if key.startswith(source_prefix):
            state_dict[target_prefix + key[len(source_prefix):]] = state_dict.pop(key)


def _select_dinov3_output(output, output_mode, num_register_tokens):
    """Select a tensor view from the native Hugging Face model output."""
    if output_mode == 'pooled':
        # Keep the established FOVI single-token sequence contract.
        return output.pooler_output.unsqueeze(1)
    if output_mode == 'tokens':
        return output.last_hidden_state
    if output_mode == 'patch_tokens':
        num_prefix_tokens = 1 + num_register_tokens
        return output.last_hidden_state[:, num_prefix_tokens:]
    raise ValueError(
        "cfg.model.output_mode must be 'pooled', 'tokens', or 'patch_tokens' "
        f"(got {output_mode!r})."
    )


def forward_omni_isotropic(
    model: nn.Module, pixel_values: torch.Tensor, cmf_indices: torch.Tensor | None = None,
    bool_masked_pos: torch.Tensor | None = None,
) -> BaseModelOutputWithPooling:
    """Pass level selection explicitly to patch projection and rotary positions."""
    if cmf_indices is None:
        raise ValueError('Omni-isotropic backbone requires explicit cmf_indices')
    embedding = model.embeddings
    pixels = pixel_values.to(embedding.patch_embeddings.weight.dtype)
    patches = embedding.patch_embeddings(pixels, cmf_indices).transpose(1, 2)
    if bool_masked_pos is not None:
        patches = torch.where(bool_masked_pos.unsqueeze(-1), embedding.mask_token.to(patches.dtype), patches)
    batch = pixels.shape[0]
    hidden = torch.cat((embedding.cls_token.expand(batch, -1, -1), embedding.register_tokens.expand(batch, -1, -1), patches), dim=1)
    positions = model.rope_embeddings(pixels, cmf_indices)
    for layer in _get_dinov3_layers(model):
        output = layer(hidden, position_embeddings=positions)
        # Transformers 4 returns a tuple; Transformers 5 returns the hidden tensor.
        hidden = output if isinstance(output, torch.Tensor) else output[0]
    hidden = model.norm(hidden)
    return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden[:, 0])


@add_to_all(__all__)
def load_dinov3(path, device='cuda', pretrained=True):
    """Load a DinoV3 model and processor from Hugging Face.

    Requires HF_TOKEN environment variable to be set for gated models.

    Args:
        path (str): Path or model identifier for the DinoV3 model.
        device (str, optional): Device to load the model on. Defaults to 'cuda'.

    Returns:
        tuple: A tuple containing (model, processor).
    """
    processor = AutoImageProcessor.from_pretrained(path)
    if pretrained:
        model = AutoModel.from_pretrained(path).to(device)
    else:
        config = AutoConfig.from_pretrained(path)
        model = AutoModel.from_config(config).to(device)
    return model, processor


@add_to_all(__all__)
def build_fovi_dinov3(cfg, device='cuda'):
    """Build a foveated DinoV3 model from configuration.

    Args:
        cfg: Configuration object containing model and training parameters.
        device (str, optional): Device to build the model on. Defaults to 'cuda'.

    Returns:
        torch.nn.Module: The configured DinoV3 model.
    """

    # The cuDNN fused-attention SDPA backend produces NaN gradients in the ViT
    # attention backward on sm_90 (Hopper), silently corrupting the trainable LoRA
    # parameters while the loss stays finite. It is the default SDPA backend on some
    # Hopper stacks (e.g. recent NGC containers); flash/efficient/math are all correct.
    # Disable it globally so DINOv3 training/inference is correct regardless of stack.
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)

    omni_isotropic = is_omni_isotropic(cfg)
    if is_cmf_sequence(cfg.saccades.cmf_a):
        if cfg.saccades.mode not in ('warped_cartesian_as_grid', 'isotropic_fixn_calibrated'):
            raise ValueError('Multi-level cmf_a requires a supported fixed-count sampling style')
        if not omni_isotropic and cfg.model.vit.get('position_coordinate_space') == 'cartesian':
            raise ValueError('Multi-level cmf_a requires cortical ViT positions; Cartesian positions are unsupported')
    load_weights = getattr(cfg.pretrained_model, 'load_weights', True)
    model, processor = load_dinov3(cfg.pretrained_model.path, device=device, pretrained=load_weights)

    position_space = cfg.model.vit.get('position_coordinate_space')
    if position_space is None:
        default_space = 'cortical' if cfg.saccades.mode.endswith('_as_grid') else 'cartesian'
        position_space = getattr(model.config, 'position_coordinate_space', default_space)
    if is_cmf_sequence(cfg.saccades.cmf_a) and not omni_isotropic and position_space != 'cortical':
        raise ValueError('Multi-level cmf_a requires cortical ViT positions; Cartesian positions are unsupported')
    allowed_positions = POSITION_SPACES if omni_isotropic else ('cortical', 'cartesian')
    if position_space not in allowed_positions:
        raise ValueError(f"position_coordinate_space must be one of {allowed_positions}")
    with open_dict(cfg.model.vit):
        cfg.model.vit.position_coordinate_space = position_space

    if omni_isotropic:
        if cfg.saccades.field_geometry not in ('planar', 'spherical') or cfg.saccades.fov_type != 'circular':
            raise ValueError('Omni isotropic requires circular planar or spherical geometry')
        if cfg.model.vit.partitioning_patches != 'KNN':
            raise ValueError('Omni isotropic requires partitioning_patches=KNN')
        patch_embed = OmniIsotropicPatchEmbedding(
            fov=cfg.saccades.fov, cmf_a=cfg.saccades.cmf_a,
            resolution=cfg.saccades.resize_size, patch_size=cfg.model.vit.patch_size,
            # Older saved configs use the pretrained kernel side implicitly.
            reference_side=cfg.model.vit.get('reference_side', cfg.pretrained_model.patch_size), in_channels=3,
            # Preserve perimeter placement when reconstructing older checkpoints.
            patch_max_coord_val=cfg.model.vit.get('patch_max_coord_val', 1.0),
            embed_dim=model.config.hidden_size, sample_cortex=cfg.saccades.sample_cortex, device=device,
            position_coordinate_space=position_space, field_geometry=cfg.saccades.field_geometry)
        if cfg.pretrained_model.use_patch_weights:
            patch_embed.load_conv2d_weights(model.embeddings.patch_embeddings)
        model.embeddings.patch_embeddings = patch_embed
        model.rope_embeddings = FoviDinoV3RoPE(
            model.config.rope_theta, model.config.hidden_size // model.config.num_attention_heads,
            patch_embed.positions, device=device)
        model.config.position_coordinate_space = position_space
        model.config.fovi_sensor = {
            'fov': cfg.saccades.fov, 'cmf_a': list(cfg.saccades.cmf_a),
            'resolution': cfg.saccades.resize_size, 'style': cfg.saccades.mode,
            'field_geometry': cfg.saccades.field_geometry, 'fov_type': cfg.saccades.fov_type,
            'radius_norm': cfg.saccades.radius_norm, 'sample_cortex': cfg.saccades.sample_cortex,
        }
        model.total_embed_dim = patch_embed.out_channels * patch_embed.num_patches
    elif 'as_grid' not in cfg.saccades.mode:
        if cfg.model.vit.partitioning_patches == 'KNN':
            patch_cls = KNNPartitioningPatchEmbedding
            kwargs = dict(
                cart_patch_size=cfg.model.vit.patch_size,
            )
        elif cfg.model.vit.partitioning_patches:
            patch_cls = PartitioningPatchEmbedding
            kwargs = dict(
                cart_patch_size=cfg.model.vit.patch_size,
            )
        else:
            patch_cls = KNNPatchEmbedding
            kwargs = dict(
                patch_overlap_factor=cfg.model.vit.patch_overlap_factor,
                new_parameterization=cfg.model.vit.new_parameterization,
                cart_patch_size=cfg.model.vit.patch_size,
                )
        patch_embed = patch_cls(
            in_channels=3,
            embed_dim=model.config.hidden_size,
            in_res=cfg.saccades.resize_size,
            fov=cfg.saccades.fov,
            cmf_a=cfg.saccades.cmf_a,
            style=cfg.saccades.mode,
            auto_match_cart_resources=True,
            in_cart_res=cfg.saccades.resize_size,
            max_coord_val='auto',
            device=device,
            arch_flag='',
            sample_cortex=cfg.saccades.sample_cortex,
            force_patches_less_than_matched=cfg.model.vit.force_patches_less_than_matched,
            ref_frame_side_length=cfg.pretrained_model.patch_size,
            transposed=True,
            bias=True,
            isotropic_plotting_type=getattr(cfg.saccades, 'isotropic_plotting_type', 'v1like'),
            fov_type=getattr(cfg.saccades, 'fov_type', 'circular'),
            field_geometry=cfg.saccades.field_geometry,
            radius_norm=getattr(cfg.saccades, 'radius_norm', 2.0),
            **kwargs,
        )
        # load in pretrained weights to foveated patch embedding
        if cfg.pretrained_model.use_patch_weights:
            # resample if needed
            pretrained_patch_emb = model.embeddings.patch_embeddings
            patch_embed.load_conv2d_weights(pretrained_patch_emb)

        # replace standard patch embedding with foveated version
        model.embeddings.patch_embeddings = patch_embed.to(device)

        patch_coords = model.embeddings.patch_embeddings.out_coords
        if position_space == 'cartesian':
            positions = patch_coords.cartesian_rowcol
        elif position_space == 'cortical':
            if patch_coords.cortical is None or patch_coords.cortical.shape[-1] != 2:
                raise ValueError("Cortical positions require a native two-dimensional manifold")
            positions = patch_coords.cortical
        model.rope_embeddings = FoviDinoV3RoPE(model.config.rope_theta, model.config.hidden_size // model.config.num_attention_heads, positions, device=device)
        model.config.position_coordinate_space = position_space

         # convenience access to total number of outputs units
        model.total_embed_dim = model.embeddings.patch_embeddings.out_channels * len(model.embeddings.patch_embeddings.out_coords)
    else:
        model.total_embed_dim = model.embeddings.patch_embeddings.out_channels * ((cfg.saccades.resize_size//cfg.model.vit.patch_size)**2)

        if not cfg.pretrained_model.use_patch_weights:
            # reinit patch weights
            torch.nn.init.kaiming_normal_(model.embeddings.patch_embeddings.weight)

        # resample patch embedding to desired size
        model.embeddings.patch_embeddings = resample_patch_embed_conv(
            model.embeddings.patch_embeddings,
            target_hw = (cfg.model.vit.patch_size, cfg.model.vit.patch_size),
            preserve_kernel_norm=getattr(cfg.pretrained_model, 'preserve_patch_norm', False),
        )

        coord_cls = SamplingCoordsBank if is_cmf_sequence(cfg.saccades.cmf_a) else SamplingCoords
        sensor_coords = coord_cls(
            cfg.saccades.fov, cfg.saccades.cmf_a, cfg.saccades.resize_size,
            device=device, style=cfg.saccades.mode,
            fov_type=cfg.saccades.get('fov_type', 'circular'),
            field_geometry=cfg.saccades.field_geometry,
            radius_norm=cfg.saccades.get('radius_norm', 2.0))
        configure_dinov3_positions(
            model, sensor_coords=sensor_coords, patch_size=cfg.model.vit.patch_size,
            position_coordinate_space=position_space)

    # create wrapper to make a fovinet model
    model.forward_head = lambda x: x # just replace the forward_head function with an identity mapper

    output_mode = getattr(cfg.model, 'output_mode', 'pooled')
    num_register_tokens = getattr(model.config, 'num_register_tokens', 0)
    native_forward = model.forward

    def forward(*args, **kwargs):
        return _select_dinov3_output(
            forward_omni_isotropic(model, *args, **kwargs) if omni_isotropic else native_forward(*args, **kwargs),
            output_mode,
            num_register_tokens,
        )

    model.forward = forward

    model = prep_fovi_dinov3_finetuning(model, cfg, device=device)
    model.register_load_state_dict_pre_hook(_remap_dinov3_layer_keys)

    return model


@add_to_all(__all__)
def prep_fovi_dinov3_finetuning(model, cfg, device='cuda', key='pretrained_model'):
    """Prepare a DinoV3 model for fine-tuning based on configuration.

    Args:
        model: The DinoV3 model to prepare.
        cfg: Configuration object containing fine-tuning parameters.
        device (str, optional): Device to prepare the model on. Defaults to 'cuda'.
        key (str): which key of the config to look for finetuning strategies
    Returns:
        torch.nn.Module: The prepared model with appropriate parameters frozen/unfrozen.
    """

    layers = _get_dinov3_layers(model)

    if cfg.get(key).freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if cfg.get(key).get('unfreeze_patch_embed', False):
        for param in model.embeddings.patch_embeddings.param():
            param.requires_grad = False

    if cfg.get(key).get('unfreeze_norm', False):
        for param in model.norm.parameters():
            param.requires_grad = True

    if cfg.get(key).unfreeze_layers is not None:
        if isinstance(cfg.get(key).unfreeze_layers, int):
            cfg.get(key).unfreeze_layers = [cfg.get(key).unfreeze_layers]
        for layer in cfg.get(key).unfreeze_layers:
            if layer == -1:
                layer_module = model.embeddings.patch_embeddings
            else:
                layer_module = layers[layer]
            for param in layer_module.parameters():
                param.requires_grad = True

    if cfg.get(key).unfreeze_all_norms:
        for layer in layers:
            for ln in [layer.norm1, layer.norm2, layer.layer_scale1, layer.layer_scale2]:
                for param in ln.parameters():
                    param.requires_grad = True

    if cfg.get(key).lora is not None and cfg.get(key).lora.layers is not None:
        for ii in cfg.get(key).lora.layers:
            if ii == -1:
                # patch embedding -- just has a single weight, no sublayers
                layer = model.embeddings.patch_embeddings
                apply_lora(layer, r=cfg.get(key).lora.r, alpha=cfg.get(key).lora.alpha, device=device)
                continue
            else:
                layer = layers[ii]
            for sublayer in cfg.get(key).lora.sublayers:
                parent, child = sublayer.split('.')
                apply_lora(getattr(getattr(layer, parent), child), r=cfg.get(key).lora.r, alpha=cfg.get(key).lora.alpha, device=device)

    return model
