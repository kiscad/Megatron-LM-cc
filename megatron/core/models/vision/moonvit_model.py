# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.models.common.vision_module.vision_module import VisionModule

try:
    from flash_attn import flash_attn_varlen_func

    HAVE_FLASH_ATTN = True
except ImportError:
    HAVE_FLASH_ATTN = False


def _apply_rope_vision(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply fixed 2D rotary embeddings to vision q/k tensors."""

    freqs_cis = freqs_cis.unsqueeze(-3)
    cos = freqs_cis[..., 0]
    sin = freqs_cis[..., 1]

    def rotate(tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.float().view(*tensor.shape[:-1], -1, 2)
        tensor_0 = tensor[..., 0]
        tensor_1 = tensor[..., 1]
        return torch.stack(
            (tensor_0 * cos - tensor_1 * sin, tensor_0 * sin + tensor_1 * cos),
            dim=-1,
        ).flatten(-2)

    q_out = rotate(q)
    k_out = rotate(k)
    return q_out.type_as(q), k_out.type_as(k)


def _vision_attention_flash(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_cu_seqlens: torch.Tensor,
    k_cu_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> torch.Tensor:
    attn_out = flash_attn_varlen_func(
        q,
        k,
        v,
        q_cu_seqlens,
        k_cu_seqlens,
        max_seqlen_q,
        max_seqlen_k,
        causal=False,
    )
    if isinstance(attn_out, tuple):
        attn_out = attn_out[0]
    return attn_out.flatten(start_dim=-2)


def _vision_attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_cu_seqlens: torch.Tensor,
    k_cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Fallback attention path for environments without flash-attn."""
    outputs = []
    hidden_size = q.shape[1] * q.shape[2]
    for idx in range(1, len(q_cu_seqlens)):
        q_start = q_cu_seqlens[idx - 1].item()
        q_end = q_cu_seqlens[idx].item()
        k_start = k_cu_seqlens[idx - 1].item()
        k_end = k_cu_seqlens[idx].item()

        q_seq = q[q_start:q_end].transpose(0, 1)
        k_seq = k[k_start:k_end].transpose(0, 1)
        v_seq = v[k_start:k_end].transpose(0, 1)
        attn_out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, dropout_p=0.0)
        outputs.append(attn_out.transpose(0, 1).reshape(q_end - q_start, hidden_size))

    if not outputs:
        return torch.empty((0, hidden_size), dtype=q.dtype, device=q.device)
    return torch.cat(outputs, dim=0)


def _get_1d_sincos_pos_embed(embed_dim: int, length: int) -> torch.Tensor:
    assert embed_dim % 2 == 0
    pos = torch.arange(length, dtype=torch.float32)
    omega = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000**omega)
    out = torch.outer(pos, omega)
    return torch.cat([out.sin(), out.cos()], dim=1)


def _run_with_determinism_disabled(func):
    if not torch.are_deterministic_algorithms_enabled():
        return func()

    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        return func()
    finally:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)


class _BicubicInterpolateDeterminismBypass(torch.autograd.Function):
    """Bicubic interpolate while keeping the global deterministic policy intact.

    CUDA bicubic backward has no deterministic implementation in PyTorch today.
    Restrict the exception to this position-embedding resize so the rest of the
    training step can still run with deterministic algorithms enforced.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor, height: int, width: int) -> torch.Tensor:
        ctx.input_size = tuple(input_.shape)
        ctx.output_size = (height, width)
        ctx.align_corners = False
        return _run_with_determinism_disabled(
            lambda: torch.ops.aten.upsample_bicubic2d.default(
                input_, [height, width], ctx.align_corners, None, None
            )
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = _run_with_determinism_disabled(
            lambda: torch.ops.aten.upsample_bicubic2d_backward.default(
                grad_output.contiguous(),
                list(ctx.output_size),
                list(ctx.input_size),
                ctx.align_corners,
                None,
                None,
            )
        )
        return grad_input, None, None


def _bicubic_interpolate_allowing_cuda_backward(input_: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if input_.is_cuda and torch.are_deterministic_algorithms_enabled():
        return _BicubicInterpolateDeterminismBypass.apply(input_, size[0], size[1])
    return F.interpolate(input_, size=size, mode="bicubic")


class _Learnable2DInterpPosEmbDividedFixed(nn.Module):
    """Kimi MoonViT divided fixed 2D/time positional embedding."""

    def __init__(
        self,
        height: int,
        width: int,
        num_frames: int,
        dim: int,
        interpolation_mode: str = "bicubic",
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.dim = dim
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        self.register_buffer(
            "time_weight",
            _get_1d_sincos_pos_embed(dim, num_frames).unsqueeze(1),
            persistent=False,
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight)

    def _spatial_embedding(self, height: int, width: int) -> torch.Tensor:
        if (height, width) == self.weight.shape[:-1]:
            return self.weight.flatten(end_dim=1)

        weight = self.weight.float()
        spatial_weight = weight.permute(2, 0, 1).unsqueeze(0)
        if self.interpolation_mode == "bicubic":
            pos_emb = _bicubic_interpolate_allowing_cuda_backward(
                spatial_weight, size=(height, width)
            )
        else:
            pos_emb = F.interpolate(
                spatial_weight,
                size=(height, width),
                mode=self.interpolation_mode,
            )
        return pos_emb.squeeze(0).permute(1, 2, 0).flatten(end_dim=1).to(self.weight.dtype)

    def forward(self, hidden_states: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        pos_embs = []
        for t, h, w in grid_thws.tolist():
            assert t <= self.num_frames, f"t={t} exceeds num_frames={self.num_frames}"
            pos_emb_2d = self._spatial_embedding(h, w)
            if t == 1:
                pos_emb_3d = pos_emb_2d
            else:
                time_weight = self.time_weight[:t].to(device=pos_emb_2d.device, dtype=pos_emb_2d.dtype)
                pos_emb_3d = pos_emb_2d.unsqueeze(0).repeat(t, 1, 1) + time_weight
            pos_embs.append(pos_emb_3d.reshape(-1, pos_emb_3d.shape[-1]))

        position_embeddings = torch.cat(pos_embs, dim=0).to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        return hidden_states + position_embeddings


class _Rope2DPosEmb(nn.Module):
    """Pre-computed 2D RoPE frequencies with Kimi's repeated-grid layout."""

    def __init__(
        self,
        dim: int,
        max_height: int = 512,
        max_width: int = 512,
        theta_base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        assert self.dim % 4 == 0, "dim must be divisible by 4"
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base

    def _precompute(self, device: torch.device) -> torch.Tensor:
        num_positions = self.max_height * self.max_width
        flat_pos = torch.arange(0, num_positions, device=device, dtype=torch.float32)
        x_pos = flat_pos % self.max_width
        y_pos = flat_pos // self.max_width
        dim_range = torch.arange(0, self.dim, 4, device=device, dtype=torch.float32)[
            : self.dim // 4
        ]
        freqs = 1.0 / (self.theta_base ** (dim_range / self.dim))
        x_freqs = torch.outer(x_pos, freqs)
        y_freqs = torch.outer(y_pos, freqs)
        freqs = torch.stack([x_freqs, y_freqs], dim=-1).reshape(
            self.max_height, self.max_width, self.dim // 2
        )
        # Store real-valued cos/sin pairs to avoid complex tensor kernels on accelerators
        # that do not support ComplexFloat.
        return torch.stack([freqs.cos(), freqs.sin()], dim=-1)

    def get_freqs_cis(self, grid_thws: torch.Tensor, device: torch.device) -> torch.Tensor:
        if not hasattr(self, "freqs_cis"):
            self.register_buffer("freqs_cis", self._precompute(device), persistent=False)
        elif self.freqs_cis.device != device:
            self.freqs_cis = self._precompute(device)

        shapes = grid_thws.tolist()
        assert all(1 <= h <= self.max_height and 1 <= w <= self.max_width for _, h, w in shapes), (
            shapes,
            self.max_height,
            self.max_width,
        )
        return torch.cat(
            [
                self.freqs_cis[:h, :w].reshape(-1, self.dim // 2, 2).repeat(t, 1, 1)
                for t, h, w in shapes
            ],
            dim=0,
        )


class _MoonViTMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states), approximate="tanh"))


class _MoonViTEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        attn_implementation: str,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.attn_implementation = attn_implementation

        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.mlp = _MoonViTMLP(hidden_size, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        rope_freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        qkv = self.qkv(hidden_states)
        qkv = qkv.view(
            qkv.shape[0],
            3,
            self.num_attention_heads,
            self.head_dim,
        )
        q, k, v = torch.unbind(qkv, dim=1)
        q, k = _apply_rope_vision(q, k, rope_freqs_cis)

        if self.attn_implementation == "flash_attention_2" and HAVE_FLASH_ATTN:
            attn_out = _vision_attention_flash(
                q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen
            )
        else:
            attn_out = _vision_attention_sdpa(q, k, v, cu_seqlens, cu_seqlens)

        hidden_states = residual + self.proj(attn_out)
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _MoonViTEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_layers: int,
        attn_implementation: str,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.rope_2d = _Rope2DPosEmb(hidden_size // num_attention_heads)
        self.layers = nn.ModuleList(
            [
                _MoonViTEncoderLayer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_attention_heads=num_attention_heads,
                    attn_implementation=attn_implementation,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_layernorm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        lengths = torch.cat(
            (
                torch.zeros(1, dtype=grid_thws.dtype, device=grid_thws.device),
                grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2],
            )
        )
        max_seqlen = lengths.max().item()
        cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32).to(hidden_states.device)
        rope_freqs_cis = self.rope_2d.get_freqs_cis(grid_thws, hidden_states.device)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens, max_seqlen, rope_freqs_cis)

        return self.final_layernorm(hidden_states)


class MoonViTModel(VisionModule):
    """Fixed-resolution MoonViT image encoder for Kimi-K2.5-VL style pretraining."""

    def __init__(
        self,
        transformer_config,
        patch_dim: int = 14,
        img_h: int = 448,
        img_w: int = 448,
    ) -> None:
        super().__init__(config=transformer_config)

        if has_config_logger_enabled(transformer_config):
            log_config_to_disk(transformer_config, locals(), prefix=type(self).__name__)

        assert img_h % patch_dim == 0, f"img_h={img_h} must be divisible by patch_dim={patch_dim}"
        assert img_w % patch_dim == 0, f"img_w={img_w} must be divisible by patch_dim={patch_dim}"
        assert (
            transformer_config.hidden_size % transformer_config.num_attention_heads == 0
        ), "vision hidden_size must be divisible by num_attention_heads"

        self.class_token_len = 0
        self.patch_dim = patch_dim
        self.img_h = img_h
        self.img_w = img_w
        self.grid_h = img_h // patch_dim
        self.grid_w = img_w // patch_dim
        self.seq_length = self.grid_h * self.grid_w
        self.hidden_size = transformer_config.hidden_size

        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=self.hidden_size,
            kernel_size=patch_dim,
            stride=patch_dim,
            bias=True,
        )
        self.position_embeddings = _Learnable2DInterpPosEmbDividedFixed(
            height=getattr(transformer_config, "init_pos_emb_height", 64),
            width=getattr(transformer_config, "init_pos_emb_width", 64),
            num_frames=getattr(transformer_config, "init_pos_emb_time", 4),
            dim=self.hidden_size,
        )

        attn_implementation = getattr(transformer_config, "vision_attn_implementation", "sdpa")
        self.encoder = _MoonViTEncoder(
            hidden_size=transformer_config.hidden_size,
            intermediate_size=transformer_config.ffn_hidden_size,
            num_attention_heads=transformer_config.num_attention_heads,
            num_layers=transformer_config.num_layers,
            attn_implementation=attn_implementation,
        )

    def set_input_tensor(self, input_tensor: Optional[torch.Tensor]) -> None:
        # Vision encoder lives only on the first pipeline stage for this initial adaptation.
        del input_tensor

    def forward(
        self,
        images: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        grid_thws: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del attention_mask
        if grid_thws is None:
            hidden_states = self.patch_embed(images)
            hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()
            batch_size = hidden_states.shape[0]
            grid_thws = torch.tensor(
                [[1, self.grid_h, self.grid_w]],
                dtype=torch.long,
                device=hidden_states.device,
            ).repeat(batch_size, 1)
            hidden_states = hidden_states.view(batch_size * self.seq_length, self.hidden_size)
        else:
            assert images.shape[-2:] == (self.patch_dim, self.patch_dim), (
                "patchified MoonViT inputs must have shape [num_patches, 3, patch_dim, patch_dim]"
            )
            grid_thws = grid_thws.to(device=images.device, dtype=torch.long)
            hidden_states = self.patch_embed(images).view(images.shape[0], self.hidden_size)

        hidden_states = self.position_embeddings(hidden_states, grid_thws)
        hidden_states = self.encoder(hidden_states, grid_thws)

        lengths = grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2]
        assert torch.all(lengths == lengths[0]).item(), (
            "Megatron Kimi-K2.5-VL fixed-resolution path expects equal vision sequence lengths"
        )
        hidden_states = hidden_states.view(grid_thws.shape[0], lengths[0].item(), self.hidden_size)
        return hidden_states
