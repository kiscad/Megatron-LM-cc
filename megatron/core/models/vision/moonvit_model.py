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


class _Rope2DPosEmb(nn.Module):
    """Pre-computed 2D RoPE frequencies for a fixed image grid."""

    def __init__(self, dim: int, grid_h: int, grid_w: int, theta_base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.theta_base = theta_base
        self.freqs_cis = None

    def _precompute(self, device: torch.device) -> torch.Tensor:
        num_positions = self.grid_h * self.grid_w
        flat_pos = torch.arange(0, num_positions, device=device, dtype=torch.float32)
        x_pos = flat_pos % self.grid_w
        y_pos = flat_pos // self.grid_w
        dim_range = torch.arange(0, self.dim, 4, device=device, dtype=torch.float32)[
            : self.dim // 4
        ]
        freqs = 1.0 / (self.theta_base ** (dim_range / self.dim))
        x_freqs = torch.outer(x_pos, freqs)
        y_freqs = torch.outer(y_pos, freqs)
        freqs = torch.stack([x_freqs, y_freqs], dim=-1).reshape(
            self.grid_h * self.grid_w, self.dim // 2
        )
        # Store real-valued cos/sin pairs to avoid complex tensor kernels on accelerators
        # that do not support ComplexFloat.
        return torch.stack([freqs.cos(), freqs.sin()], dim=-1)

    def get_freqs_cis(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.freqs_cis is None or self.freqs_cis.device != device:
            self.freqs_cis = self._precompute(device)
        return self.freqs_cis.repeat(batch_size, 1, 1)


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
        grid_h: int,
        grid_w: int,
        attn_implementation: str,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.seq_length = grid_h * grid_w
        self.rope_2d = _Rope2DPosEmb(hidden_size // num_attention_heads, grid_h, grid_w)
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

    def forward(self, hidden_states: torch.Tensor, batch_size: int) -> torch.Tensor:
        cu_seqlens = torch.arange(
            0,
            (batch_size + 1) * self.seq_length,
            self.seq_length,
            device=hidden_states.device,
            dtype=torch.int32,
        )
        rope_freqs_cis = self.rope_2d.get_freqs_cis(batch_size, hidden_states.device)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens, self.seq_length, rope_freqs_cis)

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
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, self.seq_length, self.hidden_size, dtype=transformer_config.params_dtype)
        )
        nn.init.normal_(self.position_embeddings, mean=0.0, std=0.02)

        attn_implementation = getattr(transformer_config, "vision_attn_implementation", "sdpa")
        self.encoder = _MoonViTEncoder(
            hidden_size=transformer_config.hidden_size,
            intermediate_size=transformer_config.ffn_hidden_size,
            num_attention_heads=transformer_config.num_attention_heads,
            num_layers=transformer_config.num_layers,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            attn_implementation=attn_implementation,
        )

    def set_input_tensor(self, input_tensor: Optional[torch.Tensor]) -> None:
        # Vision encoder lives only on the first pipeline stage for this initial adaptation.
        del input_tensor

    def forward(
        self, images: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        del attention_mask
        hidden_states = self.patch_embed(images)
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()
        hidden_states = hidden_states + self.position_embeddings

        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.view(batch_size * self.seq_length, self.hidden_size)
        hidden_states = self.encoder(hidden_states, batch_size)
        hidden_states = hidden_states.view(batch_size, self.seq_length, self.hidden_size)
        return hidden_states
