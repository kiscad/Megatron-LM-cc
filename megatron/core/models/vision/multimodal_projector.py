# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
import torch

from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import make_viewless_tensor


class PatchMergerProjector(MegatronModule):
    """Kimi-style patch merger MLP projector for fixed-resolution image grids."""

    def __init__(self, config: TransformerConfig, input_size: int):
        super().__init__(config=config)

        merge_kernel_size = getattr(config, "mm_patch_merge_size", (2, 2))
        if isinstance(merge_kernel_size, int):
            merge_kernel_size = (merge_kernel_size, merge_kernel_size)

        self.patch_grid_h = getattr(config, "vision_patch_grid_h", None)
        self.patch_grid_w = getattr(config, "vision_patch_grid_w", None)
        assert self.patch_grid_h is not None and self.patch_grid_w is not None, (
            "patchmerger projector requires vision_patch_grid_h and vision_patch_grid_w"
        )

        self.merge_kernel_size = merge_kernel_size
        merge_h, merge_w = merge_kernel_size
        assert (
            self.patch_grid_h % merge_h == 0 and self.patch_grid_w % merge_w == 0
        ), "vision patch grid must be divisible by mm_patch_merge_size"

        self.pre_norm = torch.nn.LayerNorm(input_size, eps=config.layernorm_epsilon)
        merged_hidden_size = input_size * merge_h * merge_w
        self.linear_1 = torch.nn.Linear(merged_hidden_size, merged_hidden_size, bias=True)
        self.activation = torch.nn.GELU()
        self.linear_2 = torch.nn.Linear(merged_hidden_size, config.hidden_size, bias=True)

    def forward(self, hidden_states):
        # hidden_states: [seq, batch, hidden]
        seq_length, batch_size, hidden_size = hidden_states.shape
        expected_seq = self.patch_grid_h * self.patch_grid_w
        assert (
            seq_length == expected_seq
        ), f"patchmerger projector expects {expected_seq} tokens, got {seq_length}"

        merge_h, merge_w = self.merge_kernel_size
        merged_grid_h = self.patch_grid_h // merge_h
        merged_grid_w = self.patch_grid_w // merge_w

        hidden_states = hidden_states.permute(1, 0, 2).contiguous()
        hidden_states = hidden_states.view(
            batch_size,
            self.patch_grid_h,
            self.patch_grid_w,
            hidden_size,
        )
        hidden_states = hidden_states.view(
            batch_size,
            merged_grid_h,
            merge_h,
            merged_grid_w,
            merge_w,
            hidden_size,
        )
        hidden_states = hidden_states.permute(0, 1, 3, 2, 4, 5).contiguous()
        hidden_states = hidden_states.view(
            batch_size,
            merged_grid_h * merged_grid_w,
            merge_h * merge_w,
            hidden_size,
        )
        hidden_states = self.pre_norm(hidden_states).view(batch_size, merged_grid_h * merged_grid_w, -1)
        hidden_states = self.linear_2(self.activation(self.linear_1(hidden_states)))
        hidden_states = hidden_states.permute(1, 0, 2).contiguous()
        return make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)


class MultimodalProjector(MegatronModule):
    """
    MultimodalProjector will take the encoded input with input_size hidden state and project
    it into the hidden size of the language model for multimodal training. When projector is
    type affine linear_fc1 from submodules is used.

    Args:
        transformer_config (TransformerConfig): Transformer config
        submodules (MLPSubmodules): Specifies MLP submodules for mlp type projector
        projector_type (str): Projector type
        input_size (int): Input size from feature encoder
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MLPSubmodules,
        projector_type: str,
        input_size: int,
    ):
        super().__init__(config=config)
        self.projector_type = projector_type

        if self.projector_type == "patchmerger":
            self.encoder = PatchMergerProjector(config=config, input_size=input_size)
        else:
            assert submodules is not None, "MLPSubmodules must be provided"

        if self.projector_type == "mlp":
            self.encoder = MLP(config=config, submodules=submodules, input_size=input_size)
        elif self.projector_type == "affine":
            self.encoder = build_module(
                submodules.linear_fc1,
                input_size,
                config.hidden_size,
                config=config,
                init_method=config.init_method,
                gather_output=True,
                bias=config.add_bias_linear,
                skip_bias_add=True,
                is_expert=False,
                tp_comm_buffer_name=None,
            )
        elif self.projector_type == "patchmerger":
            pass
        else:
            raise Exception(f"Unsupported multimodal projection type {self.projector_type}")

    def forward(self, hidden_states):
        """Run multimodal projector.

        Args:
            hidden_states (torch.Tensor): Input.

        Returns:
            torch.Tensor: The projected output.
        """
        # Run encoder.
        encoder_output = self.encoder(hidden_states)
        encoder_output_bias = None
        if isinstance(encoder_output, tuple):
            encoder_output, encoder_output_bias = encoder_output

        if encoder_output_bias is not None:
            encoder_output = encoder_output + encoder_output_bias

        if self.projector_type != "patchmerger":
            # the encoder produces "viewed" tensor. This will result in schedule.py's
            # deallocate_output_tensor() throwing an error, so a viewless tensor is
            # created to prevent this.
            encoder_output = make_viewless_tensor(
                inp=encoder_output, requires_grad=True, keep_graph=True
            )

        return encoder_output
