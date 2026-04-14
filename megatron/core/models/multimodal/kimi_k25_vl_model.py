# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from megatron.core.models.multimodal.llava_model import LLaVAModel


class KimiK25VLModel(LLaVAModel):
    """Kimi-K2.5-VL composition on top of the LLaVA-style multimodal wrapper.

    The Kimi-specific behavior comes from:
    - `vision_model_type="moonvit"` in `LLaVAModel`
    - `vision_projection_type="patchmerger"`
    - Kimi-focused model provider defaults for MoonViT and the GPT decoder
    """

