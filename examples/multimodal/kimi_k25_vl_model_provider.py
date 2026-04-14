# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from copy import deepcopy

from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.multimodal.kimi_k25_vl_model import KimiK25VLModel
from megatron.core.transformer.spec_utils import import_module
from megatron.training import get_args, get_tokenizer, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml


KIMI_MEDIA_PLACEHOLDER_TOKEN = "<|media_pad|>"


def _get_language_layer_spec(args, language_config):
    use_te = args.transformer_impl == "transformer_engine"

    if args.spec is not None:
        return import_module(args.spec)

    if args.num_experts:
        return get_gpt_decoder_block_spec(language_config, use_transformer_engine=use_te)

    if use_te:
        return get_gpt_layer_with_transformer_engine_spec(
            args.num_experts,
            args.moe_grouped_gemm,
            args.qk_layernorm,
            args.multi_latent_attention,
            args.moe_use_legacy_grouped_gemm,
            qk_l2_norm=args.qk_l2_norm,
            use_kitchen=getattr(language_config, "use_kitchen", False),
        )

    return get_gpt_layer_local_spec(
        args.num_experts,
        args.moe_grouped_gemm,
        args.qk_layernorm,
        args.multi_latent_attention,
        args.moe_use_legacy_grouped_gemm,
        normalization=args.normalization,
        use_kitchen=getattr(language_config, "use_kitchen", False),
    )


def _build_language_config(args):
    if args.yaml_cfg is not None:
        language_config = core_transformer_config_from_yaml(args, "language_model")
    else:
        language_config = core_transformer_config_from_args(args)

    language_config.language_model_type = args.language_model_type
    language_config.calculate_per_token_loss = True
    return language_config


def _build_moonvit_config(base_config, args):
    vision_config = deepcopy(base_config)
    vision_config.vision_model_type = "moonvit"
    vision_config.num_layers = args.kimi_vision_num_layers
    vision_config.num_attention_heads = args.kimi_vision_num_attention_heads
    vision_config.num_query_groups = args.kimi_vision_num_attention_heads
    vision_config.hidden_size = args.kimi_vision_hidden_size
    vision_config.ffn_hidden_size = args.kimi_vision_ffn_hidden_size
    vision_config.hidden_dropout = 0.0
    vision_config.attention_dropout = 0.0
    vision_config.init_pos_emb_height = args.kimi_vision_init_pos_emb_height
    vision_config.init_pos_emb_width = args.kimi_vision_init_pos_emb_width
    vision_config.init_pos_emb_time = args.kimi_vision_init_pos_emb_time
    vision_config.pos_emb_type = "divided_fixed"
    vision_config.add_bias_linear = True
    vision_config.add_qkv_bias = True
    vision_config.gated_linear_unit = False
    vision_config.bias_activation_fusion = False
    vision_config.bias_dropout_fusion = False
    vision_config.layernorm_zero_centered_gamma = False
    vision_config.layernorm_epsilon = 1e-6
    vision_config.normalization = "LayerNorm"
    vision_config.apply_rope_fusion = False
    vision_config.merge_kernel_size = (
        args.kimi_vision_merge_kernel_size,
        args.kimi_vision_merge_kernel_size,
    )
    vision_config.vision_attn_implementation = (
        "flash_attention_2" if args.use_flash_attn else "sdpa"
    )
    vision_config.sequence_parallel = False
    vision_config.context_parallel_size = 1
    vision_config.tp_comm_overlap = False
    vision_config.pipeline_model_parallel_size = max(1, args.encoder_pipeline_model_parallel_size)
    vision_config.first_pipeline_num_layers = None
    vision_config.last_pipeline_num_layers = None
    return vision_config


def _build_patchmerger_config(base_config, args, language_hidden_size):
    projection_config = deepcopy(base_config)
    projection_config.hidden_size = language_hidden_size
    projection_config.vision_patch_grid_h = args.img_h // args.patch_dim
    projection_config.vision_patch_grid_w = args.img_w // args.patch_dim
    projection_config.mm_patch_merge_size = (
        args.kimi_vision_merge_kernel_size,
        args.kimi_vision_merge_kernel_size,
    )
    projection_config.layernorm_epsilon = 1e-5
    projection_config.sequence_parallel = False
    projection_config.context_parallel_size = 1
    projection_config.tp_comm_overlap = False
    projection_config.pipeline_model_parallel_size = max(1, args.encoder_pipeline_model_parallel_size)
    return projection_config


def get_num_kimi_image_tokens(args):
    patch_grid_h = args.img_h // args.patch_dim
    patch_grid_w = args.img_w // args.patch_dim
    merge = args.kimi_vision_merge_kernel_size
    return (patch_grid_h // merge) * (patch_grid_w // merge)


def model_provider(
    pre_process=True,
    post_process=True,
    add_encoder=True,
    add_decoder=True,
    parallel_output=True,
):
    args = get_args()
    print_rank_0("building Kimi-K2.5-VL model ...")

    language_config = _build_language_config(args)
    language_layer_spec = _get_language_layer_spec(args, language_config)

    num_image_tokens = get_num_kimi_image_tokens(args)
    min_decoder_seq_length = args.seq_length - 1 + num_image_tokens
    assert (
        args.decoder_seq_length is not None
    ), "Please provide --decoder-seq-length for the expanded multimodal sequence."
    assert args.decoder_seq_length >= min_decoder_seq_length, (
        f"decoder_seq_length={args.decoder_seq_length} is too small for seq_length={args.seq_length} "
        f"and {num_image_tokens} image tokens"
    )
    if args.decoder_seq_length > args.max_position_embeddings:
        args.max_position_embeddings = args.decoder_seq_length

    base_config = deepcopy(language_config)
    vision_config = _build_moonvit_config(base_config, args)
    projection_config = _build_patchmerger_config(base_config, args, language_config.hidden_size)

    tokenizer = get_tokenizer()
    image_token = getattr(args, "kimi_media_placeholder_token", KIMI_MEDIA_PLACEHOLDER_TOKEN)
    image_token_index = tokenizer.convert_tokens_to_ids(image_token)
    assert image_token_index is not None, (
        f"{image_token} must be present in the tokenizer. "
        "Use --special-tokens to add it when building the tokenizer."
    )

    model = KimiK25VLModel(
        language_transformer_config=language_config,
        language_transformer_layer_spec=language_layer_spec,
        language_vocab_size=args.padded_vocab_size,
        language_max_sequence_length=args.decoder_seq_length,
        vision_transformer_config=vision_config,
        vision_transformer_layer_spec=None,
        drop_vision_class_token=False,
        vision_projection_config=projection_config,
        vision_projection_layer_spec=None,
        vision_projection_type="patchmerger",
        allow_missing_vision_projection_checkpoint=False,
        parallel_output=parallel_output,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        language_position_embedding_type=args.position_embedding_type,
        language_rotary_percent=args.rotary_percent,
        pre_process=pre_process,
        post_process=post_process,
        add_encoder=add_encoder,
        add_decoder=add_decoder,
        img_h=args.img_h,
        img_w=args.img_w,
        patch_dim=args.patch_dim,
        language_rotary_base=args.rotary_base,
        language_rope_scaling=args.use_rope_scaling,
        hybrid_attention_ratio=args.hybrid_attention_ratio,
        hybrid_mlp_ratio=args.hybrid_mlp_ratio,
        hybrid_override_pattern=args.hybrid_override_pattern,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        image_token_index=image_token_index,
        pixel_shuffle=False,
        tile_tags=None,
        max_num_tiles=1,
        tokenizer_type=args.tokenizer_prompt_format,
    )

    model.freeze(
        freeze_language_model=args.freeze_LM,
        freeze_vision_model=args.freeze_ViT,
        freeze_vision_projection=False,
    )
    return model
