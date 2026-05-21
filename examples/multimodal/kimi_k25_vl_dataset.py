# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import json
import os
import random
from functools import partial
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from image_processing import ImageTransform

from megatron.core import parallel_state
from megatron.core.parallel_state import (
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
    get_tensor_model_parallel_rank,
)
from megatron.core.models.multimodal.llava_model import IGNORE_INDEX, IMAGE_TOKEN
from megatron.training import get_args, get_tokenizer


KIMI_MEDIA_PLACEHOLDER_TOKEN = "<|media_pad|>"
KIMI_IMAGE_PROMPT = "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"


def _load_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith(".json"):
            records = json.load(handle)
            if not isinstance(records, list):
                raise ValueError(f"expected a JSON list in {path}")
            return records

        records = []
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"failed to parse {path}:{line_no}") from exc
        return records


class SimpleMultimodalDataset(Dataset):
    """Small JSON/JSONL image-text dataset for initial Kimi-K2.5-VL pretraining."""

    def __init__(
        self,
        path: str,
        image_key: str,
        text_key: str,
        prompt_key: str,
        default_prompt: str,
        image_transform: ImageTransform,
        img_h: int,
        img_w: int,
    ):
        self.path = path
        self.base_dir = os.path.dirname(path)
        self.records = _load_records(path)
        self.image_key = image_key
        self.text_key = text_key
        self.prompt_key = prompt_key
        self.default_prompt = default_prompt.strip()
        self.image_transform = image_transform
        self.img_h = img_h
        self.img_w = img_w

    def __len__(self):
        return len(self.records)

    def _resolve_image_path(self, value: str) -> str:
        if os.path.isabs(value):
            return value
        return os.path.join(self.base_dir, value)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.records[idx]
        image_path = self._resolve_image_path(sample[self.image_key])
        answer = sample.get(self.text_key)
        if answer is None:
            answer = sample.get("answer")
        if answer is None:
            raise KeyError(
                f"sample {idx} in {self.path} is missing '{self.text_key}' and 'answer'"
            )

        prompt = sample.get(self.prompt_key) or self.default_prompt
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.image_transform(image, self.img_h, self.img_w)[0]

        return {
            "image": image_tensor,
            "prompt": prompt.strip(),
            "answer": str(answer).strip(),
        }


def _pad_1d(values: Sequence[int], target_length: int, pad_value: int) -> torch.Tensor:
    tensor = torch.full((target_length,), pad_value, dtype=torch.long)
    values = list(values)[:target_length]
    if values:
        tensor[: len(values)] = torch.tensor(values, dtype=torch.long)
    return tensor


def simple_mm_collate_fn(
    batch: Sequence[Dict[str, Any]],
    tokenizer,
    seq_length: int,
    media_placeholder_token: str = KIMI_MEDIA_PLACEHOLDER_TOKEN,
) -> Dict[str, torch.Tensor]:
    pad_token = tokenizer.pad if getattr(tokenizer, "pad", None) is not None else tokenizer.eod
    eos_token = tokenizer.eod if getattr(tokenizer, "eod", None) is not None else pad_token
    image_token_id = tokenizer.convert_tokens_to_ids(media_placeholder_token)
    if image_token_id is None:
        raise ValueError(f"{media_placeholder_token} is not present in the tokenizer")

    tokens_batch = []
    labels_batch = []
    loss_masks_batch = []
    position_ids_batch = []
    images_batch = []
    num_tiles_batch = []

    for sample in batch:
        prompt = sample["prompt"].strip()
        if IMAGE_TOKEN in prompt:
            prompt = prompt.replace(IMAGE_TOKEN, KIMI_IMAGE_PROMPT)
        if media_placeholder_token not in prompt:
            prompt = f"{KIMI_IMAGE_PROMPT}\n{prompt}"

        conversation = [
            {"role": "user", "content": f"{prompt}\n"},
            {"role": "assistant", "content": sample["answer"]},
        ]
        input_ids = list(
            tokenizer.tokenize_conversation(
                conversation, return_target=False, add_generation_prompt=False
            )
        )
        prompt_ids = list(
            tokenizer.tokenize_conversation(
                [conversation[0]], return_target=False, add_generation_prompt=True
            )
        )
        full_target = list(input_ids)
        prompt_length = min(len(prompt_ids), len(full_target))
        full_target[:prompt_length] = [IGNORE_INDEX] * prompt_length
        full_ids = list(input_ids)[: seq_length + 1]
        full_target = full_target[: seq_length + 1]
        if len(full_ids) < 2:
            full_ids = full_ids + [eos_token]
            full_target = full_target + [eos_token]

        tokens = full_ids[:-1]
        labels = full_target[1:]
        image_token_count = tokens.count(image_token_id)
        if image_token_count != 1:
            raise ValueError(
                f"expected exactly one {media_placeholder_token} token, got {image_token_count}: "
                f"{conversation}"
            )

        effective_length = min(len(tokens), seq_length)
        loss_mask = torch.zeros(seq_length, dtype=torch.float32)
        for label_idx, label in enumerate(labels[:effective_length]):
            if label not in (IGNORE_INDEX, pad_token):
                loss_mask[label_idx] = 1.0

        tokens_batch.append(_pad_1d(tokens, seq_length, pad_token))
        labels_batch.append(_pad_1d(labels, seq_length, pad_token))
        loss_masks_batch.append(loss_mask)
        position_ids_batch.append(torch.arange(seq_length, dtype=torch.long))
        images_batch.append(sample["image"])
        num_tiles_batch.append(1)

    return {
        "tokens": torch.stack(tokens_batch),
        "labels": torch.stack(labels_batch),
        "loss_mask": torch.stack(loss_masks_batch),
        "position_ids": torch.stack(position_ids_batch),
        "imgs": torch.stack(images_batch).to(torch.float32),
        "num_tiles": torch.tensor(num_tiles_batch, dtype=torch.int32),
    }


def is_first_or_last_stage(pp_size, encoder_pipeline_model_parallel_size):
    if pp_size == 1:
        return True

    pp_rank = get_pipeline_model_parallel_rank()
    if encoder_pipeline_model_parallel_size == 0:
        return pp_rank in (0, pp_size - 1)
    if encoder_pipeline_model_parallel_size == 1:
        return pp_rank in (0, 1, pp_size - 1)
    raise NotImplementedError("encoder-pipeline-model-parallel-size > 1 is not supported")


def is_dataloader_rank(encoder_pipeline_model_parallel_size):
    is_first_tp_rank = get_tensor_model_parallel_rank() == 0
    pp_size = get_pipeline_model_parallel_world_size()
    return is_first_tp_rank and is_first_or_last_stage(pp_size, encoder_pipeline_model_parallel_size)


def _build_dataset(path: Optional[str], image_transform: ImageTransform):
    args = get_args()
    if not path:
        return None
    return SimpleMultimodalDataset(
        path=path,
        image_key=args.simple_mm_image_key,
        text_key=args.simple_mm_text_key,
        prompt_key=args.simple_mm_prompt_key,
        default_prompt=args.simple_mm_default_prompt,
        image_transform=image_transform,
        img_h=args.img_h,
        img_w=args.img_w,
    )


def _seed_worker(worker_id: int):
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _build_dataloader(dataset: Optional[Dataset], shuffle: bool, drop_last: bool):
    if dataset is None:
        return None
    if len(dataset) == 0:
        raise ValueError(f"dataset {type(dataset).__name__} is empty")

    args = get_args()
    tokenizer = get_tokenizer()
    dp_rank = parallel_state.get_data_parallel_rank()
    dp_world_size = parallel_state.get_data_parallel_world_size()
    sampler = DistributedSampler(
        dataset,
        num_replicas=dp_world_size,
        rank=dp_rank,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=args.seed,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed + 1000 * dp_rank)

    dataloader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False,
        worker_init_fn=_seed_worker,
        generator=generator,
        drop_last=drop_last,
        collate_fn=partial(
            simple_mm_collate_fn,
            tokenizer=tokenizer,
            seq_length=args.seq_length,
            media_placeholder_token=getattr(
                args, "kimi_media_placeholder_token", KIMI_MEDIA_PLACEHOLDER_TOKEN
            ),
        ),
    )
    return SimpleExternalDataloader(dataloader, sampler)


class SimpleExternalDataloader:
    """Iterator wrapper for `dataloader_type=external`.

    The Megatron training loop expects external dataloaders to implement `__next__`
    directly, so a plain `torch.utils.data.DataLoader` is insufficient here.
    """

    def __init__(self, dataloader: DataLoader, sampler: DistributedSampler):
        self._dataloader = dataloader
        self._sampler = sampler
        self._epoch = 0
        self._iterator = iter(dataloader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            self._epoch += 1
            self._sampler.set_epoch(self._epoch)
            self._iterator = iter(self._dataloader)
            return next(self._iterator)

    def save_state(self):
        # This initial adapter only tracks epoch rollover for compatibility with
        # Megatron's external-dataloader checkpoint hook.
        return {"epoch": self._epoch}


def train_valid_test_dataloaders_provider(train_val_test_num_samples):
    del train_val_test_num_samples
    args = get_args()

    if not is_dataloader_rank(args.encoder_pipeline_model_parallel_size):
        return None, None, None

    image_transform = ImageTransform(args.img_h, args.vision_model_type)
    train_dataset = _build_dataset(args.simple_mm_train_data, image_transform)
    valid_dataset = _build_dataset(args.simple_mm_valid_data, image_transform)
    test_dataset = _build_dataset(args.simple_mm_test_data, image_transform)

    train_dataloader = _build_dataloader(train_dataset, shuffle=True, drop_last=True)
    valid_dataloader = _build_dataloader(valid_dataset, shuffle=False, drop_last=False)
    test_dataloader = _build_dataloader(test_dataset, shuffle=False, drop_last=False)
    return train_dataloader, valid_dataloader, test_dataloader
