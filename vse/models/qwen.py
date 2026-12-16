"""Qwen2.5-VL and Qwen3-VL (dense and MoE) wrappers."""

from __future__ import annotations

from typing import Dict

import torch
from PIL import Image

from .base import BaseVLMWrapper, to_device


def _bnb_4bit(compute_dtype):
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
                              bnb_4bit_quant_type="nf4")


class Qwen25VLWrapper(BaseVLMWrapper):
    """Qwen2.5-VL (fp16; NF4 4-bit for the 72B model in the paper)."""

    upcast_logits = False  # the paper's Qwen runs kept fp16/bf16 logits

    def __init__(self, model_path: str, load_in_4bit: bool = False):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_path)
        if load_in_4bit:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, quantization_config=_bnb_4bit(torch.float16), device_map="auto")
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="auto")
        self.model.eval()

    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
        return to_device(inputs, self.model.device)

    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        return {"pixel_values": inputs.get("pixel_values"),
                "image_grid_thw": inputs.get("image_grid_thw")}


class Qwen3VLWrapper(Qwen25VLWrapper):
    """Qwen3-VL dense (bf16). Same processor I/O as Qwen2.5-VL."""

    def __init__(self, model_path: str, load_in_4bit: bool = False):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_path)
        if load_in_4bit:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, quantization_config=_bnb_4bit(torch.bfloat16), device_map="auto")
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map="auto")
        self.model.eval()


class Qwen3VLMoeWrapper(Qwen25VLWrapper):
    """Qwen3-VL MoE (e.g. Qwen3-VL-235B-A22B). Not part of the paper's cohort."""

    def __init__(self, model_path: str, load_in_4bit: bool = True):
        from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration
        # bitsandbytes 4-bit loading of the MoE checkpoint stages bf16 shards on GPU 0;
        # cap GPU 0 so that most layers are placed on the other GPUs.
        n_gpus = torch.cuda.device_count()
        if n_gpus >= 4:
            max_memory = {0: "15GiB", **{i: "55GiB" for i in range(1, n_gpus)}}
        else:
            max_memory = {i: "75GiB" for i in range(n_gpus)}
        max_memory["cpu"] = "300GiB"
        self.processor = AutoProcessor.from_pretrained(model_path)
        if load_in_4bit:
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path, quantization_config=_bnb_4bit(torch.bfloat16), device_map="auto",
                max_memory=max_memory)
        else:
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path, dtype="auto", device_map="auto", max_memory=max_memory)
        self.model.eval()
