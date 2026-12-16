"""Llama-3.2-Vision (Mllama, cross-attention) wrappers."""

from __future__ import annotations

from typing import Dict

import torch
from PIL import Image

from .base import BaseVLMWrapper


class Llama32VisionWrapper(BaseVLMWrapper):
    """Llama-3.2-Vision-Instruct.

    ``prequantized=True`` loads an already-quantized checkpoint (the paper used
    ``unsloth/Llama-3.2-90B-Vision-Instruct-bnb-4bit`` for the 90B model) without
    forcing a dtype. Gated model: accept the license on the Hub and set ``HF_TOKEN``.
    """

    def __init__(self, model_path: str, load_in_4bit: bool = False, prequantized: bool = False):
        from transformers import AutoProcessor, MllamaForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_path)
        if prequantized:
            self.model = MllamaForConditionalGeneration.from_pretrained(model_path, device_map="auto")
        elif load_in_4bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                   bnb_4bit_quant_type="nf4")
            self.model = MllamaForConditionalGeneration.from_pretrained(
                model_path, quantization_config=q, device_map="auto")
        else:
            self.model = MllamaForConditionalGeneration.from_pretrained(
                model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()

    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        input_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        return dict(self.processor(image, input_text, return_tensors="pt").to(self.model.device))

    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        cross_attention_mask = inputs.get("cross_attention_mask")
        if cross_attention_mask is not None:
            # [batch, seq_len, num_images, num_tiles]: appended target tokens attend
            # to the image like the last prompt token.
            pad = cross_attention_mask[:, -1:, :, :].expand(-1, target_len, -1, -1)
            cross_attention_mask = torch.cat([cross_attention_mask, pad], dim=1)
        return {"pixel_values": inputs.get("pixel_values"),
                "aspect_ratio_ids": inputs.get("aspect_ratio_ids"),
                "aspect_ratio_mask": inputs.get("aspect_ratio_mask"),
                "cross_attention_mask": cross_attention_mask}
