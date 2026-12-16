"""LLaVA-NeXT, Phi-3.5-Vision, Pixtral and Molmo2 wrappers."""

from __future__ import annotations

from typing import Dict

import torch
from PIL import Image

from .base import BaseVLMWrapper, to_device


class LLaVANeXTWrapper(BaseVLMWrapper):
    """LLaVA-NeXT (LLaVA-1.6, Vicuna-7B). Uses the plain "USER: <image>\\n... ASSISTANT:" prompt."""

    def __init__(self, model_path: str = "llava-hf/llava-v1.6-vicuna-7b-hf", load_in_4bit: bool = False):
        from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
        self.processor = LlavaNextProcessor.from_pretrained(model_path)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()

    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        text_prompt = f"USER: <image>\n{prompt} ASSISTANT:"
        return dict(self.processor(text=text_prompt, images=image, return_tensors="pt").to(self.model.device))

    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        return {"pixel_values": inputs.get("pixel_values"), "image_sizes": inputs.get("image_sizes")}


class Phi35VisionWrapper(BaseVLMWrapper):
    """Phi-3.5-Vision-Instruct (remote code, eager attention, KV cache disabled)."""

    def __init__(self, model_path: str = "microsoft/Phi-3.5-vision-instruct", load_in_4bit: bool = False):
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
            _attn_implementation="eager")
        self.model.eval()

    def decode(self, token_ids) -> str:
        return self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)

    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        messages = [{"role": "user", "content": f"<|image_1|>\n{prompt}"}]
        text_prompt = self.processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        return dict(self.processor(text_prompt, [image], return_tensors="pt").to(self.model.device))

    def generate_kwargs(self) -> Dict:
        # use_cache=False avoids a cache incompatibility of the remote code
        return {"use_cache": False, "eos_token_id": self.processor.tokenizer.eos_token_id}

    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        return {"pixel_values": inputs.get("pixel_values"), "image_sizes": inputs.get("image_sizes"),
                "use_cache": False}


class PixtralWrapper(BaseVLMWrapper):
    """Pixtral-12B (``mistral-community/pixtral-12b``, Llava architecture, bf16)."""

    def __init__(self, model_path: str = "mistral-community/pixtral-12b", load_in_4bit: bool = False):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_path)
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()

    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text_prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(text=[text_prompt], images=[image], return_tensors="pt", padding=True)
        return to_device(inputs, self.model.device, float_dtype=torch.bfloat16)

    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        return {"pixel_values": inputs.get("pixel_values")}


class Molmo2Wrapper(BaseVLMWrapper):
    """Molmo2-4B (remote code). Text precedes the image in the user turn."""

    use_inference_mode = True

    def __init__(self, model_path: str = "allenai/Molmo2-4B", load_in_4bit: bool = False):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True,
                                                       dtype="auto", device_map="auto")
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, trust_remote_code=True,
                                                                 dtype="auto", device_map="auto")
        self.model.eval()

    def decode(self, token_ids) -> str:
        return self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)

    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                 {"type": "image", "image": image}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True)
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        token_type_ids = None
        if "token_type_ids" in inputs:
            pad = torch.zeros(1, target_len, dtype=inputs["token_type_ids"].dtype, device=self.model.device)
            token_type_ids = torch.cat([inputs["token_type_ids"], pad], dim=1)
        return {"token_type_ids": token_type_ids,
                "pixel_values": inputs.get("pixel_values"),
                "image_token_pooling": inputs.get("image_token_pooling"),
                "image_grids": inputs.get("image_grids"),
                "image_num_crops": inputs.get("image_num_crops")}
