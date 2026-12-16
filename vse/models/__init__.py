"""Model registry: name -> wrapper class + Hugging Face checkpoint.

Registry names are the model keys used in ``results/<name>_results.json``.
Use ``load_model(name, hf_path=...)`` to run a registered wrapper family on a
different checkpoint (e.g. ``qwen2.5-vl`` with ``Qwen/Qwen2.5-VL-3B-Instruct``).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Dict, Optional

from .base import BaseVLMWrapper, clear_gpu_memory


@dataclass(frozen=True)
class ModelSpec:
    wrapper: str               # "module:Class" inside vse.models
    hf_path: str               # default Hugging Face checkpoint
    size: str = ""
    kwargs: Dict = field(default_factory=dict)
    in_paper: bool = True      # part of the paper's evaluation


REGISTRY: Dict[str, ModelSpec] = {
    "qwen2.5-vl": ModelSpec("qwen:Qwen25VLWrapper", "Qwen/Qwen2.5-VL-7B-Instruct", "7B"),
    "qwen2.5-vl-72b": ModelSpec("qwen:Qwen25VLWrapper", "Qwen/Qwen2.5-VL-72B-Instruct", "72B",
                                {"load_in_4bit": True}),
    "qwen3-vl-8b": ModelSpec("qwen:Qwen3VLWrapper", "Qwen/Qwen3-VL-8B-Instruct", "8B"),
    "qwen3-vl-32b": ModelSpec("qwen:Qwen3VLWrapper", "Qwen/Qwen3-VL-32B-Instruct", "32B"),
    "qwen3-vl-235b": ModelSpec("qwen:Qwen3VLMoeWrapper", "Qwen/Qwen3-VL-235B-A22B-Instruct",
                               "235B-A22B", {"load_in_4bit": True}, in_paper=False),
    "llama-3.2-vision": ModelSpec("llama:Llama32VisionWrapper",
                                  "meta-llama/Llama-3.2-11B-Vision-Instruct", "11B"),
    "llama-3.2-90b-vision": ModelSpec("llama:Llama32VisionWrapper",
                                      "unsloth/Llama-3.2-90B-Vision-Instruct-bnb-4bit", "90B",
                                      {"prequantized": True}),
    "llava-next": ModelSpec("others:LLaVANeXTWrapper", "llava-hf/llava-v1.6-vicuna-7b-hf", "7B"),
    "phi-3.5-vision": ModelSpec("others:Phi35VisionWrapper", "microsoft/Phi-3.5-vision-instruct", "4.2B"),
    "pixtral": ModelSpec("others:PixtralWrapper", "mistral-community/pixtral-12b", "12B"),
    "molmo2": ModelSpec("others:Molmo2Wrapper", "allenai/Molmo2-4B", "4B"),
}


def get_wrapper_class(name: str):
    spec = REGISTRY[name]
    module, cls = spec.wrapper.split(":")
    return getattr(importlib.import_module(f"{__name__}.{module}"), cls)


def load_model(name: str, hf_path: Optional[str] = None, **overrides) -> BaseVLMWrapper:
    """Instantiate the wrapper registered under ``name``."""
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(REGISTRY)}")
    spec = REGISTRY[name]
    kwargs = {**spec.kwargs, **overrides}
    return get_wrapper_class(name)(hf_path or spec.hf_path, **kwargs)


__all__ = ["BaseVLMWrapper", "ModelSpec", "REGISTRY", "load_model", "get_wrapper_class",
           "clear_gpu_memory"]
