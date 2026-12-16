"""Model-agnostic VLM wrapper interface.

The diagnostic pipeline needs exactly two operations from a VLM:

* ``generate(image, prompt)`` - greedy decoding, returns the response text and
  the probability of every generated token;
* ``compute_answer_logits(image, prompt, target)`` - teacher forcing of a given
  ``target`` text after the prompt, returns the next-token logits at every
  target position (``[len(target_tokens), vocab]``) and the probability of each
  target token.

:class:`BaseVLMWrapper` implements both on top of three small model-specific
hooks, so adding a model usually means writing ``__init__`` (load model and
processor), ``prompt_inputs`` (build the chat prompt and processor inputs) and
``forward_kwargs`` (the vision inputs to pass to ``model.forward``). Wrappers
may also override ``generate`` / ``compute_answer_logits`` entirely.

The behaviour (prompt formats, greedy decoding, ``max_new_tokens=256``, no
system prompt, dtype handling) is identical to the wrappers used for the paper.
"""

from __future__ import annotations

import gc
import math
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _geometric_mean_first10(token_probs: List[float], default: float) -> float:
    if not token_probs:
        return default
    head = token_probs[: min(10, len(token_probs))]
    return math.exp(sum(math.log(p + 1e-10) for p in head) / len(head))


class BaseVLMWrapper(ABC):
    """Base class for all VLM wrappers.

    Subclasses must set ``self.model`` and ``self.processor`` in ``__init__`` and
    implement :meth:`prompt_inputs` and :meth:`forward_kwargs`.
    """

    #: If True, logits are cast to float32 before softmax / storage. The Qwen-VL
    #: wrappers of the paper kept the model dtype, so they set this to False.
    upcast_logits: bool = True
    #: Use ``torch.inference_mode`` instead of ``torch.no_grad`` (Molmo2).
    use_inference_mode: bool = False

    model = None
    processor = None

    # ----------------------------------------------------------------- hooks
    @abstractmethod
    def prompt_inputs(self, image: Image.Image, prompt: str) -> Dict:
        """Processor outputs for (image, prompt) with the generation prompt appended,
        already moved to ``self.model.device`` (and cast where needed)."""

    @abstractmethod
    def forward_kwargs(self, inputs: Dict, target_len: int) -> Dict:
        """Extra keyword arguments (vision inputs) for ``self.model(input_ids=..., ...)``
        when ``target_len`` target tokens are appended to the prompt."""

    def generate_kwargs(self) -> Dict:
        """Extra keyword arguments for ``self.model.generate``."""
        return {}

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def decode(self, token_ids) -> str:
        return self.processor.decode(token_ids, skip_special_tokens=True)

    def _grad_ctx(self):
        return torch.inference_mode() if self.use_inference_mode else torch.no_grad()

    # ------------------------------------------------------------- interface
    def generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 256
                 ) -> Tuple[str, List[float], float]:
        """Greedy generation.

        Returns ``(response, token_probs, confidence)``; ``confidence`` is the
        geometric mean probability of the first 10 generated tokens.
        """
        inputs = self.prompt_inputs(image, prompt)
        with self._grad_ctx():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                **self.generate_kwargs(),
            )
        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs.sequences[0][input_len:]
        response = self.decode(generated_ids).strip()

        token_probs = []
        if outputs.scores:
            for i in range(len(generated_ids)):
                if i < len(outputs.scores):
                    probs = F.softmax(outputs.scores[i][0], dim=-1)
                    token_probs.append(probs[generated_ids[i].item()].item())
        return response, token_probs, _geometric_mean_first10(token_probs, default=0.5)

    def compute_answer_logits(self, image: Image.Image, prompt: str, target_answer: str
                              ) -> Tuple[torch.Tensor, List[float]]:
        """Teacher forcing of ``target_answer``.

        Returns ``(logits [target_len, vocab] on CPU, token_probs)`` where row ``i``
        holds the logits that predict target token ``i``.
        """
        inputs = self.prompt_inputs(image, prompt)
        target_ids = self.tokenizer.encode(target_answer, add_special_tokens=False,
                                           return_tensors="pt").to(self.model.device)
        full_ids = torch.cat([inputs["input_ids"], target_ids], dim=1)
        prompt_len = inputs["input_ids"].shape[1]
        target_len = target_ids.shape[1]
        with self._grad_ctx():
            outputs = self.model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids),
                                 **self.forward_kwargs(inputs, target_len))

        logits_list, token_probs = [], []
        for i in range(target_len):
            idx = prompt_len + i - 1
            if 0 <= idx < outputs.logits.shape[1]:
                row = outputs.logits[0, idx, :]
                if self.upcast_logits:
                    row = row.float()
                logits_list.append(row.cpu())
                probs = F.softmax(row, dim=-1)
                token_probs.append(probs[target_ids[0, i].item()].item())
        if logits_list:
            logits = torch.stack(logits_list, dim=0)
        else:
            logits = torch.empty(0, self.model.config.vocab_size)
        return logits, token_probs

    def compute_answer_probability(self, image: Image.Image, prompt: str, target_answer: str
                                   ) -> Tuple[List[float], float]:
        """Teacher-forced token probabilities of ``target_answer`` and their
        first-10-token geometric mean."""
        _, token_probs = self.compute_answer_logits(image, prompt, target_answer)
        return token_probs, _geometric_mean_first10(token_probs, default=0.0)

    def unload(self):
        for attr in ("model", "processor"):
            if hasattr(self, attr):
                try:
                    delattr(self, attr)
                except AttributeError:
                    pass
        clear_gpu_memory()


def to_device(inputs: Dict, device, float_dtype=None) -> Dict:
    """Move every tensor in ``inputs`` to ``device``; optionally cast float32 tensors."""
    out = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            if float_dtype is not None and getattr(v, "dtype", None) == torch.float32:
                v = v.to(device=device, dtype=float_dtype)
            else:
                v = v.to(device)
        out[k] = v
    return out
