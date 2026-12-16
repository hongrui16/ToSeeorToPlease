"""The four evaluation conditions: full, blind, noise, conflict.

Ported from the original experiment code. Image sizes, pixel values and seeds
are identical to the runs that produced ``results/*.json``:

* **blind**: a pure black RGB image of the same size as the original image.
* **noise**: uniform random RGB pixels (``np.random.RandomState(seed).randint(0, 256)``)
  of the same size as the original image, with ``seed = 42 + index`` where
  ``index`` is the sample's position in the 1,000-item evaluation set.
  Note: the paper text describes this stimulus as Gaussian N(128, 50^2); the
  code that produced the released results draws *uniform* pixels, and this
  module reproduces the code.
* **conflict**: the image of another evaluation sample whose object tags do not
  overlap with the question/answer text (rule below). The original runs drew
  the partner with Python's unseeded global ``random`` module, so partners
  differ between models in ``results/``. This repository fixes one partner per
  sample in ``data/eval_set.jsonl`` (``conflict_global_id``), drawn with the
  same rule and a per-sample seed. The conflict condition is not used by the
  taxonomy.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

NOISE_SEED_OFFSET = 42
CONFLICT_MAX_ATTEMPTS = 50


def make_blind_image(size: Tuple[int, int]) -> Image.Image:
    """Pure black RGB image of ``size`` = (width, height)."""
    return Image.new("RGB", size, (0, 0, 0))


def make_noise_image(size: Tuple[int, int], seed: int = NOISE_SEED_OFFSET) -> Image.Image:
    """Uniform random-pixel RGB image of ``size`` = (width, height), fixed seed."""
    rng = np.random.RandomState(seed)
    noise_array = rng.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(noise_array, "RGB")


def noise_seed_for_index(index: int) -> int:
    """Seed used for the noise image of the sample at position ``index`` of the eval set."""
    return NOISE_SEED_OFFSET + int(index)


def _has_overlap(objects: Sequence[str], qa_text: str) -> bool:
    """True if any object tag (or any word of a multi-word tag) occurs in ``qa_text``."""
    for obj in objects:
        obj_lower = obj.lower()
        if obj_lower in qa_text:
            return True
        for word in obj_lower.split():
            if word in qa_text:
                return True
    return False


def select_conflict_partner(
    sample: Dict,
    pool: List[Dict],
    rng: Optional[random.Random] = None,
    max_attempts: int = CONFLICT_MAX_ATTEMPTS,
) -> Optional[Dict]:
    """Pick a conflict partner for ``sample`` from ``pool`` (original selection rule).

    Up to ``max_attempts`` random draws; a candidate is rejected if it is the same
    sample, shows the same image, or if any of its object tags overlaps with the
    lower-cased "question answer" text of ``sample``. Returns ``None`` when no
    candidate is accepted; the caller then falls back to a black image (as in the
    original code).

    ``sample``/``pool`` items need the keys ``sample_id`` (original id),
    ``image_id``, ``question``, ``answer`` and ``objects``.
    """
    rng = rng or random.Random()
    qa_text = f"{sample.get('question', '')} {sample.get('answer', '')}".lower()
    current_id = sample["sample_id"]
    current_image_id = sample.get("image_id", current_id)
    for _ in range(max_attempts):
        cand = pool[rng.randint(0, len(pool) - 1)]
        if cand["sample_id"] == current_id:
            continue
        if cand.get("image_id", cand["sample_id"]) == current_image_id:
            continue
        if _has_overlap(cand.get("objects", []), qa_text):
            continue
        return cand
    return None


def conflict_rng(global_id: str, seed: int = 0) -> random.Random:
    """Deterministic per-sample RNG used to fix the conflict partners in eval_set.jsonl."""
    return random.Random(f"vse-conflict-{seed}-{global_id}")
