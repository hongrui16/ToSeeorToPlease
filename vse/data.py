"""Evaluation set: 1,000 VQA items from GQA, VQAv2, A-OKVQA and POPE.

``data/eval_set.jsonl`` holds one JSON object per line:

``global_id``       stable id ``g_000000`` ... ``g_000999`` (key used in results/)
``index``           position in the set (also defines the noise-image seed, 42 + index)
``dataset``         gqa | vqav2 | aokvqa | pope
``task``            spatial | counting | complex | hallucination
``sample_id``       the source dataset's question id as stored in results/ (``sample_id``);
                    not unique for GQA (some GQA rows share an id)
``image_id``        image key used in the image file name
``image_file``      file name inside the image folder (``<dataset>_<image_id>.jpg``)
``question``        question text, sent to the model verbatim (no extra instruction)
``answer``          ground-truth short answer
``objects``         object tags of the image (used by the conflict-partner rule)
``source``          how to locate the item in its Hugging Face source dataset
``conflict_global_id``  fixed conflict partner (see :mod:`vse.conditions`)

Images are not distributed in this repository; build them with
``python scripts/prepare_images.py`` (see ``data/README.md``).
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EVAL_SET = os.path.join(REPO_ROOT, "data", "eval_set.jsonl")
DEFAULT_IMAGE_ROOT = os.path.join(REPO_ROOT, "data", "images")


def load_eval_set(path: str = DEFAULT_EVAL_SET) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def image_path(item: Dict, image_root: Optional[str] = None) -> str:
    return os.path.join(image_root or os.environ.get("VSE_IMAGE_ROOT", DEFAULT_IMAGE_ROOT),
                        item["image_file"])


def load_image(item: Dict, image_root: Optional[str] = None) -> Image.Image:
    p = image_path(item, image_root)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found. Run `python scripts/prepare_images.py` "
                                f"or pass --image-root / set VSE_IMAGE_ROOT.")
    return Image.open(p).convert("RGB")


def select(items: List[Dict], n: Optional[int] = None, datasets: Optional[List[str]] = None,
           start: int = 0, end: Optional[int] = None) -> List[Dict]:
    """Subset by index range, dataset, and/or first ``n`` items (order preserved)."""
    out = [it for it in items if start <= it["index"] < (end if end is not None else 10 ** 9)]
    if datasets:
        out = [it for it in out if it["dataset"] in datasets]
    return out[:n] if n else out
