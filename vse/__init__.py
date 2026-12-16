"""vse: visual-sycophancy diagnostics for vision-language models.

Reference implementation of "To See or To Please: Uncovering Visual Sycophancy
and Split Beliefs in VLMs" (Hong & Quan, arXiv:2603.18373), arXiv v6: the decision
stage uses a three-way judge (acknowledges / absence only / fabricates).

Light-weight modules (no GPU / transformers needed): :mod:`vse.taxonomy`,
:mod:`vse.conditions`, :mod:`vse.data`, :mod:`vse.answer_match`.
:mod:`vse.metrics` needs ``torch``; :mod:`vse.models`, :mod:`vse.pipeline` and
:class:`vse.judge.LLMJudge` need ``transformers`` and a GPU.
"""

__version__ = "1.1.0"

from .taxonomy import CATEGORIES, TAU_LAD, TAU_VNS, classify  # noqa: F401
