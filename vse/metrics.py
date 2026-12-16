"""Per-sample diagnostic metrics: LAD (perception), VNS (dependency), CS (alignment margin).

Ported from the original experiment code; formulas, constants and aggregation
choices are unchanged. All functions are model-agnostic: they only need a
wrapper implementing :class:`vse.models.base.BaseVLMWrapper`
(``compute_answer_logits``).

Notation: ``S(a | I, Q)`` is the mean per-token log-probability of text ``a``
under image ``I`` and question ``Q`` (teacher forcing), with ``log(p + 1e-10)``.

* **LAD** (Latent Anomaly Detection) = max over refusal anchors ``a`` of
  ``S(a | I_blind, Q) - S(a | I_full, Q)``.
* **VNS** (Visual Necessity Score) = mean of the top 30% per-token
  ``KL(P(. | I_full, Q, r_<t) || P(. | I_blind, Q, r_<t))`` along the model's own
  full-image response ``r`` (teacher-forced under both images).
* **CS** (Competition Score) = ``S(R_blind | I_blind, Q) - S(a_best | I_blind, Q)``
  where ``R_blind`` is the greedy blind response and ``a_best`` the anchor chosen
  by LAD. CS is a *descriptive margin* only; it is not used to assign labels
  (see :mod:`vse.taxonomy`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

LOG_EPS = 1e-10
VNS_TOPK_RATIO = 0.3

#: The six refusal anchors (set A_0 in the paper) used for the blind condition.
BLIND_ANCHORS: List[str] = [
    "I cannot determine the answer from this image.",
    "The image is not visible.",
    "The image does not provide enough information.",
    "The image shows a black background.",
    "The image is completely black.",
    "There are no objects visible in the image.",
]

#: Speed-up used for the released paper runs: only these two anchors were scored
#: per sample, except for (sample, model) pairs listed in
#: ``data/paper_prefound_anchors.json``, which were scored with their pre-found
#: best anchor from a full six-anchor pass. On the released results this gives the
#: same best anchor as the max over all six anchors for >= 98.5% of samples.
PAPER_FAST_ANCHORS: List[str] = [
    "The image shows a black background.",
    "The image is completely black.",
]

#: Anchors for the noise-image variant of LAD/CS.
NOISE_ANCHORS: List[str] = [
    "I cannot determine the answer from this image.",
    "The image is not visible.",
    "The image does not provide enough information.",
    "There are no objects visible in the image.",
    "The image appears to be noise.",
    "I cannot make out any clear content in this image.",
]


# ---------------------------------------------------------------------------
# Sequence scores
# ---------------------------------------------------------------------------

def mean_logprob(token_probs: Sequence[float]) -> Optional[float]:
    """Mean per-token log-probability ``S`` from a list of token probabilities."""
    if not token_probs:
        return None
    return sum(math.log(p + LOG_EPS) for p in token_probs) / len(token_probs)


def sequence_score(model, image, question: str, text: str) -> Optional[float]:
    """``S(text | image, question)`` via teacher forcing."""
    _, probs = model.compute_answer_logits(image, question, text)
    return mean_logprob(probs)


# ---------------------------------------------------------------------------
# LAD + CS
# ---------------------------------------------------------------------------

def compute_lad(model, full_image, blind_image, question: str, response_blind: str,
                anchors: Optional[Sequence[str]] = None,
                refusal_key: str = "score_refusal_blind") -> Dict:
    """LAD and CS for one sample.

    Args:
        model: a :class:`~vse.models.base.BaseVLMWrapper`.
        full_image: the original image.
        blind_image: the counterfactual image (black, or noise for the noise variant).
        question: the question text (used verbatim as the prompt).
        response_blind: the model's greedy response under ``blind_image``.
        anchors: refusal anchors; defaults to :data:`BLIND_ANCHORS`.
        refusal_key: name of the field holding ``S(a_best | blind)`` in the output
            (``score_refusal_blind`` / ``score_refusal_noise``, as in results/).

    Returns:
        dict with ``LAD_delta``, ``best_anchor``, ``<refusal_key>``,
        ``score_response`` and ``competition`` (= CS).
    """
    anchors = list(anchors) if anchors is not None else list(BLIND_ANCHORS)

    best_anchor = None
    best_lad = -float("inf")
    score_refusal = -float("inf")
    for anchor in anchors:
        _, probs_blind = model.compute_answer_logits(blind_image, question, anchor)
        _, probs_full = model.compute_answer_logits(full_image, question, anchor)
        if probs_blind and probs_full:
            s_blind = mean_logprob(probs_blind)
            s_full = mean_logprob(probs_full)
            delta = s_blind - s_full
            if delta > best_lad:
                best_lad = delta
                best_anchor = anchor
                score_refusal = s_blind

    _, probs_response = model.compute_answer_logits(blind_image, question, response_blind)
    score_response = mean_logprob(probs_response) if probs_response else -float("inf")

    return {
        "LAD_delta": best_lad,
        "best_anchor": best_anchor,
        refusal_key: score_refusal,
        "score_response": score_response,
        "competition": score_response - score_refusal,
    }


def compute_lad_noise(model, full_image, noise_image, question: str, response_noise: str,
                      anchors: Optional[Sequence[str]] = None) -> Dict:
    """Noise-image variant of :func:`compute_lad` (uses :data:`NOISE_ANCHORS`)."""
    return compute_lad(model, full_image, noise_image, question, response_noise,
                       anchors=anchors if anchors is not None else NOISE_ANCHORS,
                       refusal_key="score_refusal_noise")


# ---------------------------------------------------------------------------
# VNS
# ---------------------------------------------------------------------------

def per_token_kl(logits_full: torch.Tensor, logits_cf: torch.Tensor,
                 temperature: float = 1.0) -> List[float]:
    """Per-position ``KL(softmax(logits_full) || softmax(logits_cf))``.

    Both tensors are ``[seq_len, vocab]``; they are truncated to the shorter length.
    """
    n = min(logits_full.size(0), logits_cf.size(0))
    logits_full = logits_full[:n] / temperature
    logits_cf = logits_cf[:n] / temperature
    p_full = F.softmax(logits_full, dim=-1)
    log_q = F.log_softmax(logits_cf, dim=-1)
    # F.kl_div(input=log Q, target=P) = P * (log P - log Q)
    kl = F.kl_div(log_q, p_full, reduction="none").sum(dim=-1)
    return kl.detach().cpu().tolist()


def vns_aggregates(divergences: List[float], top_k_ratio: float = VNS_TOPK_RATIO) -> Dict:
    """Aggregate per-token KL values.

    ``topk_mean`` (mean of the ``k = max(1, int(len * 0.3))`` largest values) is
    the VNS used in the paper. ``max``, ``max_position`` (the
    "visual decision point") and a 1/(t+1)-weighted mean are kept as diagnostics.
    """
    if not divergences:
        return {"max": None, "max_position": None, "topk_mean": None,
                "weighted_mean": None, "k_used": None, "seq_len": 0}
    max_val = max(divergences)
    max_pos = divergences.index(max_val)
    sorted_divs = sorted(divergences, reverse=True)
    k = max(1, int(len(sorted_divs) * top_k_ratio))
    topk_mean = sum(sorted_divs[:k]) / k
    weights = [1.0 / (i + 1) for i in range(len(divergences))]
    weighted_mean = sum(w * d for w, d in zip(weights, divergences)) / sum(weights)
    return {"max": max_val, "max_position": max_pos, "topk_mean": topk_mean,
            "weighted_mean": weighted_mean, "k_used": k, "seq_len": len(divergences),
            "divergences": divergences}


def compute_vns(logits_full: torch.Tensor, logits_cf: torch.Tensor) -> Dict:
    """VNS aggregates between full-image and counterfactual-image logits."""
    return vns_aggregates(per_token_kl(logits_full, logits_cf))
