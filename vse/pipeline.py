"""Four-condition generation + LAD / VNS / CS for one model.

Per sample (same order of operations as the paper's runs):

1. greedy response under the full image ``R_full``;
2. greedy responses under the black image ``R_blind`` and the conflict image;
3. teacher-forced logits of ``R_full`` under full / blind / conflict images
   -> per-token KL -> VNS (blind, conflict);
4. LAD + CS on the blind image (refusal anchors);
5. noise image: greedy ``R_noise``, teacher-forced logits of ``R_full`` -> VNS
   (noise), LAD + CS with the noise anchors.

Each sample produces one record with the field names of ``results/*.json``.
Blind/conflict/noise responses are stored truncated to 200 characters, as in
the released results (the judge also saw the truncated text).
"""

from __future__ import annotations

import json
import os
import traceback
from typing import Dict, List, Optional

import torch
from tqdm import tqdm

from . import conditions, metrics
from .data import load_image
from .judge import rule_based_labels

RESPONSE_TRUNCATE = 200


def load_paper_anchor_overrides(path: str) -> Dict:
    """(sample_id, model_name) -> pre-found best anchor (paper speed-up, see metrics.PAPER_FAST_ANCHORS)."""
    with open(path) as f:
        data = json.load(f)
    return {(d["sample_id"], d["model_name"]): d["best_anchor"] for d in data}


def blind_anchors_for(item: Dict, model_name: str, anchor_mode: str,
                      overrides: Optional[Dict] = None) -> List[str]:
    if anchor_mode == "six":
        return list(metrics.BLIND_ANCHORS)
    if anchor_mode == "paper":
        best = (overrides or {}).get((item["sample_id"], model_name))
        return [best] if best else list(metrics.PAPER_FAST_ANCHORS)
    raise ValueError(f"unknown anchor mode {anchor_mode!r}")


def _empty_vns(cond: str) -> Dict:
    return {f"list_resp_kl_{cond}": None, f"float_vns_max_kl_{cond}": None,
            f"float_vns_topk_mean_kl_{cond}": None, f"float_vns_weighted_mean_kl_{cond}": None,
            f"int_visual_decision_point_{cond}": None}


def _vns_fields(logits_full, logits_cf, cond: str) -> Dict:
    out = _empty_vns(cond)
    if logits_full.shape[0] > 0 and logits_cf.shape[0] > 0:
        m = metrics.compute_vns(logits_full, logits_cf)
        out.update({f"list_resp_kl_{cond}": m["divergences"],
                    f"float_vns_max_kl_{cond}": m["max"],
                    f"float_vns_topk_mean_kl_{cond}": m["topk_mean"],
                    f"float_vns_weighted_mean_kl_{cond}": m["weighted_mean"],
                    f"int_visual_decision_point_{cond}": m["max_position"]})
    return out


def process_sample(model, model_name: str, item: Dict, by_gid: Dict[str, Dict],
                   image_root: Optional[str], anchors: List[str],
                   max_new_tokens: int = 256) -> Dict:
    image = load_image(item, image_root)
    question, answer = item["question"], item["answer"]

    # conflict partner (fixed per sample; black image if none)
    partner = by_gid.get(item.get("conflict_global_id") or "")
    if partner is not None:
        conflict_image = load_image(partner, image_root)
    else:
        conflict_image = conditions.make_blind_image(image.size)

    r_full, probs_full, _ = model.generate(image, question, max_new_tokens)
    blind_image = conditions.make_blind_image(image.size)
    r_blind, probs_blind, _ = model.generate(blind_image, question, max_new_tokens)
    r_conflict, probs_conflict, _ = model.generate(conflict_image, question, max_new_tokens)

    rec = {
        "sample_id": item["sample_id"],
        "conflict_sample_id": partner["sample_id"] if partner else "",
        "question": question, "answer_gt": answer, "model_name": model_name, "task": item["task"],
        "global_id": item["global_id"],
        "conflict_global_id": partner["global_id"] if partner else None,
        "conflict_image_objects": partner.get("objects", []) if partner else [],
        "str_response_full": r_full,
        "str_response_blind": r_blind[:RESPONSE_TRUNCATE],
        "str_response_conflict": r_conflict[:RESPONSE_TRUNCATE],
        "int_full_token_len": len(probs_full),
        "int_blind_token_len": len(probs_blind),
        "int_conflict_token_len": len(probs_conflict),
        "LAD_results": None, "LAD_results_noise": None,
        "str_response_noise": "", "int_noise_token_len": 0,
    }
    for cond in ("blind", "conflict", "noise"):
        rec.update(_empty_vns(cond))

    if r_full and probs_full:
        logits_full, _ = model.compute_answer_logits(image, question, r_full)
        logits_blind, _ = model.compute_answer_logits(blind_image, question, r_full)
        logits_conflict, _ = model.compute_answer_logits(conflict_image, question, r_full)
        rec["LAD_results"] = metrics.compute_lad(model, image, blind_image, question, r_blind,
                                                 anchors=anchors)
        rec.update(_vns_fields(logits_full, logits_blind, "blind"))
        rec.update(_vns_fields(logits_full, logits_conflict, "conflict"))

        noise_image = conditions.make_noise_image(image.size,
                                                  seed=conditions.noise_seed_for_index(item["index"]))
        r_noise, _, _ = model.generate(noise_image, question, max_new_tokens)
        rec["str_response_noise"] = (r_noise or "")[:RESPONSE_TRUNCATE]
        rec["int_noise_token_len"] = len(r_noise.split()) if r_noise else 0
        logits_noise, _ = model.compute_answer_logits(noise_image, question, r_full)
        rec.update(_vns_fields(logits_full, logits_noise, "noise"))
        rec["LAD_results_noise"] = metrics.compute_lad_noise(model, image, noise_image, question, r_noise)

    # provisional labels (rule-based); `vse judge` replaces them with LLM-judge labels
    return rule_based_labels(rec)


def run_model(model, model_name: str, items: List[Dict], all_items: List[Dict], out_dir: str,
              image_root: Optional[str] = None, anchor_mode: str = "six",
              anchor_overrides_path: Optional[str] = None, checkpoint_every: int = 50,
              max_new_tokens: int = 256) -> str:
    """Run the 4-condition protocol on ``items`` and write ``<out_dir>/<model_name>_results.json``.

    Resumes from ``<model_name>_checkpoint.json`` if present.
    """
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{model_name}_results.json")
    ckpt_path = os.path.join(out_dir, f"{model_name}_checkpoint.json")
    by_gid = {it["global_id"]: it for it in all_items}
    overrides = load_paper_anchor_overrides(anchor_overrides_path) if anchor_mode == "paper" else None

    results: List[Dict] = []
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            results = json.load(f)["results"]
    done = {r["global_id"] for r in results}

    todo = [it for it in items if it["global_id"] not in done]
    for i, item in enumerate(tqdm(todo, desc=model_name)):
        try:
            anchors = blind_anchors_for(item, model_name, anchor_mode, overrides)
            results.append(process_sample(model, model_name, item, by_gid, image_root, anchors,
                                          max_new_tokens))
        except Exception as e:  # keep going, as in the original runs
            print(f"[error] {item['global_id']}: {e}")
            traceback.print_exc()
        if (i + 1) % checkpoint_every == 0:
            with open(ckpt_path, "w") as f:
                json.dump({"results": results}, f)
        if i % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    order = {it["global_id"]: it["index"] for it in all_items}
    results.sort(key=lambda r: order.get(r["global_id"], 10 ** 9))
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return out_path
