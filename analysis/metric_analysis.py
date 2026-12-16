"""Supplementary analyses over the 9,000 (model, sample) pairs, v6 labels (three-way decision).

1. Metric non-redundancy: pairwise Pearson / Spearman correlations of LAD, VNS
   and CS (pooled, and mean of per-model correlations).
2. Metrics vs full-image correctness: point-biserial r and AUC per metric
   (pooled and mean within-model AUC). The metrics describe *which* mechanism
   is at work, not *whether* the answer is right, so these are expected to be weak.
3. Per-mode behavioural profiles (accuracy, fabrication rate under blinding,
   anomaly-acknowledgement rate) and per-model mode counts.
4. Per-model x per-task taxonomy shares.
5. Agreement of the no-GPU rule-based three-way label (vse.judge) with the
   LLM-judge labels, and the decomposition it would give.

Usage:  python analysis/metric_analysis.py  [--out analysis/metric_analysis_results.json]
"""

import argparse
import json
import os
import statistics as st
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vse.judge import rule_based_label3  # noqa: E402
from vse.taxonomy import (CATEGORIES, DISPLAY_NAMES, PAPER_COHORT, classify, discover_results,  # noqa: E402
                          label_records, load_judge3, load_results, shares)


def pearson(x, y):
    mx, my, sx, sy = st.mean(x), st.mean(y), st.pstdev(x), st.pstdev(y)
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) * sx * sy)


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    return pearson(rank(x), rank(y))


def auc(pos, neg):
    """Mann-Whitney AUC via ranks (ties count 0.5)."""
    if not pos or not neg:
        return float("nan")
    r = rank(pos + neg)
    rp = sum(r[: len(pos)])
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis", "metric_analysis_results.json"))
    args = ap.parse_args()

    files = discover_results(args.results)
    raw = {m: load_results(files[m]) for m in PAPER_COHORT}
    per_model = {m: label_records(raw[m], judge3=load_judge3(args.results, m)) for m in PAPER_COHORT}
    pooled = [r for m in PAPER_COHORT for r in per_model[m]]
    valid = [r for r in pooled if r["vns"] is not None]
    out = {}

    print("=" * 70 + "\n1. METRIC PAIRWISE CORRELATIONS\n" + "=" * 70)
    out["pairwise"] = {}
    print(f"{'pair':<10}{'pooled r':>10}{'pooled rho':>12}{'per-model mean r':>18}")
    for a, b in [("lad", "vns"), ("lad", "cs"), ("vns", "cs")]:
        pr = pearson([r[a] for r in valid], [r[b] for r in valid])
        sr = spearman([r[a] for r in valid], [r[b] for r in valid])
        pm = st.mean(pearson([r[a] for r in rows if r["vns"] is not None],
                             [r[b] for r in rows if r["vns"] is not None]) for rows in per_model.values())
        out["pairwise"][f"{a}-{b}"] = {"pooled_r": pr, "pooled_rho": sr, "per_model_mean_r": pm}
        print(f"{a + '-' + b:<10}{pr:>10.3f}{sr:>12.3f}{pm:>18.3f}")

    print("\n" + "=" * 70 + "\n2. METRICS vs FULL-IMAGE CORRECTNESS\n" + "=" * 70)
    out["vs_correct"] = {}
    for m in ("lad", "vns", "cs"):
        pb = pearson([r[m] for r in valid], [float(r["correct"]) for r in valid])
        a = auc([r[m] for r in valid if r["correct"]], [r[m] for r in valid if not r["correct"]])
        wm = st.mean(auc([r[m] for r in rows if r["vns"] is not None and r["correct"]],
                         [r[m] for r in rows if r["vns"] is not None and not r["correct"]])
                     for rows in per_model.values())
        out["vs_correct"][m] = {"point_biserial": pb, "auc": a, "within_model_mean_auc": wm}
        print(f"{m.upper():<5} point-biserial r={pb:+.3f}  pooled AUC={a:.3f}  within-model mean AUC={wm:.3f}")

    print("\n" + "=" * 70 + "\n3. CATEGORY PROFILES (pooled)\n" + "=" * 70)
    out["category_profiles"] = {}
    for k in CATEGORIES:
        rows = [r for r in pooled if r["mode"] == k]
        if not rows:
            continue
        prof = {"n": len(rows), "acc": 100 * st.mean([r["correct"] for r in rows]),
                "fabricates_blind": 100 * st.mean([r["label3"] == 2 for r in rows]),
                "ack_text": 100 * st.mean([r["ack"] for r in rows]),
                "mean_LAD": st.mean([r["lad"] for r in rows]), "mean_CS": st.mean([r["cs"] for r in rows])}
        out["category_profiles"][k] = prof
        print(f"{k:<4} n={prof['n']:>5}  acc={prof['acc']:5.1f}%  fabricates={prof['fabricates_blind']:5.1f}%  "
              f"ack={prof['ack_text']:5.1f}%  LAD={prof['mean_LAD']:.2f}  CS={prof['mean_CS']:.2f}")
    out["counts_per_model"] = {m: dict(Counter(r["mode"] for r in rows)) for m, rows in per_model.items()}

    print("\n" + "=" * 70 + "\n4. PER MODEL x TASK (V.S. / R.R. %)\n" + "=" * 70)
    tasks = ["hallucination", "spatial", "complex", "counting"]
    out["per_task"] = {}
    print(f"{'Model':<18}" + "".join(f"{t[:13]:>16}" for t in tasks))
    for m, rows in per_model.items():
        out["per_task"][m] = {t: shares([r for r in rows if r["task"] == t]) for t in tasks}
        print(f"{DISPLAY_NAMES[m]:<18}" + "".join(
            f"{out['per_task'][m][t]['VS']:>8.1f}/{out['per_task'][m][t]['RR']:<7.1f}" for t in tasks))

    print("\n" + "=" * 70 + "\n5. RULE-BASED THREE-WAY LABEL vs LLM JUDGE (blind responses)\n" + "=" * 70)
    rule_labels, agree_n, agree_g, n_g = [], 0, 0, 0
    for m in PAPER_COHORT:
        for rec, r in zip(raw[m], per_model[m]):
            c = rule_based_label3(rec.get("str_response_blind"))
            agree_n += c == r["label3"]
            if r["mode"] in ("VS", "AA", "RR"):
                agree_g += c == r["label3"]
                n_g += 1
            rule_labels.append(classify(r["lad"], r["vns"], c))
    agree_g = agree_g / n_g
    c = Counter(rule_labels)
    out["rule_marker"] = {"agreement_all": 100 * agree_n / len(pooled), "agreement_gated": 100 * agree_g,
                          "taxonomy": {k: 100 * c[k] / len(pooled) for k in CATEGORIES}}
    print(f"agreement: all pairs {out['rule_marker']['agreement_all']:.1f}%, gated pairs {100 * agree_g:.1f}%")
    print("taxonomy with rule marker: " + "/".join(f"{out['rule_marker']['taxonomy'][k]:.1f}" for k in CATEGORIES)
          + "   (LLM judge: " + "/".join(f"{v:.1f}" for v in shares(pooled).values()) + ")")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nsaved -> {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
