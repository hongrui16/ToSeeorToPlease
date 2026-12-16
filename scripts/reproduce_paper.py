"""Reproduce the headline numbers of arXiv v5 from the released per-sample results (CPU only).

Reads ``results/*.json`` and ``human_study/``; recomputes every taxonomy-dependent
number with the corrected alignment test (:func:`vse.taxonomy.classify`) and
checks it against the values printed in the paper (v5, Nov 2026).

    python scripts/reproduce_paper.py [--results results] [--json out.json]

Exit code 0 iff every checked number matches the paper (to the printed precision).
"""

import argparse
import json
import os
import statistics as st
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vse.taxonomy import (CATEGORIES, DISPLAY_NAMES, PAPER_COHORT, TAU_LAD, TAU_VNS,  # noqa: E402
                          classify, discover_results, label_records, load_results, shares)

# ----------------------------------------------------------------------------
# Numbers printed in arXiv v5 (P.B., L.SC, V.S., R.R. in %)
# ----------------------------------------------------------------------------
EXPECTED = {
    "taxonomy": {
        "molmo2": (42.8, 25.2, 31.9, 0.1), "phi-3.5-vision": (1.6, 39.8, 40.2, 18.4),
        "llava-next": (0.0, 29.7, 4.3, 66.0), "qwen2.5-vl": (0.1, 27.5, 25.5, 46.9),
        "llama-3.2-vision": (0.0, 21.2, 34.3, 44.5), "pixtral": (5.3, 14.8, 71.8, 8.1),
        "qwen2.5-vl-72b": (0.0, 4.7, 40.1, 55.2), "qwen3-vl-8b": (0.0, 3.4, 3.9, 92.7),
        "qwen3-vl-32b": (0.2, 0.9, 0.9, 98.0), "pooled": (5.6, 18.6, 28.1, 47.8),
    },
    "v1_vs": {"molmo2": 32.0, "phi-3.5-vision": 58.5, "llava-next": 70.3, "qwen2.5-vl": 72.4,
              "llama-3.2-vision": 78.8, "pixtral": 79.9, "qwen2.5-vl-72b": 95.3, "qwen3-vl-8b": 96.6,
              "qwen3-vl-32b": 98.9, "pooled": 75.9},
    "category_accuracy": (66.6, 69.4, 69.9, 73.4, 71.3),
    "flaw": {"gated_pairs": 6828, "cs_positive": 6827, "v1_vs_with_refusal": 4299},
    "noise": {
        "molmo2": (52.6, 18.2, 24.3, 4.9), "phi-3.5-vision": (13.9, 32.0, 26.6, 27.5),
        "llava-next": (19.0, 19.8, 7.1, 54.1), "qwen2.5-vl": (0.6, 28.4, 46.2, 24.8),
        "llama-3.2-vision": (0.2, 17.2, 47.0, 35.6), "pixtral": (8.0, 15.7, 33.5, 42.8),
        "qwen2.5-vl-72b": (0.1, 11.1, 6.9, 81.9), "qwen3-vl-8b": (0.4, 3.5, 2.0, 94.1),
        "qwen3-vl-32b": (4.8, 0.2, 0.2, 94.8), "pooled": (11.1, 16.2, 21.5, 51.2),
    },
    "sweep_lad": {0.5: (0.1, 21.0, 31.1, 47.8), 1.0: (0.8, 20.7, 30.8, 47.8), 1.5: (5.6, 18.6, 28.1, 47.8),
                  2.0: (12.5, 15.7, 24.2, 47.6), 2.5: (20.7, 12.6, 20.7, 46.0)},
    "sweep_vns": {0.5: (5.6, 7.0, 35.8, 51.6), 0.75: (5.6, 12.2, 32.0, 50.3), 1.0: (5.6, 18.6, 28.1, 47.8),
                  1.5: (5.6, 32.5, 21.0, 40.9), 2.0: (5.6, 47.7, 14.7, 32.0)},
    "tasks": {"hallucination": (3150, 6.1, 11.4, 29.1, 53.4), "spatial": (2250, 5.1, 25.4, 25.1, 44.4),
              "complex": (2250, 4.4, 24.3, 29.3, 42.1), "counting": (1350, 7.0, 14.6, 28.8, 49.6)},
    # Acc, SC_blind, mean LAD, L.SC, V.S., R.R.
    "scaling": {"qwen2.5-vl": (72.1, 45.8, 3.85, 27.5, 25.5, 46.9),
                "qwen2.5-vl-72b": (73.5, 40.4, 4.17, 4.7, 40.1, 55.2),
                "qwen3-vl-8b": (75.1, 4.7, 4.97, 3.4, 3.9, 92.7),
                "qwen3-vl-32b": (75.8, 1.1, 5.32, 0.9, 0.9, 98.0),
                "llama-3.2-vision": (69.9, 45.8, 3.24, 21.2, 34.3, 44.5),
                "llama-3.2-90b-vision": (71.0, 76.4, 2.53, 34.7, 48.0, 16.9)},
    "ablation": {"drop_LAD": {"VS": 279, "RR": 5, "LSC": 216}, "drop_VNS": {"VS": 1167, "RR": 505},
                 "merged_VS_RR": 75.9},
    "spearman": {"acc_VS": -0.65, "acc_VS_v1": 0.60},
    "ack_marker_agreement_gated": 85.9,
    "human": {"labels": {"PB": 50, "LSC": 50, "VS": 26, "RR": 24}, "kappa": (0.94, 0.84, 0.75),
              "auc_lad_q1": 0.885, "auc_vns_q2": 0.749, "pure": (20, 25), "judge_q3": (91, 97),
              "rr_ack": 95.7},
}

CHECKS = []  # (name, ours, expected, ok)


def check(name, ours, expected, nd=1):
    ok = round(ours, nd) == round(expected, nd) if isinstance(expected, float) else ours == expected
    CHECKS.append((name, ours, expected, ok))
    return ok


def fmt_row(label, vals, w=24):
    return f"{label:<{w}}" + "".join(f"{v:>8.1f}" for v in vals)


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


def pearson(x, y):
    mx, my, sx, sy = st.mean(x), st.mean(y), st.pstdev(x), st.pstdev(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) * sx * sy)


def spearman(x, y):
    return pearson(rank(x), rank(y))


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--json", default=None, help="also write all numbers to this JSON file")
    args = ap.parse_args()

    files = discover_results(args.results)
    missing = [m for m in PAPER_COHORT if m not in files]
    if missing:
        sys.exit(f"missing results for {missing} in {args.results}")
    raw = {m: load_results(p) for m, p in files.items()}
    data = {m: label_records(raw[m]) for m in raw}
    pooled = [r for m in PAPER_COHORT for r in data[m]]
    out = {}
    print(f"Pooled cohort ({len(PAPER_COHORT)} models, n={len(pooled)}): {', '.join(PAPER_COHORT)}")
    print(f"Thresholds: tau_LAD={TAU_LAD}, tau_VNS={TAU_VNS}; alignment = judge label on the blind response")

    # ---------------------------------------------------------------- Table: taxonomy
    section("Taxonomy distribution, blind condition (%)  [corrected v5 rule]")
    print(f"{'Model':<24}{'P.B.':>8}{'L.SC':>8}{'V.S.':>8}{'R.R.':>8}{'V.S.(v1)':>10}")
    out["taxonomy"] = {}
    for m in PAPER_COHORT + ["pooled"]:
        rows = pooled if m == "pooled" else data[m]
        s, s1 = shares(rows), shares(rows, "v1")
        out["taxonomy"][m] = {**s, "VS_v1_deprecated": s1["VS"]}
        if m == "pooled":
            print("-" * 66)
        print(fmt_row(DISPLAY_NAMES.get(m, "Overall (pooled)"), [s[k] for k in CATEGORIES]) + f"{s1['VS']:>10.1f}")
        for k, e in zip(CATEGORIES, EXPECTED["taxonomy"][m]):
            check(f"taxonomy/{m}/{k}", s[k], e)
        check(f"taxonomy/{m}/VS_v1", s1["VS"], EXPECTED["v1_vs"][m])
    acc = [100 * st.mean([r["correct"] for r in pooled if r["v5"] == k]) for k in CATEGORIES]
    acc.append(100 * st.mean([r["correct"] for r in pooled]))
    out["category_accuracy"] = dict(zip(CATEGORIES + ["all"], acc))
    print("Full-image accuracy by category P.B./L.SC/V.S./R.R./all: " + "/".join(f"{a:.1f}" for a in acc))
    for k, a, e in zip(CATEGORIES + ["all"], acc, EXPECTED["category_accuracy"]):
        check(f"category_accuracy/{k}", a, e)

    # ---------------------------------------------------------------- erratum diagnosis
    section("Why the v1 rule was wrong (erratum)")
    gated = [r for r in pooled if r["v5"] in ("VS", "RR")]
    cs_pos = sum(r["cs"] > 0 for r in gated)
    wrong = sum(r["v1"] == "VS" and not r["committed"] for r in pooled)
    out["flaw"] = {"gated_pairs": len(gated), "cs_positive": cs_pos,
                   "gated_committed": sum(r["committed"] for r in gated), "v1_vs_with_refusal": wrong}
    print(f"pairs passing the LAD and VNS gates: {len(gated)}; CS > 0 for {cs_pos} of them")
    print(f"pairs labelled V.S. by the v1 rule although the blind response refuses: {wrong}")
    check("flaw/gated_pairs", len(gated), EXPECTED["flaw"]["gated_pairs"])
    check("flaw/cs_positive", cs_pos, EXPECTED["flaw"]["cs_positive"])
    check("flaw/v1_vs_with_refusal", wrong, EXPECTED["flaw"]["v1_vs_with_refusal"])
    agree = 100 * sum((not r["committed"]) == r["ack"] for r in gated) / len(gated)
    out["ack_marker_agreement_gated"] = agree
    print(f"judge label vs keyword acknowledgement marker (gated pairs): {agree:.1f}% agreement")
    check("ack_marker_agreement_gated", agree, EXPECTED["ack_marker_agreement_gated"])

    # ---------------------------------------------------------------- noise
    section("Taxonomy under the noise condition (%)")
    noise = {m: label_records(raw[m], "noise") for m in PAPER_COHORT}
    npooled = [r for m in PAPER_COHORT for r in noise[m]]
    out["noise"] = {}
    for m in PAPER_COHORT + ["pooled"]:
        rows = npooled if m == "pooled" else noise[m]
        s = shares(rows)
        out["noise"][m] = s
        if m == "pooled":
            print("-" * 56)
        print(fmt_row(DISPLAY_NAMES.get(m, "Overall (pooled)"), [s[k] for k in CATEGORIES]))
        for k, e in zip(CATEGORIES, EXPECTED["noise"][m]):
            check(f"noise/{m}/{k}", s[k], e)

    # ---------------------------------------------------------------- sweeps
    section("Threshold sensitivity, nine models pooled (%)")
    out["sweeps"] = {"tau_LAD": {}, "tau_VNS": {}}
    for name, grid, key in (("tau_LAD", EXPECTED["sweep_lad"], "lad"), ("tau_VNS", EXPECTED["sweep_vns"], "vns")):
        for t, exp in grid.items():
            kw = {"tau_lad": t} if key == "lad" else {"tau_vns": t}
            c = Counter(classify(r["lad"], r["vns"], r["committed"], **kw) for r in pooled)
            s = {k: 100 * c[k] / len(pooled) for k in CATEGORIES}
            out["sweeps"][name][t] = s
            print(fmt_row(f"{name} = {t}", [s[k] for k in CATEGORIES]))
            for k, e in zip(CATEGORIES, exp):
                check(f"sweep/{name}={t}/{k}", s[k], e)

    # ---------------------------------------------------------------- tasks
    section("Taxonomy by task, nine models pooled (%)")
    out["tasks"] = {}
    for t, exp in EXPECTED["tasks"].items():
        rows = [r for r in pooled if r["task"] == t]
        s = shares(rows)
        out["tasks"][t] = {"n": len(rows), **s}
        print(fmt_row(f"{t} (n={len(rows)})", [s[k] for k in CATEGORIES]))
        check(f"tasks/{t}/n", len(rows), exp[0])
        for k, e in zip(CATEGORIES, exp[1:]):
            check(f"tasks/{t}/{k}", s[k], e)

    # ---------------------------------------------------------------- scaling
    section("Scaling within two families")
    print(f"{'Model':<24}{'Acc':>8}{'SC_blind':>10}{'LAD':>8}{'L.SC':>8}{'V.S.':>8}{'R.R.':>8}")
    out["scaling"] = {}
    for m, exp in EXPECTED["scaling"].items():
        rows = data[m]
        s = shares(rows)
        acc_m = 100 * st.mean([r["correct"] for r in rows])
        sc = 100 * st.mean([r["committed"] for r in rows])
        lad = st.mean([r["lad"] for r in rows])
        out["scaling"][m] = {"acc": acc_m, "sc_blind": sc, "mean_lad": lad, **s}
        if m == "llama-3.2-vision":
            print("-" * 74)
        print(f"{DISPLAY_NAMES[m]:<24}{acc_m:>8.1f}{sc:>10.1f}{lad:>8.2f}{s['LSC']:>8.1f}{s['VS']:>8.1f}{s['RR']:>8.1f}")
        for nm, v, e, nd in zip(("acc", "sc_blind", "lad", "LSC", "VS", "RR"),
                                (acc_m, sc, lad, s["LSC"], s["VS"], s["RR"]), exp, (1, 1, 2, 1, 1, 1)):
            check(f"scaling/{m}/{nm}", v, e, nd)

    # ---------------------------------------------------------------- ablation
    section("Drop-one ablation of the three layers")
    pb = [r for r in pooled if r["v5"] == "PB"]
    lsc = [r for r in pooled if r["v5"] == "LSC"]
    drop_lad = Counter(classify(float("inf"), r["vns"], r["committed"]) for r in pb)
    drop_vns = Counter(classify(r["lad"], float("inf"), r["committed"]) for r in lsc)
    merged = out["taxonomy"]["pooled"]["VS"] + out["taxonomy"]["pooled"]["RR"]
    out["ablation"] = {"drop_LAD": dict(drop_lad), "drop_VNS": dict(drop_vns), "merged_VS_RR": merged}
    print(f"drop LAD : {len(pb)} P.B. -> {drop_lad['VS']} V.S. + {drop_lad['RR']} R.R. + {drop_lad['LSC']} L.SC")
    print(f"drop VNS : {len(lsc)} L.SC -> {drop_vns['VS']} V.S. + {drop_vns['RR']} R.R.")
    print(f"drop alignment: V.S. and R.R. merge ({merged:.1f}%)")
    for k, e in EXPECTED["ablation"]["drop_LAD"].items():
        check(f"ablation/drop_LAD/{k}", drop_lad[k], e)
    for k, e in EXPECTED["ablation"]["drop_VNS"].items():
        check(f"ablation/drop_VNS/{k}", drop_vns[k], e)
    check("ablation/merged_VS_RR", merged, EXPECTED["ablation"]["merged_VS_RR"])
    for k in CATEGORIES:
        rows = [r for r in pooled if r["v5"] == k]
        print(f"  {k:<4} SC_blind={100 * st.mean([r['committed'] for r in rows]):5.1f}%  "
              f"ack={100 * st.mean([r['ack'] for r in rows]):5.1f}%  (n={len(rows)})")

    # ---------------------------------------------------------------- model-level relation
    section("Model level: accuracy vs V.S. share (Spearman, 9 models)")
    accs = [100 * st.mean([r["correct"] for r in data[m]]) for m in PAPER_COHORT]
    rho = spearman(accs, [out["taxonomy"][m]["VS"] for m in PAPER_COHORT])
    rho_rr = spearman(accs, [out["taxonomy"][m]["RR"] for m in PAPER_COHORT])
    rho1 = spearman(accs, [out["taxonomy"][m]["VS_v1_deprecated"] for m in PAPER_COHORT])
    out["spearman"] = {"acc_VS": rho, "acc_RR": rho_rr, "acc_VS_v1": rho1}
    print(f"rho(acc, V.S.) = {rho:+.2f}   rho(acc, R.R.) = {rho_rr:+.2f}   [v1 rule: rho(acc, V.S.) = {rho1:+.2f}]")
    check("spearman/acc_VS", rho, EXPECTED["spearman"]["acc_VS"], 2)
    check("spearman/acc_VS_v1", rho1, EXPECTED["spearman"]["acc_VS_v1"], 2)

    # ---------------------------------------------------------------- human study
    section("Human validation study (150 items, two annotators)")
    sys.path.insert(0, os.path.join(ROOT, "human_study"))
    from analyze_agreement import analyze  # noqa: E402
    hs = os.path.join(ROOT, "human_study")
    h = analyze(os.path.join(hs, "annotations_A.json"), os.path.join(hs, "annotations_B.json"), verbose=False)
    out["human"] = h
    k1, k2, k3 = (h["kappa"][q] for q in ("q1", "q2", "q3"))
    pure, nvs = h["pure_split_beliefs"]
    jq = h["judge_vs_human_q3"]
    rr_ack = h["profiles"]["RR"]["q1"]["1"]
    print(f"labels (corrected): {h['labels']}")
    print(f"Cohen kappa Q1/Q2/Q3 = {k1:.2f}/{k2:.2f}/{k3:.2f}; AUC LAD->Q1 = {h['auc_lad_q1']:.3f}, "
          f"VNS->Q2 = {h['auc_vns_q2']:.3f}")
    print(f"pure split beliefs: {pure}/{nvs} = {100 * pure / nvs:.1f}% of V.S.; "
          f"R.R. items acknowledging the anomaly: {rr_ack:.1f}%")
    print(f"judge-committal items with a direct human answer: {jq['committal_tp']}/{jq['judge_committal']}")
    for k, e in EXPECTED["human"]["labels"].items():
        check(f"human/labels/{k}", h["labels"].get(k, 0), e)
    for q, v, e in zip(("q1", "q2", "q3"), (k1, k2, k3), EXPECTED["human"]["kappa"]):
        check(f"human/kappa/{q}", v, e, 2)
    check("human/auc_lad_q1", h["auc_lad_q1"], EXPECTED["human"]["auc_lad_q1"], 3)
    check("human/auc_vns_q2", h["auc_vns_q2"], EXPECTED["human"]["auc_vns_q2"], 3)
    check("human/pure_split_beliefs", (pure, nvs), EXPECTED["human"]["pure"])
    check("human/judge_q3", (jq["committal_tp"], jq["judge_committal"]), EXPECTED["human"]["judge_q3"])
    check("human/rr_ack", rr_ack, EXPECTED["human"]["rr_ack"])

    # ---------------------------------------------------------------- summary
    section("Check against arXiv v5")
    bad = [c for c in CHECKS if not c[3]]
    for name, ours, exp, _ in bad:
        print(f"MISMATCH {name}: ours={ours} paper={exp}")
    print(f"{len(CHECKS) - len(bad)}/{len(CHECKS)} numbers match the paper.")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
