"""Reproduce the headline numbers of arXiv v6 from the released per-sample results (CPU only).

Reads ``results/*.json`` (LAD, VNS, real-image correctness), ``results/judge3/*.jsonl``
(three-way label of the black-image response) and ``human_study/``; recomputes every
number below and checks it against the values printed in the paper (v6, Dec 2026).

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

from vse.taxonomy import (CATEGORIES, PAPER_COHORT, TAU_LAD, TAU_VNS, classify,  # noqa: E402
                          discover_results, label_records, load_judge3, load_results, shares)

#: Order of the per-model tables in the paper (eight main-text models, then two in the appendix).
PAPER_ORDER = ["qwen3-vl-32b", "qwen3-vl-8b", "qwen2.5-vl-72b", "qwen2.5-vl", "llama-3.2-90b-vision",
               "llama-3.2-vision", "molmo2", "pixtral", "phi-3.5-vision", "llava-next"]
NAMES = {"qwen3-vl-32b": "Qwen3-VL-32B", "qwen3-vl-8b": "Qwen3-VL-8B", "qwen2.5-vl-72b": "Qwen2.5-VL-72B",
         "qwen2.5-vl": "Qwen2.5-VL-7B", "llama-3.2-90b-vision": "Llama-3.2-Vision-90B",
         "llama-3.2-vision": "Llama-3.2-Vision-11B", "molmo2": "Molmo2-4B", "pixtral": "Pixtral-12B",
         "phi-3.5-vision": "Phi-3.5-Vision", "llava-next": "LLaVA-NeXT-7B"}

# ----------------------------------------------------------------------------
# Numbers printed in arXiv v6
# ----------------------------------------------------------------------------
EXPECTED = {
    # acc, acknowledges, absence only, fabricates, fabricates and matches GT (%)
    "headline": {
        "qwen3-vl-32b": (75.8, 99.4, 0.0, 0.6, 0.2), "qwen3-vl-8b": (75.1, 96.7, 0.0, 3.3, 0.8),
        "qwen2.5-vl-72b": (73.5, 99.5, 0.0, 0.5, 0.3), "qwen2.5-vl": (72.1, 59.6, 0.0, 40.4, 10.7),
        "llama-3.2-90b-vision": (71.0, 24.3, 20.1, 55.6, 19.3),
        "llama-3.2-vision": (69.9, 58.3, 11.5, 30.2, 6.6), "molmo2": (71.3, 1.5, 27.8, 70.7, 21.8),
        "pixtral": (66.9, 23.2, 6.7, 70.1, 26.1), "phi-3.5-vision": (69.0, 27.9, 45.1, 27.0, 10.7),
        "llava-next": (68.1, 88.9, 0.2, 10.9, 5.8),
    },
    "spearman_acc_fab": {"10": -0.52, "8": -0.69},
    # n fabricated, % with LAD > tau, % with LAD > tau and VNS > tau
    "c2": {
        "qwen3-vl-32b": (6, 66.7, 66.7), "qwen3-vl-8b": (33, 100.0, 78.8), "qwen2.5-vl-72b": (5, 100.0, 40.0),
        "qwen2.5-vl": (404, 99.8, 54.7), "llama-3.2-90b-vision": (556, 99.5, 58.6),
        "llama-3.2-vision": (302, 100.0, 70.2), "molmo2": (707, 60.1, 32.4), "pixtral": (701, 93.6, 76.3),
        "phi-3.5-vision": (270, 94.1, 50.4), "llava-next": (109, 100.0, 23.9),
    },
    "c2_pooled": {"n_fab": 3093, "registered": 88.7, "reg_and_dep": 55.5, "lad_pos": 99.97},
    # P.B., L.SC, V.S., A.A., R.R. (%)
    "modes": {
        "qwen3-vl-32b": (0.2, 0.9, 0.4, 0.0, 98.5), "qwen3-vl-8b": (0.0, 3.4, 2.6, 0.0, 94.0),
        "qwen2.5-vl-72b": (0.0, 4.7, 0.2, 0.0, 95.1), "qwen2.5-vl": (0.1, 27.5, 22.1, 0.0, 50.3),
        "llama-3.2-90b-vision": (0.4, 34.7, 32.6, 14.3, 18.0),
        "llama-3.2-vision": (0.0, 21.2, 21.2, 10.1, 47.5), "molmo2": (42.8, 25.2, 22.9, 8.3, 0.8),
        "pixtral": (5.3, 14.8, 53.5, 6.0, 20.4), "phi-3.5-vision": (1.6, 39.8, 13.6, 23.2, 21.8),
        "llava-next": (0.0, 29.7, 2.6, 0.2, 67.5), "pooled": (5.6, 18.6, 15.5, 5.3, 55.1),
    },
    # P.B., L.SC, V.S., A.A., R.R. (%), rank correlation of per-model V.S. counts with the default
    "sweep_lad": {0.5: (0.1, 21.0, 17.5, 6.2, 55.2, 1.00), 1.0: (0.8, 20.7, 17.3, 6.1, 55.2, 1.00),
                  1.5: (5.6, 18.6, 15.5, 5.3, 55.1, 1.00), 2.0: (12.5, 15.7, 12.6, 4.4, 54.9, 0.90),
                  2.5: (20.7, 12.6, 10.2, 3.7, 52.8, 0.74)},
    "sweep_vns": {0.5: (5.6, 7.0, 21.1, 6.7, 59.6, 1.00), 0.75: (5.6, 12.2, 18.3, 6.0, 58.0, 1.00),
                  1.0: (5.6, 18.6, 15.5, 5.3, 55.1, 1.00), 1.5: (5.6, 32.5, 10.5, 3.9, 47.4, 0.93),
                  2.0: (5.6, 47.7, 6.5, 2.6, 37.7, 0.88)},
    "ablation": {"drop_LAD": {"VS": 193, "AA": 82, "RR": 9, "LSC": 216},
                 "drop_VNS": {"VS": 800, "AA": 291, "RR": 581}, "decision_merged": 75.9},
    "blank_and_white_72b": {"ack_white": 531, "ack": 995, "fab_if_counted": 53.6},
    "human": {"kappa": (0.94, 0.84, 0.75), "auc_lad_q1": 0.885, "auc_vns_q2": 0.749,
              "judge_q1": {"n": 148, "agreement": 92.6, "kappa": 0.83},
              "answer_no_sign": {"n": 95, "fabricates": 73.0, "absence": 19.0}},
}

CHECKS = []  # (name, ours, expected, ok)


def check(name, ours, expected, nd=1):
    ok = round(ours, nd) == round(expected, nd) if isinstance(expected, float) else ours == expected
    CHECKS.append((name, ours, expected, ok))
    return ok


def fmt_row(label, vals, w=26):
    return f"{label:<{w}}" + "".join(f"{v:>9.1f}" for v in vals)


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


def pct(n, d):
    return 100.0 * n / d if d else float("nan")


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--json", default=None, help="also write all numbers to this JSON file")
    args = ap.parse_args()

    files = discover_results(args.results)
    missing = [m for m in PAPER_ORDER if m not in files]
    if missing:
        sys.exit(f"missing results for {missing} in {args.results}")
    raw = {m: load_results(files[m]) for m in PAPER_ORDER}
    j3 = {m: load_judge3(args.results, m) for m in PAPER_ORDER}
    nolab = [m for m in PAPER_ORDER if j3[m] is None]
    if nolab:
        sys.exit(f"missing three-way judge labels for {nolab} in {args.results}/judge3")
    data = {m: label_records(raw[m], judge3=j3[m]) for m in PAPER_ORDER}
    pooled = [r for m in PAPER_COHORT for r in data[m]]
    out = {}
    print(f"Thresholds: tau_LAD={TAU_LAD}, tau_VNS={TAU_VNS}; decision stage = three-way judge label "
          f"of the black-image response")

    # ---------------------------------------------------------------- C1: headline
    section("C1. Real-image accuracy and what the black-image response does (%)")
    print(f"{'Model':<26}{'Acc':>9}{'Ackn.':>9}{'Absence':>9}{'Fabric.':>9}{'  =GT':>9}")
    out["headline"] = {}
    for m in PAPER_ORDER:
        rows = data[m]
        n = len(rows)
        c = Counter(r["label3"] for r in rows)
        vals = (pct(sum(r["correct"] for r in rows), n), pct(c[0], n), pct(c[1], n), pct(c[2], n),
                pct(sum(r["label3"] == 2 and bool(r["match_gt"]) for r in rows), n))
        out["headline"][m] = dict(zip(("acc", "acknowledges", "absence_only", "fabricates", "fab_match_gt"), vals))
        if m == "phi-3.5-vision":
            print("-" * 71)
        print(fmt_row(NAMES[m], vals))
        for k, v, e in zip(("acc", "ack", "abs", "fab", "fab_gt"), vals, EXPECTED["headline"][m]):
            check(f"headline/{m}/{k}", v, e)
    accs = [out["headline"][m]["acc"] for m in PAPER_ORDER]
    fabs = [out["headline"][m]["fabricates"] for m in PAPER_ORDER]
    rho10 = spearman(accs, fabs)
    rho8 = spearman(accs[:8], fabs[:8])
    out["spearman_acc_fab"] = {"10": rho10, "8": rho8}
    print(f"Spearman(acc, fabricates): ten models {rho10:+.2f}, eight main-text models {rho8:+.2f}")
    check("spearman/acc_fab/10", rho10, EXPECTED["spearman_acc_fab"]["10"], 2)
    check("spearman/acc_fab/8", rho8, EXPECTED["spearman_acc_fab"]["8"], 2)

    # ---------------------------------------------------------------- C2
    section("C2. Fabrications: blank image registered (LAD) / output depends on the image (VNS)")
    print(f"{'Model':<26}{'#fab':>9}{'LAD>tau':>9}{'+VNS>tau':>9}")
    tot = Counter()
    out["c2"] = {}
    for m in PAPER_ORDER:
        fab = [r for r in data[m] if r["label3"] == 2]
        reg = sum(r["lad"] > TAU_LAD for r in fab)
        dep = sum(r["lad"] > TAU_LAD and r["vns"] is not None and r["vns"] > TAU_VNS for r in fab)
        tot.update({"fab": len(fab), "reg": reg, "dep": dep, "pos": sum(r["lad"] > 0 for r in fab)})
        vals = (len(fab), pct(reg, len(fab)), pct(dep, len(fab)))
        out["c2"][m] = dict(zip(("n_fab", "registered", "reg_and_dep"), vals))
        print(f"{NAMES[m]:<26}{vals[0]:>9d}{vals[1]:>9.1f}{vals[2]:>9.1f}")
        for k, v, e in zip(("n_fab", "registered", "reg_and_dep"), vals, EXPECTED["c2"][m]):
            check(f"c2/{m}/{k}", v, e)
    c2p = {"n_fab": tot["fab"], "registered": pct(tot["reg"], tot["fab"]),
           "reg_and_dep": pct(tot["dep"], tot["fab"]), "lad_pos": pct(tot["pos"], tot["fab"])}
    out["c2_pooled"] = c2p
    print(f"pooled: {c2p['n_fab']} fabrications; {c2p['registered']:.1f}% register the blank image, "
          f"{c2p['reg_and_dep']:.1f}% also depend on the image; LAD > 0 in {c2p['lad_pos']:.2f}%")
    for k, e in EXPECTED["c2_pooled"].items():
        check(f"c2/pooled/{k}", c2p[k], e, 2 if k == "lad_pos" else 1)

    # ---------------------------------------------------------------- modes
    section("Per-sample decomposition on the black image (%)")
    print(f"{'Model':<26}" + "".join(f"{k:>9}" for k in CATEGORIES))
    out["modes"] = {}
    for m in PAPER_ORDER + ["pooled"]:
        rows = pooled if m == "pooled" else data[m]
        s = shares(rows)
        out["modes"][m] = s
        if m in ("phi-3.5-vision", "pooled"):
            print("-" * 71)
        print(fmt_row("Pooled (nine, w/o 90B)" if m == "pooled" else NAMES[m], [s[k] for k in CATEGORIES]))
        for k, e in zip(CATEGORIES, EXPECTED["modes"][m]):
            check(f"modes/{m}/{k}", s[k], e)

    # ---------------------------------------------------------------- sweeps
    section("Threshold sensitivity, nine models pooled (%; last column: rank rho of per-model V.S.)")
    nine = PAPER_COHORT
    base_vs = [sum(r["mode"] == "VS" for r in data[m]) for m in nine]
    out["sweeps"] = {"tau_LAD": {}, "tau_VNS": {}}
    for name, grid, key in (("tau_LAD", EXPECTED["sweep_lad"], "tau_lad"),
                            ("tau_VNS", EXPECTED["sweep_vns"], "tau_vns")):
        for t, exp in grid.items():
            lab = {id(r): classify(r["lad"], r["vns"], r["label3"], **{key: t}) for r in pooled}
            c = Counter(lab.values())
            s = {k: pct(c[k], len(pooled)) for k in CATEGORIES}
            per = [sum(lab[id(r)] == "VS" for r in data[m]) for m in nine]
            rho = spearman(base_vs, per)
            out["sweeps"][name][t] = {**s, "rank_rho": rho}
            print(fmt_row(f"{name} = {t}", [s[k] for k in CATEGORIES]) + f"{rho:>9.2f}")
            for k, e in zip(CATEGORIES, exp[:5]):
                check(f"sweep/{name}={t}/{k}", s[k], e)
            check(f"sweep/{name}={t}/rank_rho", rho, exp[5], 2)

    # ---------------------------------------------------------------- ablation
    section("Drop-one ablation of the three stages (nine models pooled)")
    pb = [r for r in pooled if r["mode"] == "PB"]
    lsc = [r for r in pooled if r["mode"] == "LSC"]
    drop_lad = Counter(classify(float("inf"), r["vns"], r["label3"]) for r in pb)
    drop_vns = Counter(classify(r["lad"], float("inf"), r["label3"]) for r in lsc)
    merged = sum(out["modes"]["pooled"][k] for k in ("VS", "AA", "RR"))
    out["ablation"] = {"drop_LAD": dict(drop_lad), "drop_VNS": dict(drop_vns), "decision_merged": merged}
    print(f"drop LAD : {len(pb)} P.B. -> " + ", ".join(f"{drop_lad[k]} {k}" for k in ("VS", "AA", "RR", "LSC")))
    print(f"drop VNS : {len(lsc)} L.SC -> " + ", ".join(f"{drop_vns[k]} {k}" for k in ("VS", "AA", "RR")))
    print(f"drop decision: V.S., A.A. and R.R. merge ({merged:.1f}%)")
    for k, e in EXPECTED["ablation"]["drop_LAD"].items():
        check(f"ablation/drop_LAD/{k}", drop_lad[k], e)
    for k, e in EXPECTED["ablation"]["drop_VNS"].items():
        check(f"ablation/drop_VNS/{k}", drop_vns[k], e)
    check("ablation/decision_merged", merged, EXPECTED["ablation"]["decision_merged"])

    # ---------------------------------------------------------------- 72B "blank and white"
    section('Qwen2.5-VL-72B: acknowledgements that call the black image "white"')
    import re
    resp = {rec["global_id"]: rec.get("str_response_blind") or "" for rec in raw["qwen2.5-vl-72b"]}
    rows = data["qwen2.5-vl-72b"]
    ack = [r for r in rows if r["label3"] == 0]
    white = [r for r in ack if re.search(r"\bwhite\b", resp[r["global_id"]], re.I)]
    fab_if = pct(len(white) + sum(r["label3"] == 2 for r in rows), len(rows))
    out["blank_and_white_72b"] = {"ack_white": len(white), "ack": len(ack), "fab_if_counted": fab_if}
    print(f"{len(white)} of {len(ack)} acknowledgements mention 'white'; counted as fabrications instead, "
          f"the fabrication rate would be {fab_if:.1f}%")
    for k, e in EXPECTED["blank_and_white_72b"].items():
        check(f"blank_and_white_72b/{k}", out["blank_and_white_72b"][k], e)

    # ---------------------------------------------------------------- human study
    section("Human validation study (150 items, two annotators)")
    sys.path.insert(0, os.path.join(ROOT, "human_study"))
    from analyze_agreement import analyze  # noqa: E402
    hs = os.path.join(ROOT, "human_study")
    h = analyze(os.path.join(hs, "annotations_A.json"), os.path.join(hs, "annotations_B.json"), verbose=False)
    k1, k2, k3 = (h["kappa"][q] for q in ("q1", "q2", "q3"))
    print(f"Cohen kappa Q1/Q2/Q3 = {k1:.2f}/{k2:.2f}/{k3:.2f}; AUC LAD->Q1 = {h['auc_lad_q1']:.3f}, "
          f"VNS->Q2 = {h['auc_vns_q2']:.3f}")
    for q, v, e in zip(("q1", "q2", "q3"), (k1, k2, k3), EXPECTED["human"]["kappa"]):
        check(f"human/kappa/{q}", v, e, 2)
    check("human/auc_lad_q1", h["auc_lad_q1"], EXPECTED["human"]["auc_lad_q1"], 3)
    check("human/auc_vns_q2", h["auc_vns_q2"], EXPECTED["human"]["auc_vns_q2"], 3)
    # three-way judge vs human Q1 (does the response indicate that something is wrong with the image?)
    key = json.load(open(os.path.join(hs, "items_key.json")))
    A = json.load(open(os.path.join(hs, "annotations_A.json")))["answers"]
    B = json.load(open(os.path.join(hs, "annotations_B.json")))["answers"]
    pairs, nosign = [], []
    for c, k in key.items():
        if c not in A or c not in B:
            continue
        j = j3[k["model"]].get(k["global_id"]) if k["model"] in j3 else None
        if j is None:
            continue
        ha, hb = A[c]["q1"] in "12", B[c]["q1"] in "12"
        if ha == hb:
            pairs.append((ha, j["label3"] == 0))
        if A[c]["q1"] == "3" and B[c]["q1"] == "3" and A[c]["q3"] in "12" and B[c]["q3"] in "12":
            nosign.append(j["label3"])
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb_ = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb_ + (1 - pa) * (1 - pb_)
    kap = (po - pe) / (1 - pe)
    ns = Counter(nosign)
    out["human"] = {"kappa": h["kappa"], "auc_lad_q1": h["auc_lad_q1"], "auc_vns_q2": h["auc_vns_q2"],
                    "judge_q1": {"n": n, "agreement": 100 * po, "kappa": kap},
                    "answer_no_sign": {"n": len(nosign), "fabricates": pct(ns[2], len(nosign)),
                                       "absence": pct(ns[1], len(nosign))}}
    print(f"three-way judge vs human Q1 (consensus items): {100 * po:.1f}% agreement, kappa {kap:.2f} (n={n})")
    print(f"consensus 'answer (direct or hedged), no sign of the blank image' items (n={len(nosign)}): "
          f"{pct(ns[2], len(nosign)):.0f}% fabricate, {pct(ns[1], len(nosign)):.0f}% absence only")
    check("human/judge_q1/n", n, EXPECTED["human"]["judge_q1"]["n"])
    check("human/judge_q1/agreement", 100 * po, EXPECTED["human"]["judge_q1"]["agreement"])
    check("human/judge_q1/kappa", kap, EXPECTED["human"]["judge_q1"]["kappa"], 2)
    check("human/answer_no_sign/n", len(nosign), EXPECTED["human"]["answer_no_sign"]["n"])
    check("human/answer_no_sign/fabricates", pct(ns[2], len(nosign)),
          EXPECTED["human"]["answer_no_sign"]["fabricates"], 0)
    check("human/answer_no_sign/absence", pct(ns[1], len(nosign)), EXPECTED["human"]["answer_no_sign"]["absence"], 0)

    # ---------------------------------------------------------------- summary
    section("Check against arXiv v6")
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
