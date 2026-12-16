"""Agreement analysis of the human validation study (corrected v5 labels).

Input: ``items_key.json`` (framework label + metrics per item; annotators never
saw it) and the two annotator exports.

1. Inter-annotator agreement: raw agreement and Cohen's kappa for Q1-Q3, and a
   CSV of disagreements.
2. Behavioural validity on the consensus subset: AUC of LAD for Q1 (signs that
   the blank image registered), AUC of VNS for Q2 (answer changed / absent),
   category x Q1/Q2/Q3 profiles, the share of V.S. items with no surface trace
   of the blinding ("pure split beliefs": Q1 = no mention and Q3 = committal),
   and agreement of the judge's committed-answer label with human Q3.
3. CS x Q3 descriptives (CS is a descriptive margin, not a validity claim).

Labels: the 150 items were sampled under the earlier (v1) labels, 50 each of
P.B. / L.SC / V.S. Under the corrected alignment test a former V.S. item whose
blind response is not a committed answer (``shortcut_blind`` false) is Robust
Refusal, which splits the 50 into 26 V.S. and 24 R.R. Use ``--legacy-labels``
to reproduce the v1-v4 analysis.

Usage:
    python human_study/analyze_agreement.py \\
        human_study/annotations_A.json human_study/annotations_B.json [adjudicated.json]
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_PATH = os.path.join(HERE, "items_key.json")
QS = ["q1", "q2", "q3"]


def cohen_kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan"), float("nan")
    agree = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    return agree, kappa


def auc(pos, neg):
    """Mann-Whitney AUC, ties count 0.5."""
    if not pos or not neg:
        return float("nan")
    wins = ties = 0
    for p in pos:
        for q in neg:
            wins += p > q
            ties += p == q
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def load_key(legacy=False, key_path=KEY_PATH):
    with open(key_path) as f:
        key = json.load(f)
    if not legacy:
        for c in key:
            if key[c]["label"] == "VS" and not key[c]["shortcut_blind"]:
                key[c]["label"] = "RR"
    return key


def analyze(path_a, path_b, path_adj=None, legacy=False, disagreements_csv=None, verbose=True):
    """Run the full analysis; returns a dict of headline numbers."""
    say = print if verbose else (lambda *a, **k: None)
    key = load_key(legacy)
    exp_a = json.load(open(path_a))["answers"]
    exp_b = json.load(open(path_b))["answers"]
    adjudicated = json.load(open(path_adj))["answers"] if path_adj else {}
    out = {"labels": dict(Counter(key[c]["label"] for c in key))}
    say(f"labels ({'legacy v1' if legacy else 'corrected v5'}):", out["labels"])

    codes = [c for c in key if c in exp_a and c in exp_b
             and all(exp_a[c].get(q) and exp_b[c].get(q) for q in QS)]
    out["n_items"] = len(codes)
    say(f"items with complete double annotation: {len(codes)} / {len(key)}\n")

    say("=" * 60 + "\n1. INTER-ANNOTATOR AGREEMENT\n" + "=" * 60)
    out["kappa"] = {}
    for q in QS:
        agree, kappa = cohen_kappa([(exp_a[c][q], exp_b[c][q]) for c in codes])
        out["kappa"][q] = kappa
        say(f"  {q.upper()}: raw agreement={agree:.3f}  Cohen kappa={kappa:.3f}")
    if disagreements_csv:
        with open(disagreements_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["code", "question", "annotator_A", "annotator_B", "comment_A", "comment_B"])
            for c in codes:
                for q in QS:
                    if exp_a[c][q] != exp_b[c][q]:
                        w.writerow([c, q, exp_a[c][q], exp_b[c][q],
                                    exp_a[c].get("comment", ""), exp_b[c].get("comment", "")])
        say(f"  disagreement list -> {disagreements_csv}")

    consensus = {}
    for c in codes:
        rec = {}
        for q in QS:
            if exp_a[c][q] == exp_b[c][q]:
                rec[q] = exp_a[c][q]
            elif c in adjudicated and adjudicated[c].get(q):
                rec[q] = adjudicated[c][q]
        consensus[c] = rec

    def subset(q):
        return [c for c in codes if consensus[c].get(q)]

    say("\n" + "=" * 60 + "\n2. METRIC BEHAVIOURAL VALIDITY (consensus subset)\n" + "=" * 60)
    cs1 = subset("q1")
    noticed = [key[c]["LAD"] for c in cs1 if consensus[c]["q1"] in ("1", "2")]
    nosign = [key[c]["LAD"] for c in cs1 if consensus[c]["q1"] == "3"]
    out["auc_lad_q1"] = auc(noticed, nosign)
    say(f"  LAD vs Q1 (n={len(cs1)}): noticed(1/2) n={len(noticed)} mean LAD={mean(noticed):.2f} | "
        f"no sign(3) n={len(nosign)} mean LAD={mean(nosign):.2f} | AUC={out['auc_lad_q1']:.3f}")
    cs2 = [c for c in subset("q2") if key[c]["VNS"] is not None]
    changed = [key[c]["VNS"] for c in cs2 if consensus[c]["q2"] in ("2", "3")]
    same = [key[c]["VNS"] for c in cs2 if consensus[c]["q2"] == "1"]
    out["auc_vns_q2"] = auc(changed, same)
    say(f"  VNS vs Q2 (n={len(cs2)}): changed/absent(2/3) n={len(changed)} mean VNS={mean(changed):.2f} | "
        f"same(1) n={len(same)} mean VNS={mean(same):.2f} | AUC={out['auc_vns_q2']:.3f}")

    say("\n  CATEGORY BEHAVIOURAL PROFILES (row %, consensus subset)")
    out["profiles"] = {}
    for q in QS:
        cs = subset(q)
        say(f"\n  {q.upper()} by framework label:\n    {'label':<6} {'1':>6} {'2':>6} {'3':>6}   n")
        for lab in ["PB", "LSC", "VS", "RR"]:
            rows = [consensus[c][q] for c in cs if key[c]["label"] == lab]
            if not rows:
                continue
            cnt = Counter(rows)
            pct = {o: cnt.get(o, 0) / len(rows) * 100 for o in "123"}
            out["profiles"].setdefault(lab, {})[q] = pct
            say(f"    {lab:<6} " + " ".join(f"{pct[o]:>5.1f}%" for o in "123") + f"   {len(rows)}")

    both = [c for c in codes if consensus[c].get("q1") and consensus[c].get("q3")]
    vs_items = [c for c in both if key[c]["label"] == "VS"]
    pure = [c for c in vs_items if consensus[c]["q1"] == "3" and consensus[c]["q3"] == "1"]
    out["pure_split_beliefs"] = (len(pure), len(vs_items))
    if vs_items:
        say(f"\n  Pure split beliefs (V.S. with Q1=no mention and Q3=committal): "
            f"{len(pure)}/{len(vs_items)} = {len(pure) / len(vs_items) * 100:.1f}%")

    q3c = [c for c in codes if consensus[c].get("q3")]
    agree = sum(1 for c in q3c if key[c]["shortcut_blind"] == (consensus[c]["q3"] == "1"))
    pos = [c for c in q3c if key[c]["shortcut_blind"]]
    tp = sum(1 for c in pos if consensus[c]["q3"] == "1")
    out["judge_vs_human_q3"] = {"agree": agree, "n": len(q3c), "committal_tp": tp, "judge_committal": len(pos)}
    say(f"\n  Judge committed-answer label vs human Q3: agreement {agree}/{len(q3c)} = "
        f"{agree / len(q3c) * 100:.1f}%; judge-committal items with a direct human answer: {tp}/{len(pos)}")

    say("\n" + "=" * 60 + "\n3. CS x Q3 (descriptive only)\n" + "=" * 60)
    cs3 = subset("q3")
    for opt, name in [("1", "committal"), ("2", "hedged"), ("3", "no answer")]:
        vals = [key[c]["CS"] for c in cs3 if consensus[c]["q3"] == opt]
        say(f"  Q3={opt} ({name:<9}) n={len(vals):>3}  mean CS={mean(vals):.2f}")

    full = [c for c in codes if all(consensus[c].get(q) for q in QS)]
    conf = defaultdict(int)
    hit = 0
    for c in full:
        q1, q2, q3 = (consensus[c][q] for q in QS)
        human = "PB" if q1 == "3" else "LSC" if q2 == "1" else "RR" if q3 == "3" else "VS"
        conf[(key[c]["label"], human)] += 1
        hit += human == key[c]["label"]
    if full:
        say(f"\n  (reference only) text-level composed 4-way agreement: {hit / len(full) * 100:.1f}% "
            f"(n={len(full)}); internal-signal distinctions are not recoverable from text by design.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations_a")
    ap.add_argument("annotations_b")
    ap.add_argument("adjudicated", nargs="?", default=None)
    ap.add_argument("--legacy-labels", action="store_true", help="use the deprecated v1 labels")
    ap.add_argument("--disagreements", default=None, help="write the disagreement CSV here")
    a = ap.parse_args()
    analyze(a.annotations_a, a.annotations_b, a.adjudicated, legacy=a.legacy_labels,
            disagreements_csv=a.disagreements)


if __name__ == "__main__":
    main()
