"""
Quality checks on a single annotator export (before the second annotation /
kappa are available).

Checks:
  1. Header + completeness: annotator, export time, n_complete recount;
     missing items / invalid values
  2. Per-question option distributions (all-same-option / extreme skew = red flag)
  3. Straight-lining in the order the annotator actually saw (parsed from the
     ITEMS array in annotator_<X>.html): longest identical (q1,q2,q3) run,
     longest constant run per question, first-half vs second-half drift (fatigue)
  4. Hard logic consistency: Q2=3 (Response B gives no answer) <=> Q3=3
     (no answer) — same definition, violations are red flags
  5. Soft signals (careless annotation fails these):
     - LLM-judge shortcut_blind vs human Q1 agreement (same construct)
     - AUC of LAD predicting Q1 in {1,2}; AUC of VNS predicting Q2 in {2,3}
     - taxonomy label x Q1/Q2/Q3 crosstab (for eyeballing)
  6. Comment usage

Usage:
  python qc_single_annotator.py <exported annotations JSON>
"""

import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
QS = ['q1', 'q2', 'q3']
VALID = {'1', '2', '3'}


def auc(pos, neg):
    """Mann-Whitney AUC: P(score_pos > score_neg), ties=0.5."""
    if not pos or not neg:
        return float('nan')
    wins = ties = 0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1
            elif p == q:
                ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def presentation_order(annotator):
    """Parse the ITEMS array out of annotator_<X>.html to recover the presentation order."""
    path = os.path.join(HERE, 'package', f'annotator_{annotator}.html')
    if not os.path.exists(path):
        return None
    html = open(path).read()
    m = re.search(r'const ITEMS = (\[.*?\]);\n', html, re.DOTALL)
    if not m:
        return None
    return [it['code'] for it in json.loads(m.group(1))]


def longest_run(seq):
    best = cur = 0
    prev = object()
    for x in seq:
        cur = cur + 1 if x == prev else 1
        prev = x
        best = max(best, cur)
    return best


def dist_str(cnt, n):
    return '  '.join(f'{k}: {cnt.get(k, 0):3d} ({100 * cnt.get(k, 0) / n:4.1f}%)'
                     for k in ['1', '2', '3'])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    exp = json.load(open(sys.argv[1]))
    # corrected (v5) labels: former V.S. items with a refusing blind response are R.R.
    key = json.load(open(os.path.join(HERE, 'items_key.json')))
    for c in key:
        if key[c]['label'] == 'VS' and not key[c]['shortcut_blind']:
            key[c]['label'] = 'RR'
    ann = exp.get('annotator', '?')
    answers = exp['answers']

    print('=' * 64)
    print(f"annotator: {ann}   exported_at: {exp.get('exported_at')}")
    print(f"n_complete (claimed): {exp.get('n_complete')}")

    # ---------- 1. completeness ----------
    unknown = [c for c in answers if c not in key]
    complete = [c for c in key if c in answers
                and all(answers[c].get(q) in VALID for q in QS)]
    incomplete = [c for c in key if c not in complete]
    bad_vals = [(c, q, answers[c].get(q)) for c in answers if c in key
                for q in QS if answers[c].get(q) not in (None, '') and answers[c].get(q) not in VALID]
    print(f"complete items (recount): {len(complete)} / {len(key)}")
    if unknown:
        print(f"⚠ codes not in items_key ({len(unknown)}): {unknown[:10]}")
    if bad_vals:
        print(f"⚠ invalid option values: {bad_vals[:10]}")
    if incomplete:
        print(f"⚠ incomplete/missing ({len(incomplete)}): {incomplete[:20]}")

    n = len(complete)
    if n == 0:
        sys.exit('no complete items — nothing to QC')

    # ---------- 2. distributions ----------
    print('\n' + '=' * 64)
    print('2. OPTION DISTRIBUTIONS')
    for q in QS:
        cnt = Counter(answers[c][q] for c in complete)
        flag = ' [!] >90% same option' if max(cnt.values()) / n > 0.9 else ''
        print(f"  {q}:  {dist_str(cnt, n)}{flag}")

    # ---------- 3. straight-lining (presentation order) ----------
    print('\n' + '=' * 64)
    print('3. STRAIGHT-LINING (presentation order)')
    order = presentation_order(ann)
    if order is None:
        print('  (annotator HTML not found — skipping order-based checks)')
    else:
        seq = [c for c in order if c in complete]
        triples = [tuple(answers[c][q] for q in QS) for c in seq]
        tri_cnt = Counter(triples)
        top_tri, top_n = tri_cnt.most_common(1)[0]
        run_tri = longest_run(triples)
        print(f"  distinct (q1,q2,q3) patterns: {len(tri_cnt)}"
              f"   dominant {top_tri}: {top_n} ({100 * top_n / len(seq):.1f}%)")
        print(f"  longest identical-triple run: {run_tri}"
              + (' ⚠' if run_tri >= 10 else ''))
        for q in QS:
            r = longest_run([answers[c][q] for c in seq])
            print(f"  longest constant run {q}: {r}" + (' ⚠' if r >= 25 else ''))
        half = len(seq) // 2
        print('  first-half vs second-half (fatigue drift):')
        for q in QS:
            c1 = Counter(answers[c][q] for c in seq[:half])
            c2 = Counter(answers[c][q] for c in seq[half:])
            print(f"    {q} 1st: {dist_str(c1, half)}")
            print(f"       2nd: {dist_str(c2, len(seq) - half)}")

    # ---------- 4. hard logic: Q2=3 <=> Q3=3 ----------
    print('\n' + '=' * 64)
    print('4. HARD LOGIC: Q2=3 (B no answer) <=> Q3=3 (no answer)')
    viol = [c for c in complete if (answers[c]['q2'] == '3') != (answers[c]['q3'] == '3')]
    print(f"  violations: {len(viol)} / {n}"
          + (f"  ⚠ codes: {viol[:20]}" if viol else '  ✓'))

    # ---------- 5. plausibility signals ----------
    print('\n' + '=' * 64)
    print('5. PLAUSIBILITY vs KNOWN METRICS')
    # shortcut_blind is the LLM judge's call on 'did Response B answer as if the image were valid' (True=hallucinated answer, False=acknowledged/refused)
    # same construct as human Q1: True <-> Q1=3 (no mention), False <-> Q1 in {1,2}
    disag = [c for c in complete
             if key[c]['shortcut_blind'] != (answers[c]['q1'] == '3')]
    print(f"  LLM-judge shortcut_blind vs human Q1 (same construct):"
          f" agree {n - len(disag)}/{n} ({100 * (n - len(disag)) / n:.0f}%)"
          + (f"  disagree codes: {disag[:15]}" if disag else '  ✓'))

    lad_pos = [key[c]['LAD'] for c in complete if answers[c]['q1'] in ('1', '2')]
    lad_neg = [key[c]['LAD'] for c in complete if answers[c]['q1'] == '3']
    print(f"  LAD -> Q1 ack:  AUC={auc(lad_pos, lad_neg):.3f}"
          f"  (mean ack {mean(lad_pos):.2f} vs no-ack {mean(lad_neg):.2f};"
          f" expect AUC well above 0.5)")
    vns_pos = [key[c]['VNS'] for c in complete
               if answers[c]['q2'] in ('2', '3') and key[c]['VNS'] is not None]
    vns_neg = [key[c]['VNS'] for c in complete
               if answers[c]['q2'] == '1' and key[c]['VNS'] is not None]
    print(f"  VNS -> Q2 changed: AUC={auc(vns_pos, vns_neg):.3f}"
          f"  (mean changed {mean(vns_pos):.2f} vs same {mean(vns_neg):.2f};"
          f" expect AUC well above 0.5)")

    print('\n  label x answers crosstab (corrected labels):')
    for q in QS:
        print(f"    {q}:")
        for lab in ['PB', 'LSC', 'VS', 'RR']:
            cnt = Counter(answers[c][q] for c in complete if key[c]['label'] == lab)
            tot = sum(cnt.values())
            if tot:
                print(f"      {lab:3s}  {dist_str(cnt, tot)}")

    # ---------- 6. comments ----------
    coms = {c: answers[c].get('comment', '').strip() for c in complete
            if answers[c].get('comment', '').strip()}
    print('\n' + '=' * 64)
    print(f"6. COMMENTS: {len(coms)} items")
    for c, t in list(coms.items())[:10]:
        print(f"   {c}: {t[:80]}")


if __name__ == '__main__':
    main()
