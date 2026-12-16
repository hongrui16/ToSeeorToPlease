"""Command-line interface.

    vse run    --model <registry name> [--hf-path HF_ID] [--n N] [--out DIR]
    vse judge  <results_dir_or_file> [--backend llm|rule] [--judge-model HF_ID]
    vse report <results_dir> [--models ...] [--condition blind|noise] [--tau-lad 1.5] [--tau-vns 1.0]
    vse models
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import taxonomy


def _cmd_models(args):
    from .models import REGISTRY
    print(f"{'name':<22}{'size':<11}{'in paper':<10}checkpoint")
    for name, spec in REGISTRY.items():
        print(f"{name:<22}{spec.size:<11}{'yes' if spec.in_paper else 'no':<10}{spec.hf_path}")


def _cmd_run(args):
    from . import data
    from .models import load_model
    from .pipeline import run_model

    all_items = data.load_eval_set(args.eval_set)
    items = data.select(all_items, n=args.n, datasets=args.datasets, start=args.start, end=args.end)
    print(f"[vse] {len(items)} samples; model={args.model}"
          + (f" ({args.hf_path})" if args.hf_path else ""))
    name = args.name or args.model
    overrides = {}
    if args.load_in_4bit:
        overrides["load_in_4bit"] = True
    model = load_model(args.model, hf_path=args.hf_path, **overrides)
    out = run_model(model, name, items, all_items, args.out, image_root=args.image_root,
                    anchor_mode=args.anchors, anchor_overrides_path=args.anchor_file,
                    max_new_tokens=args.max_new_tokens)
    model.unload()
    print(f"[vse] wrote {out} (provisional rule-based labels)")
    if args.judge == "llm":
        _judge_file(out, "llm", args.judge_model, not args.judge_full_precision)
    print(f"[vse] next: vse judge {out}   then   vse report {args.out}")


def _judge_file(path, backend, judge_model, load_in_4bit, blind_twoway=False):
    from .judge import judge_records
    with open(path) as f:
        recs = json.load(f)
    judge_records(recs, backend=backend, model_id=judge_model, load_in_4bit=load_in_4bit,
                  blind_twoway=blind_twoway)
    with open(path, "w") as f:
        json.dump(recs, f, indent=2)
    print(f"[vse] judged {len(recs)} records in {path} ({backend})")


def _cmd_judge(args):
    if os.path.isdir(args.target):
        paths = sorted(taxonomy.discover_results(args.target).values())
        if args.models:
            paths = [p for p in paths if os.path.basename(p)[: -len("_results.json")] in args.models]
    else:
        paths = [args.target]
    for p in paths:
        _judge_file(p, args.backend, args.judge_model, not args.full_precision, args.blind_twoway)


def _cmd_report(args):
    models = args.models
    if models is None and args.paper_cohort:
        models = taxonomy.PAPER_COHORT
    print(taxonomy.taxonomy_table(args.results_dir, models, args.condition, args.tau_lad, args.tau_vns,
                                  include_v1=args.show_deprecated))


def build_parser() -> argparse.ArgumentParser:
    from .data import DEFAULT_EVAL_SET
    from .judge import DEFAULT_JUDGE
    p = argparse.ArgumentParser(prog="vse", description="Visual-sycophancy diagnostics for VLMs "
                                "(To See or To Please, arXiv:2603.18373, v6 decomposition).")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("models", help="list registered models")
    m.set_defaults(func=_cmd_models)

    r = sub.add_parser("run", help="4-condition generation + LAD/VNS/CS for one model (GPU)")
    r.add_argument("--model", required=True, help="registry name (see `vse models`)")
    r.add_argument("--hf-path", default=None, help="override the checkpoint (same wrapper family)")
    r.add_argument("--name", default=None, help="name used in the output file (default: --model)")
    r.add_argument("--n", type=int, default=None, help="only the first N samples")
    r.add_argument("--datasets", nargs="+", default=None, choices=["gqa", "vqav2", "aokvqa", "pope"])
    r.add_argument("--start", type=int, default=0, help="first sample index (inclusive)")
    r.add_argument("--end", type=int, default=None, help="last sample index (exclusive)")
    r.add_argument("--out", default="runs", help="output directory")
    r.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    r.add_argument("--image-root", default=None, help="image folder (default data/images or $VSE_IMAGE_ROOT)")
    r.add_argument("--anchors", choices=["six", "paper"], default="six",
                   help="six: max over the six refusal anchors (definition in the paper); paper: the "
                        "two-anchor speed-up + pre-found anchors used for the released results")
    r.add_argument("--anchor-file", default=os.path.join(os.path.dirname(DEFAULT_EVAL_SET),
                                                         "paper_prefound_anchors.json"))
    r.add_argument("--max-new-tokens", type=int, default=256)
    r.add_argument("--load-in-4bit", action="store_true", help="load the VLM in 4-bit NF4")
    r.add_argument("--judge", choices=["rule", "llm"], default="rule",
                   help="labels written after the run (rule: provisional; llm: run the LLM judge now)")
    r.add_argument("--judge-model", default=DEFAULT_JUDGE)
    r.add_argument("--judge-full-precision", action="store_true")
    r.set_defaults(func=_cmd_run)

    j = sub.add_parser("judge", help="label responses (three-way black-image label, correctness, "
                                     "two-way noise / unrelated-image labels)")
    j.add_argument("target", help="a results directory or a single <model>_results.json")
    j.add_argument("--models", nargs="+", default=None)
    j.add_argument("--backend", choices=["llm", "rule"], default="llm",
                   help="llm: open LLM judge (paper); rule: keyword approximation, no GPU")
    j.add_argument("--judge-model", default=DEFAULT_JUDGE,
                   help="HF chat model used as judge (paper: Llama-3.1-70B-Instruct, 4-bit)")
    j.add_argument("--full-precision", action="store_true", help="do not quantise the judge")
    j.add_argument("--blind-twoway", action="store_true",
                   help="also compute the deprecated two-way black-image label of arXiv v5")
    j.set_defaults(func=_cmd_judge)

    rep = sub.add_parser("report", help="taxonomy table from results files (CPU)")
    rep.add_argument("results_dir")
    rep.add_argument("--models", nargs="+", default=None)
    rep.add_argument("--paper-cohort", action="store_true",
                     help="only the nine models pooled in the paper (without Llama-3.2-90B)")
    rep.add_argument("--condition", choices=["blind", "noise"], default="blind")
    rep.add_argument("--tau-lad", type=float, default=taxonomy.TAU_LAD)
    rep.add_argument("--tau-vns", type=float, default=taxonomy.TAU_VNS)
    rep.add_argument("--show-deprecated", action="store_true",
                     help="add the V.S. share under the deprecated v1 rule (CS > 0)")
    rep.set_defaults(func=_cmd_report)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
