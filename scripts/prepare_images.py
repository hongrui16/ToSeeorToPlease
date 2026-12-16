"""Rebuild the evaluation image folder (907 JPEG files, ~45 MB) from the source datasets.

Images are not redistributed in this repository. This script downloads the
source datasets from the Hugging Face Hub (the same loaders as the original
data-preparation code) and writes ``<dataset>_<image_id>.jpg`` files for every
item of ``data/eval_set.jsonl``:

* GQA     ``lmms-lab/GQA`` (config ``testdev_balanced_images``, split testdev), by ``imageId``
* VQAv2   ``lmms-lab/VQAv2`` (validation, streamed), by question id
* A-OKVQA ``HuggingFaceM4/A-OKVQA`` (validation, streamed), by question id
* POPE    ``lmms-lab/POPE`` (test, streamed), by row id

Images are converted to RGB and saved with PIL's default JPEG settings, as in the
original pipeline. ``--verify`` compares the files with ``data/image_manifest.json``
(SHA-256 of the files used for the paper); byte-level differences can come from a
different Pillow/libjpeg version and do not by themselves mean different content.

Usage:
    python scripts/prepare_images.py [--out data/images] [--datasets gqa vqav2 aokvqa pope] [--verify]
"""

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vse.data import DEFAULT_EVAL_SET, DEFAULT_IMAGE_ROOT, load_eval_set  # noqa: E402


def save_rgb(image, path):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(path)


def prepare_gqa(items, out):
    from datasets import load_dataset
    need = {it["source"]["imageId"]: it["image_file"] for it in items}
    todo = {k: v for k, v in need.items() if not os.path.exists(os.path.join(out, v))}
    if not todo:
        return 0
    ds = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev")
    n = 0
    for row in ds:
        if row["id"] in todo:
            save_rgb(row["image"], os.path.join(out, todo.pop(row["id"])))
            n += 1
            if not todo:
                break
    if todo:
        print(f"[gqa] {len(todo)} images not found: {list(todo)[:5]} ...")
    return n


def _stream(items, out, hf_id, split, key_fn, name, config=None):
    """Stream a dataset and save the rows whose key_fn(row, idx) is needed."""
    from datasets import load_dataset
    need = {}
    for it in items:
        need.setdefault(it["_key"], it["image_file"])
    todo = {k: v for k, v in need.items() if not os.path.exists(os.path.join(out, v))}
    if not todo:
        return 0
    ds = load_dataset(hf_id, config, split=split, streaming=True) if config else \
        load_dataset(hf_id, split=split, streaming=True)
    n = 0
    for idx, row in enumerate(ds):
        k = key_fn(row, idx)
        if k in todo:
            save_rgb(row["image"], os.path.join(out, todo.pop(k)))
            n += 1
            if not todo:
                break
    if todo:
        print(f"[{name}] {len(todo)} images not found: {list(todo)[:5]} ...")
    return n


def prepare_vqav2(items, out):
    for it in items:
        it["_key"] = str(it["source"]["question_id"])
    return _stream(items, out, "lmms-lab/VQAv2", "validation", lambda r, i: str(r.get("question_id")), "vqav2")


def prepare_aokvqa(items, out):
    for it in items:
        it["_key"] = (it["source"]["question_id"], it["source"]["row_index"])
    return _stream(items, out, "HuggingFaceM4/A-OKVQA", "validation",
                   lambda r, i: (r.get("question_id"), i), "aokvqa")


def prepare_pope(items, out):
    for it in items:
        it["_key"] = str(it["source"]["row_id"])
    return _stream(items, out, "lmms-lab/POPE", "test", lambda r, i: str(r.get("id")), "pope")


PREPARERS = {"gqa": prepare_gqa, "vqav2": prepare_vqav2, "aokvqa": prepare_aokvqa, "pope": prepare_pope}


def verify(items, out, manifest_path):
    with open(manifest_path) as f:
        manifest = json.load(f)
    files = sorted({it["image_file"] for it in items})
    missing = [fn for fn in files if not os.path.exists(os.path.join(out, fn))]
    same = 0
    for fn in files:
        p = os.path.join(out, fn)
        if os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == manifest[fn]["sha256"]:
            same += 1
    print(f"[verify] {len(files)} files expected, {len(missing)} missing, "
          f"{same} byte-identical to the paper's files")
    return not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    ap.add_argument("--out", default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--datasets", nargs="+", default=list(PREPARERS), choices=list(PREPARERS))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    items = load_eval_set(args.eval_set)
    for name in args.datasets:
        sub = [it for it in items if it["dataset"] == name]
        n = PREPARERS[name](sub, args.out)
        print(f"[{name}] {len(sub)} items, {n} new images written to {args.out}")
    if args.verify:
        ok = verify([it for it in items if it["dataset"] in args.datasets], args.out,
                    os.path.join(os.path.dirname(args.eval_set), "image_manifest.json"))
        sys.stdout.flush()
        # datasets' streaming threads can crash the interpreter at shutdown; exit hard
        os._exit(0 if ok else 1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
