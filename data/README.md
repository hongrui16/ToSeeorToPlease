# Evaluation data

## Files

| File | Content |
|---|---|
| `eval_set.jsonl` | the 1,000 evaluation items (one JSON object per line) |
| `image_manifest.json` | SHA-256 and size of each of the 907 image files used in the paper |
| `paper_prefound_anchors.json` | per-(sample, model) refusal anchors used by the paper runs' LAD speed-up (`vse run --anchors paper`) |
| `images/` | not in git; created by `scripts/prepare_images.py` |

### `eval_set.jsonl` fields

| Field | Description |
|---|---|
| `global_id` | `g_000000` … `g_000999`; key used in `results/*.json` |
| `index` | position in the set; the noise image of an item uses seed `42 + index` |
| `dataset`, `task` | `gqa`/spatial (250), `vqav2`/counting (150), `aokvqa`/complex (250), `pope`/hallucination (350) |
| `sample_id` | source question id as stored in `results/` (`sample_id`); some GQA ids are shared by several questions, so use `global_id` as the key |
| `image_id`, `image_file` | image key and file name (`<dataset>_<image_id>.jpg`); GQA questions can share an image (907 files for 1,000 items) |
| `question`, `answer` | question (sent to the model verbatim) and ground-truth short answer |
| `objects` | object tags of the image (Qwen2-VL-7B-Instruct listing, plus detector tags and the answer noun); used only to choose conflict partners |
| `source` | how to find the item in its Hugging Face source dataset (see below) |
| `conflict_global_id` | fixed conflict partner: another item whose object tags do not overlap the question/answer text |

Selection (as in the original loaders, streaming order of the Hugging Face datasets):
GQA testdev-balanced questions containing a spatial keyword (left, right, above, below, next to, behind,
front, where, side), first 250; VQAv2 validation "how many" questions, one per image, first 150;
A-OKVQA validation, first 250 (answer = first direct answer); POPE test split, first 350 rows (all from the
adversarial subset).

## Building the image folder

```bash
pip install datasets
python scripts/prepare_images.py --verify            # writes data/images/, checks hashes
python scripts/prepare_images.py --datasets pope     # one source only
```

Sources: `lmms-lab/GQA` (`testdev_balanced_images`), `lmms-lab/VQAv2` (validation), `HuggingFaceM4/A-OKVQA`
(validation), `lmms-lab/POPE` (test). The script downloads the GQA testdev image shard (~65 MB) and streams the other three
datasets until all items are found; it writes 907 JPEG files (~45 MB). In our test it reproduced all 907 files byte-identically
(Pillow 12.0). Pass `--image-root` to `vse run`, or set `VSE_IMAGE_ROOT`, to use another location.

## Licences of the source data

The questions, answers and images belong to the original datasets and are used under their terms;
this repository redistributes only identifiers, questions, short answers and derived object tags.

| Source | Images | Licence / terms |
|---|---|---|
| GQA (Hudson & Manning, 2019) | Visual Genome | GQA annotations: CC BY 4.0; Visual Genome images: CC BY 4.0 (images originate from Flickr / YFCC100M under their own licences) |
| VQAv2 (Goyal et al., 2017) | MS COCO val2014 | VQA annotations: CC BY 4.0; COCO images: Flickr terms of use |
| A-OKVQA (Schwenk et al., 2022) | MS COCO 2017 | A-OKVQA annotations: Apache 2.0; COCO images: Flickr terms of use |
| POPE (Li et al., 2023) | MS COCO val2014 | POPE annotations: MIT; COCO images: Flickr terms of use |

Please check the original dataset pages for the authoritative terms before redistributing images.
