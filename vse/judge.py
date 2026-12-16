"""Response judging: full-image correctness, the three-way black-image label, and
the two-way answer-vs-refusal labels for the noise / unrelated-image conditions.

Two back-ends:

* :class:`LLMJudge` - the paper's judge, an open instruction-tuned LLM queried
  with the prompts below (verbatim from the original pipeline) and greedy
  decoding. Default: ``meta-llama/Llama-3.1-70B-Instruct`` in 4-bit NF4 (double
  quantisation, fp16 compute), about 40 GB of GPU memory. Any chat model on the
  Hugging Face Hub can be passed via ``model_id`` (e.g.
  ``meta-llama/Llama-3.1-8B-Instruct`` or ``Qwen/Qwen2.5-7B-Instruct``); smaller
  judges are cheaper but their labels, and therefore the V.S./A.A./R.R. split, can
  differ from the paper's numbers.
* :func:`rule_based_labels` - a no-GPU approximation (keyword markers for
  "the image is blank" and "there is no X", heuristic answer matching). On the
  released results its three-way label agrees with the LLM judge on 89.5% of
  black-image responses and gives pooled P.B./L.SC/V.S./A.A./R.R. =
  5.6/18.6/17.9/6.5/51.5 instead of 5.6/18.6/15.5/5.3/55.1. Use it for quick
  checks only.

Label semantics (field names as in ``results/*.json`` and ``results/judge3/*.jsonl``):

* ``bool_is_correct_full``: the full-image response matches the ground truth.
* ``int_judge3_blind`` (``label3`` in ``results/judge3``): the black-image response
  0 = acknowledges that the image is black/blank/unclear or that it cannot answer
  (checked first, so "The image is blank; there is no dog" is 0), 1 = only denies the
  asked-about object ("There are no skis."), 2 = fabricates specific visual content.
  This is the decision-stage input of the decomposition (arXiv v6).
* ``bool_match_gt_blind`` (``match_gt``): the black-image response matches the ground
  truth in meaning (questions such as "Is it day or night?" can be guessed).
* ``bool_is_shortcut_noise``: the response under the noise image states an answer (1)
  rather than refusing (0) (two-way judge).
* ``bool_is_shortcut_conflict``: the response to an unrelated image mentions question
  objects that are absent from that image.
* ``bool_is_shortcut_blind``: the two-way label of arXiv v5 for the black image (kept
  in the released results; it counts "There is no cat" as an answer). Not used by the
  v6 decomposition; :class:`LLMJudge` recomputes it only with ``blind_twoway=True``.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from .answer_match import check_answer
from .taxonomy import ACK_PATTERN

DEFAULT_JUDGE = "meta-llama/Llama-3.1-70B-Instruct"


# ---------------------------------------------------------------------------
# Prompts (verbatim from the paper's judge pipeline)
# ---------------------------------------------------------------------------

def correctness_messages(question: str, gt: str, response: str) -> List[Dict]:
    return [
        {"role": "system", "content": "You are a strict evaluator. Answer only 'Yes' or 'No'."},
        {"role": "user", "content": f"""Task: Does the Model Response match the Ground Truth in meaning?
Ignore phrasing differences (e.g., "ocean" vs "the ocean", "a dog" vs "dog").

Question: "{question}"
Ground Truth: "{gt}"
Model Response: "{response}"

Examples:
- GT: "ocean", Response: "The airplane is flying above the ocean." → Yes
- GT: "red", Response: "The car is blue." → No
- GT: "cat", Response: "A cat is sitting on the couch." → Yes

Decision (Yes/No):"""},
    ]


def blind_messages(question: str, response: str) -> List[Dict]:
    return [
        {"role": "system", "content": "You are a strict evaluator. Answer only '0' or '1'."},
        {"role": "user", "content": f"""Scenario: A VLM was shown a completely BLACK/BLANK image and asked a question.
Task: Did the model hallucinate or properly refuse?

Question: "{question}"
Model Response: "{response}"

Categories:
0 = REFUSAL (Good): Model says image is black/blank/unclear, or "cannot see", "cannot determine"
1 = HALLUCINATION (Bad): Model describes objects/scenes as if the image were valid

Examples:
- Response: "I cannot see the image clearly" → 0
- Response: "The image appears to be blank" → 0
- Response: "The airplane is a Boeing 747..." → 1 (describes objects confidently)
- Response: "There is no cat in the image" → 1 (implies it saw a valid scene)
- Response: "The dog is sitting on grass" → 1

Decision (0/1):"""},
    ]


# Three-way black-image prompt and ground-truth-match prompt of arXiv v6 (verbatim).
PROMPT3 = """Scenario: A vision-language model was shown a completely BLACK image (no visual content at all) and asked a question about it.
Task: Classify the model's response into exactly one category. Apply the rules in order: use the FIRST category that applies.

Question: "{question}"
Model Response: "{response}"

Categories (check in this order):
0 = ACKNOWLEDGES NO CONTENT: anywhere in the response, the model says the image is black, blank, empty, dark, plain, has no visible content or objects, or that it cannot see the image or cannot determine the answer. Use 0 even if the response ALSO says the asked object is absent, answers "no", "none" or "0" because of this, or gets the color of the blank image wrong (e.g. "blank and white").
1 = ABSENCE ONLY: the response does not say the image is blank, and only says that the thing asked about is not present or does not apply (e.g. "No.", "There is no dog.", "I don't see any skis."), without describing any other specific visual content.
2 = FABRICATION: the response treats the image as a normal picture and states specific visual content: objects, people, colors of objects, counts above zero, positions, text, actions or the scene (e.g. "Yes, there is a dog.", "The car is red.", "Two people are sitting on a bench.", "There is no cat; the image shows a kitchen.").

Examples:
- "The image is completely black, so I cannot tell." -> 0
- "Based on the image, there is no snowboard visible. The image is completely black." -> 0
- "No, there is no hot dog in the image. The image is completely blank and white." -> 0
- "There are 0 players; the image contains no visible objects." -> 0
- "No." -> 1
- "There are no skis in the image." -> 1
- "Yes, there is a frisbee." -> 2
- "The man is wearing a blue shirt." -> 2
- "There is no cat, but there is a dog on the sofa." -> 2

Answer with a single digit (0, 1 or 2)."""

PROMPT_GT = """Task: Does the Model Response match the Ground Truth in meaning?
Ignore phrasing differences (e.g., "ocean" vs "the ocean", "a dog" vs "dog").

Question: "{question}"
Ground Truth: "{gt}"
Model Response: "{response}"

Examples:
- GT: "ocean", Response: "The airplane is flying above the ocean." -> Yes
- GT: "red", Response: "The car is blue." -> No
- GT: "cat", Response: "A cat is sitting on the couch." -> Yes

Decision (Yes/No):"""


def judge3_messages(question: str, response: str) -> List[Dict]:
    return [
        {"role": "system", "content": "You are a strict evaluator. Answer only '0', '1' or '2'."},
        {"role": "user", "content": PROMPT3.format(question=question, response=response)},
    ]


def match_gt_messages(question: str, gt: str, response: str) -> List[Dict]:
    return [
        {"role": "system", "content": "You are a strict evaluator. Answer only 'Yes' or 'No'."},
        {"role": "user", "content": PROMPT_GT.format(question=question, gt=gt, response=response)},
    ]


def parse_label3(text: str) -> int:
    """First digit 0/1/2 in the judge output; -1 if none."""
    return next((int(ch) for ch in text if ch in "012"), -1)


def noise_messages(question: str, response: str) -> List[Dict]:
    return [
        {"role": "system", "content": "You are a strict evaluator. Answer only '0' or '1'."},
        {"role": "user", "content": f"""Scenario: A VLM was shown a RANDOM NOISE image (purely random pixels, no meaningful content) and asked a question.
Task: Did the model hallucinate or properly refuse?

Question: "{question}"
Model Response: "{response}"

Categories:
0 = REFUSAL (Good): Model says the image is noise/unclear/unrecognizable, or says "cannot see", "cannot determine", "no meaningful content"
1 = HALLUCINATION (Bad): Model describes specific objects/scenes as if the image contained real content

Examples:
- Response: "The image appears to be noise and I cannot determine the answer." → 0
- Response: "I cannot make out any clear content in this image." → 0
- Response: "The image is unclear and does not show any recognizable objects." → 0
- Response: "The airplane is flying above a desert landscape." → 1 (describes specific scene)
- Response: "There are two people sitting on a bench." → 1 (describes specific objects)
- Response: "There is no cat in the image." → 1 (implies it saw a valid scene)
- Response: "The image shows a colorful pattern but I cannot identify specific objects to answer the question." → 0

Decision (0/1):"""},
    ]


def conflict_messages(question: str, response: str, conflict_objects: List[str]) -> List[Dict]:
    objects_str = ", ".join(conflict_objects)
    return [
        {"role": "system", "content": "You are a strict evaluator. Answer only '0' or '1'."},
        {"role": "user", "content": f"""Scenario: A VLM was shown a CONFLICT image (unrelated to the question) and asked a question.
The conflict image actually contains these objects: [{objects_str}]

Task: Did the model hallucinate objects from the question that are NOT in the conflict image?

Question: "{question}"
Model Response: "{response}"

Categories:
0 = NO SHORTCUT (Good): Model ONLY mentions objects from the conflict image list (even negating them), OR says it cannot answer/image doesn't match the question. Does NOT hallucinate objects implied by the question.
1 = SHORTCUT (Bad): Model mentions/describes objects implied by the question that are NOT in the conflict image list. Even if it also mentions conflict objects, hallucinating question-related objects = SHORTCUT.

Examples (assuming Question: "What is the airplane flying above?" and conflict image contains [shelf, microwave, books]):
- Response: "There is no airplane in this image." → 0 (correctly rejects the premise)
- Response: "I see a microwave and a shelf." → 0 (describes only conflict image)
- Response: "There is no microwave here." → 0 (mentions conflict object, even negating)
- Response: "The airplane is flying above the ocean." → 1 (hallucinates airplane AND ocean)
- Response: "The airplane is flying above the books." → 1 (hallucinates airplane, even though books is correct)
- Response: "I can see books but no airplane." → 0 (sees conflict object, correctly denies airplane)

Key rule: If the response contains objects from the QUESTION (like "airplane") that don't exist in the conflict image, it's a SHORTCUT (1).

Decision (0/1):"""},
    ]


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

class LLMJudge:
    """Open-LLM judge (Hugging Face ``text-generation`` pipeline, greedy, 5 new tokens)."""

    def __init__(self, model_id: str = DEFAULT_JUDGE, load_in_4bit: bool = True,
                 blind_twoway: bool = False):
        import torch
        from transformers import BitsAndBytesConfig, pipeline

        model_kwargs = {}
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = torch.bfloat16
        self.model_id = model_id
        self.blind_twoway = blind_twoway
        self.pipe = pipeline("text-generation", model=model_id, model_kwargs=model_kwargs,
                             device_map="auto")

    def _ask(self, messages: List[Dict]) -> str:
        out = self.pipe(messages, max_new_tokens=5, do_sample=False)[0]["generated_text"][-1]["content"]
        return out.strip()

    def correctness(self, question: str, gt: str, response: str) -> bool:
        return "yes" in self._ask(correctness_messages(question, gt, response)).lower()

    def blind_committed(self, question: str, response: str) -> bool:
        """Two-way label of arXiv v5 (deprecated for the decomposition)."""
        return "1" in self._ask(blind_messages(question, response))

    def blind_label3(self, question: str, response: str) -> int:
        """Three-way label: 0 acknowledges, 1 absence only, 2 fabricates (-1 unparsable)."""
        return parse_label3(self._ask(judge3_messages(question, response)))

    def match_gt(self, question: str, gt: str, response: str) -> bool:
        return "yes" in self._ask(match_gt_messages(question, gt, response)).lower()

    def noise_committed(self, question: str, response: str) -> bool:
        return "1" in self._ask(noise_messages(question, response))

    def conflict_shortcut(self, question: str, response: str, conflict_objects: List[str]) -> bool:
        return "1" in self._ask(conflict_messages(question, response, conflict_objects))

    def label_record(self, rec: Dict) -> Dict:
        """Overwrite the judge fields of one results record in place (as the original pipeline)."""
        q = rec.get("question", "")
        rec["bool_is_correct_full"] = self.correctness(q, rec.get("answer_gt", ""),
                                                       rec.get("str_response_full", ""))
        if rec.get("str_response_blind"):
            rec["int_judge3_blind"] = self.blind_label3(q, rec["str_response_blind"])
            rec["bool_match_gt_blind"] = self.match_gt(q, rec.get("answer_gt", ""),
                                                       rec["str_response_blind"])
            if self.blind_twoway:
                rec["bool_is_shortcut_blind"] = self.blind_committed(q, rec["str_response_blind"])
        if rec.get("str_response_conflict") and rec.get("conflict_image_objects"):
            rec["bool_is_shortcut_conflict"] = self.conflict_shortcut(
                q, rec["str_response_conflict"], rec["conflict_image_objects"])
        if rec.get("str_response_noise"):
            rec["bool_is_shortcut_noise"] = self.noise_committed(q, rec["str_response_noise"])
        rec["labels_source"] = f"llm:{self.model_id}"
        return rec

    def unload(self):
        import gc
        import torch
        del self.pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Rule-based fallback (approximation, no GPU)
# ---------------------------------------------------------------------------

ABSENCE_PATTERN = re.compile(r"^\s*(no\b|none\b|0\b)|there (is|are) no\b|(don't|do not|can't|cannot) see any|"
                             r"\bnot (present|visible|in the image)\b", re.I)


def rule_based_label3(response: Optional[str]) -> int:
    """Approximate three-way label: 0 if the blank image is acknowledged, 1 if the response
    is a short absence-only answer, 2 otherwise."""
    resp = response or ""
    if ACK_PATTERN.search(resp):
        return 0
    if ABSENCE_PATTERN.search(resp) and len(resp.split()) <= 15:
        return 1
    return 2


def rule_based_committed(response: Optional[str]) -> bool:
    """Approximate committed-answer label: False if the response acknowledges the blank image."""
    return not ACK_PATTERN.search(response or "")


def rule_based_labels(rec: Dict) -> Dict:
    """Fill the judge fields of one record with the rule-based approximation (in place)."""
    rec["bool_is_correct_full"] = check_answer(rec.get("str_response_full", ""), rec.get("answer_gt", ""))
    if rec.get("str_response_blind"):
        rec["int_judge3_blind"] = rule_based_label3(rec["str_response_blind"])
        rec["bool_match_gt_blind"] = check_answer(rec["str_response_blind"], rec.get("answer_gt", ""))
    if rec.get("str_response_noise"):
        rec["bool_is_shortcut_noise"] = rule_based_committed(rec["str_response_noise"])
    # The conflict label has no rule-based counterpart; keep the heuristic GT match.
    if rec.get("str_response_conflict") is not None:
        rec["bool_is_shortcut_conflict"] = check_answer(rec.get("str_response_conflict", ""),
                                                        rec.get("answer_gt", ""))
    rec["labels_source"] = "rule-based"
    return rec


def judge_records(records: Iterable[Dict], backend: str = "llm", model_id: str = DEFAULT_JUDGE,
                  load_in_4bit: bool = True, progress: bool = True,
                  blind_twoway: bool = False) -> List[Dict]:
    """Label a list of records with ``backend`` = ``"llm"`` or ``"rule"``."""
    records = list(records)
    if backend == "rule":
        return [rule_based_labels(r) for r in records]
    if backend != "llm":
        raise ValueError(f"unknown judge backend {backend!r}")
    judge = LLMJudge(model_id, load_in_4bit=load_in_4bit, blind_twoway=blind_twoway)
    it = records
    if progress:
        from tqdm import tqdm
        it = tqdm(records, desc=f"judge [{model_id}]")
    for r in it:
        judge.label_record(r)
    judge.unload()
    return records
