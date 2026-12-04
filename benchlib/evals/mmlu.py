"""MMLU, 5-shot, scored by answer-letter log-likelihood (a fidelity task).

Copies EleutherAI lm-evaluation-harness's default ``mmlu`` task
(``lm_eval/tasks/mmlu/default/_default_template_yaml`` and the generated
per-subject yamls, commit ``d6de816``) run with ``--num_fewshot 5``, which is
Hendrycks et al.'s original 5-shot format (``hendrycks/test`` ``evaluate.py``,
commit ``4450500``) and the protocol of Dutta et al., "Accuracy is Not All You
Need" (flips between a model and its compressed variant).

Prompt (plain text, no chat template), per test item of subject ``s``::

    The following are multiple choice questions (with answers) about {s with _ -> space}.\\n\\n
    {dev[0] question.strip()}\\nA. {c0}\\nB. {c1}\\nC. {c2}\\nD. {c3}\\nAnswer: {letter}\\n\\n
    ... (dev[0..4], the first five rows of the subject's dev file, in file order)
    {test question.strip()}\\nA. {c0}\\nB. {c1}\\nC. {c2}\\nD. {c3}\\nAnswer:

lm-eval's ``fewshot_config: sampler: first_n`` takes ``dev[:5]``; the fewshot
split is not the test split, so no item is ever removed from the shot pool.
Target delimiter ``" "``, fewshot delimiter ``"\\n\\n"``; the four continuations
are ``" A"`` ``" B"`` ``" C"`` ``" D"`` and the prediction is their argmax
(first index on ties, like ``np.argmax``).

Request: one ``/v1/completions`` call per item with the text prompt,
``max_tokens: 1``, ``temperature: 0``, ``logprobs: 20``. The letter
log-probabilities are read from the top-20 alternatives of the first generated
position, which is what Hendrycks's script does (``top_logprobs[-1][" A"]``,
there with 100 alternatives). For a tokenizer where ``" A"`` is one token this
is exactly lm-eval's ``loglikelihood(context, " A")``. A letter missing from
the top 20 is recorded as absent (``null``): its log-probability is below the
20th alternative's (``floor_logprob``), so the argmax over the letters that are
present is exact. When all four are absent the item has no prediction and
scores wrong (``no_answer``); Hendrycks gives each absent letter ``-100``, which
picks ``A`` in that case and agrees everywhere else.

Token strings: the scored form is the spaced letter (``" A"``; the raw-vocab
spellings ``"ĠA"`` and ``"▁A"`` of the same token are accepted and recorded as
matched). The bare ``"A"`` token is a different continuation; its
log-probability is recorded separately (``bare_logprobs``) and never scored.

Per cell (``mmlu.completion.<subject>.<index:04d>``, index within the subject's
test file): predicted letter, label, the four letter log-probabilities (null if
absent), the matched token strings, the top-1 token, ``ok``. The full top-20
list goes to the run's outputs file. These letter log-probabilities feed flips
and answer-distribution KL against the original model, so they are stored
unrounded.

Requests are ordered by subject (alphabetical) and index, so each subject's
five-shot prefix is shared by consecutive requests (prefix caching).
``options["limit"]`` keeps the first N test items of every subject; default is
the full set (57 subjects, 14,042 items). Accuracy is reported micro (over
items; lm-eval's ``mmlu`` group aggregates with ``weight_by_size: True``, and
Hendrycks's "Average accuracy" is the same mean over all items, so micro is the
headline) and macro (mean of the 57 subject accuracies), with per-subject and
per-category (lm-eval's stem / humanities / social_sciences / other) results.

Dataset: Hendrycks's original release ``data.tar`` (Berkeley, unchanged since
2022-08-31), pinned by sha256 in ``benchlib/corpus/eval_pins/mmlu.json``
together with the sha256 of every dev and test CSV inside it. The 114 files are
extracted (by pinned name only, never ``extractall``) to
``<runtime>/corpus/evals/hendrycks_mmlu_data/`` and verified on every load.
lm-eval reads ``cais/mmlu`` on the HF hub, a parquet conversion of the same
CSVs; checked item for item (question, choices, answer, order) against
``cais/mmlu`` revision ``c30699e`` on 2026-11-13. The CSV is read with Python's
``csv`` module as verbatim strings (as ``cais/mmlu`` holds them), not with
Hendrycks's ``pandas.read_csv``, which turns choices like ``NA`` / ``None``
into NaN and numeric columns into floats.

Deviations from lm-eval (also listed in the protocol dict):

* scoring reads the top-20 alternatives of one generated token, not an
  echoed, teacher-forced continuation; identical when ``" A"`` is a single
  token in the top 20, otherwise handled as above;
* the engine tokenizes the text prompt with its own defaults (BOS etc.);
* lm-eval's default ``num_fewshot`` for ``mmlu`` is 0; this runs 5 shots
  (``--num_fewshot 5``, Hendrycks's default ``ntrain``);
* Hendrycks's header has a double space (``format_subject`` prefixes one) and
  does not strip the question, and his script drops shots for prompts over
  2,048 GPT-3 tokens; we follow lm-eval (single space, ``question.strip()``,
  no cropping);
* the request names the served model; a thinking policy does not apply
  (no chat template) and is only recorded.
"""
from __future__ import annotations

import csv
import hashlib
import io
import tarfile
from pathlib import Path

from benchlib.corpus import evals as E
from benchlib.evals.runner import (_cell, _fan_out, _post, _reused,
                                              _sample, _summary)

__all__ = ["MODES", "DATA_KEY", "SUBJECTS", "LETTERS", "CONTINUATIONS",
           "load_data", "description", "doc_to_text", "build_prompt",
           "items_for", "letter_scores", "run_scorer"]

MODES = ("completion",)
DATA_KEY = "mmlu-hendrycks-data"
EXTRACT_DIR = "hendrycks_mmlu_data"
LM_EVAL_COMMIT = "d6de81643928d653435c431bae19945d41d32520"
HENDRYCKS_COMMIT = "4450500f923c49f1fb1dd3d99108a0bd9717b660"
CAIS_MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
SHOTS = 5
TEST_ITEMS = 14042
LOGPROBS = 20
MAX_TOKENS = 1
LETTERS = ("A", "B", "C", "D")
TARGET_DELIMITER = " "
FEWSHOT_DELIMITER = "\n\n"
CONTINUATIONS = tuple(TARGET_DELIMITER + x for x in LETTERS)
#: Spellings of the scored spaced-letter token: decoded text, then the raw
#: byte-level-BPE and SentencePiece vocabulary forms some servers return.
SPACED_FORMS = ({x: (f" {x}", f"Ġ{x}", f"▁{x}") for x in LETTERS})
DESCRIPTION = ("The following are multiple choice questions (with answers) "
               "about {subject}.\n\n")
DOC_TO_TEXT = ("{{question.strip()}}\nA. {{choices[0]}}\nB. {{choices[1]}}\n"
               "C. {{choices[2]}}\nD. {{choices[3]}}\nAnswer:")

#: lm_eval/tasks/mmlu/_generate_configs.py SUBJECTS (subject -> category).
SUBJECTS = {
    "abstract_algebra": "stem", "anatomy": "stem", "astronomy": "stem",
    "business_ethics": "other", "clinical_knowledge": "other",
    "college_biology": "stem", "college_chemistry": "stem",
    "college_computer_science": "stem", "college_mathematics": "stem",
    "college_medicine": "other", "college_physics": "stem",
    "computer_security": "stem", "conceptual_physics": "stem",
    "econometrics": "social_sciences", "electrical_engineering": "stem",
    "elementary_mathematics": "stem", "formal_logic": "humanities",
    "global_facts": "other", "high_school_biology": "stem",
    "high_school_chemistry": "stem", "high_school_computer_science": "stem",
    "high_school_european_history": "humanities",
    "high_school_geography": "social_sciences",
    "high_school_government_and_politics": "social_sciences",
    "high_school_macroeconomics": "social_sciences",
    "high_school_mathematics": "stem",
    "high_school_microeconomics": "social_sciences",
    "high_school_physics": "stem", "high_school_psychology": "social_sciences",
    "high_school_statistics": "stem", "high_school_us_history": "humanities",
    "high_school_world_history": "humanities", "human_aging": "other",
    "human_sexuality": "social_sciences", "international_law": "humanities",
    "jurisprudence": "humanities", "logical_fallacies": "humanities",
    "machine_learning": "stem", "management": "other", "marketing": "other",
    "medical_genetics": "other", "miscellaneous": "other",
    "moral_disputes": "humanities", "moral_scenarios": "humanities",
    "nutrition": "other", "philosophy": "humanities",
    "prehistory": "humanities", "professional_accounting": "other",
    "professional_law": "humanities", "professional_medicine": "other",
    "professional_psychology": "social_sciences",
    "public_relations": "social_sciences",
    "security_studies": "social_sciences", "sociology": "social_sciences",
    "us_foreign_policy": "social_sciences", "virology": "other",
    "world_religions": "humanities",
}

DEVIATIONS = [
    "letter log-probabilities are read from the top-20 alternatives of one "
    "generated token (Hendrycks's method, there top-100), not lm-eval's echoed "
    "teacher-forced continuation; identical when ' X' is one token in the top "
    "20. A letter outside the top 20 is absent (below floor_logprob): the "
    "argmax over present letters is exact; all four absent = no prediction, "
    "scored wrong (Hendrycks's -100 rule would pick A)",
    "the engine tokenizes the text prompt with its own defaults (BOS etc.)",
    "5 shots (lm-eval --num_fewshot 5; Hendrycks's default ntrain); lm-eval's "
    "mmlu default num_fewshot is 0",
    "lm-eval formatting kept where Hendrycks differs: single space in the "
    "header (Hendrycks's format_subject adds a second), question.strip(), "
    "no shot cropping to 2,048 tokens",
    "data: Hendrycks's original data.tar CSVs read as verbatim strings, "
    "checked item for item against cais/mmlu (lm-eval's dataset)",
    "the request names the served model; a thinking policy does not apply",
]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def _members() -> dict:
    return E.FILES[DATA_KEY]["members"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_dir(runtime_dir=None) -> Path:
    return E.eval_dir(runtime_dir) / EXTRACT_DIR


def _extract(runtime_dir=None) -> Path:
    """Extract the pinned dev/test CSVs (by name, regular files only) from
    the verified archive; every extracted file is checked against its pin."""
    out = extract_dir(runtime_dir)
    members = _members()
    stale = [n for n, sha in members.items()
             if not (out / n).is_file() or _sha((out / n).read_bytes()) != sha]
    if not stale:
        return out
    with tarfile.open(E.path_for(DATA_KEY, runtime_dir)) as tar:
        for name in stale:
            member = tar.getmember(name)
            if not member.isreg():
                raise E.EvalDataError(f"{name}: not a regular file in the archive")
            data = tar.extractfile(member).read()
            if _sha(data) != members[name]:
                raise E.EvalDataError(f"{name}: sha256 {_sha(data)} does not "
                                      f"match the pinned {members[name]}")
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".csv.part")
            tmp.write_bytes(data)
            tmp.replace(path)
    return out


def _parse_csv(name: str, data: bytes) -> list:
    rows = []
    for n, rec in enumerate(csv.reader(io.StringIO(data.decode("utf-8"),
                                                   newline=""))):
        if len(rec) != 6 or rec[5] not in LETTERS:
            raise E.EvalDataError(f"{name} row {n}: expected question, four "
                                  f"choices and a letter, got {rec!r}")
        rows.append({"question": rec[0], "choices": rec[1:5], "answer": rec[5]})
    return rows


def load_data(runtime_dir=None) -> tuple[dict, dict]:
    """(dev, test): subject -> rows in file order, from the verified CSVs."""
    root = _extract(runtime_dir)
    dev, test = {}, {}
    for name, sha in sorted(_members().items()):
        data = (root / name).read_bytes()
        if _sha(data) != sha:
            raise E.EvalDataError(f"{root / name}: sha256 does not match the pin")
        _, split, fname = name.split("/")
        subject = fname[:-len(f"_{split}.csv")]
        (dev if split == "dev" else test)[subject] = _parse_csv(name, data)
    if sorted(dev) != sorted(SUBJECTS) or sorted(test) != sorted(SUBJECTS):
        raise E.EvalDataError("MMLU subjects differ from lm-eval's 57")
    if any(len(rows) < SHOTS for rows in dev.values()):
        raise E.EvalDataError(f"an MMLU dev file has fewer than {SHOTS} rows")
    total = sum(len(rows) for rows in test.values())
    if total != TEST_ITEMS:
        raise E.EvalDataError(f"MMLU test has {total} items, expected {TEST_ITEMS}")
    return dev, test


# ---------------------------------------------------------------------------
# prompt
# ---------------------------------------------------------------------------

def description(subject: str) -> str:
    return DESCRIPTION.format(subject=" ".join(subject.split("_")))


def doc_to_text(row: dict) -> str:
    c = row["choices"]
    return (f"{row['question'].strip()}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\n"
            f"D. {c[3]}\nAnswer:")


def build_prompt(subject: str, shots: list, row: dict) -> str:
    """lm-eval fewshot_context: description, then each shot as text +
    target delimiter + answer letter + fewshot delimiter, then the item."""
    return (description(subject)
            + "".join(doc_to_text(s) + TARGET_DELIMITER + s["answer"]
                      + FEWSHOT_DELIMITER for s in shots)
            + doc_to_text(row))


def items_for(dev: dict, test: dict, limit=None) -> list:
    """(cell id, subject, index, prompt, label) in subject then index order."""
    items = []
    for subject in sorted(test):
        shots = dev[subject][:SHOTS]
        rows = test[subject] if limit is None else test[subject][:limit]
        for i, row in enumerate(rows):
            items.append((f"mmlu.completion.{subject}.{i:04d}", subject, i,
                          build_prompt(subject, shots, row), row["answer"]))
    return items


def _body(model, prompt: str) -> dict:
    return {"model": model, "prompt": prompt, "max_tokens": MAX_TOKENS,
            "temperature": 0.0, "logprobs": LOGPROBS}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def top_logprobs_of(out) -> list | None:
    """The first generated position's alternatives as ``[[token, logprob]]``
    (highest first), from an OpenAI/vLLM completions response (``logprobs.
    top_logprobs[0]`` dict) or the chat-style ``logprobs.content`` list."""
    if not isinstance(out, dict):
        return None
    choice = (out.get("choices") or [{}])[0]
    lp = choice.get("logprobs") if isinstance(choice, dict) else None
    if not isinstance(lp, dict):
        return None
    pairs = None
    tops = lp.get("top_logprobs")
    if isinstance(tops, list) and tops and isinstance(tops[0], dict):
        pairs = [[str(t), float(v)] for t, v in tops[0].items()]
    content = lp.get("content")
    if pairs is None and isinstance(content, list) and content:
        alts = content[0].get("top_logprobs") or []
        pairs = [[str(a["token"]), float(a["logprob"])] for a in alts]
    if not pairs:
        return None
    pairs.sort(key=lambda p: -p[1])
    return pairs


def letter_scores(top: list, label: str) -> dict:
    """The per-cell verdict from the first position's top alternatives."""
    spaced, matched, bare = {}, {}, {}
    seen = {}
    for token, logprob in top:
        seen.setdefault(token, logprob)
    for x in LETTERS:
        form = next((f for f in SPACED_FORMS[x] if f in seen), None)
        spaced[x] = seen[form] if form is not None else None
        matched[x] = form
        bare[x] = seen.get(x)
    present = [(spaced[x], i) for i, x in enumerate(LETTERS)
               if spaced[x] is not None]
    pred = None
    if present:
        best = max(lp for lp, _ in present)
        pred = LETTERS[min(i for lp, i in present if lp == best)]
    absent = sum(v is None for v in spaced.values())
    return {"ok": pred == label, "pred": pred, "label": label,
            "logprobs": spaced, "matched_tokens": matched,
            "bare_logprobs": bare, "absent": absent,
            "invalid": pred is None,
            "floor_logprob": top[-1][1] if top else None,
            "top_k": len(top),
            "top1": {"token": top[0][0], "logprob": top[0][1]} if top else None}


class _Capture:
    """Wraps the target so ``_post`` (shared error/timeout handling) runs
    unchanged while the raw response, with its logprobs, is kept."""

    def __init__(self, target):
        self._target = target
        self.timeout_s = getattr(target, "timeout_s", None)
        self.out = None

    def raw_post(self, path, body, timeout=None):
        status, out = self._target.raw_post(path, body, timeout=timeout)
        self.out = out
        return status, out


#: entries a top-K list may lose to identical token texts (see ``_ask``)
TEXT_COLLISION_SLACK = 2


def _ask(journal, cid, target, model, prompt) -> dict:
    cap = _Capture(target)
    res = _post(cap, "/v1/completions", _body(model, prompt))
    res["top_logprobs"] = None
    if not res["error"]:
        top = top_logprobs_of(cap.out)
        if top is None:
            res["error"] = "response carries no top logprobs"
        elif len(top) < LOGPROBS - TEXT_COLLISION_SLACK:
            # The completions API keys top_logprobs by token TEXT, so two token
            # ids that decode alike collapse into one entry: 19 of 20 is a full
            # top-20 (4 of 14,042 GLM items, 2026-11-13). Absent letters are
            # still below the lowest returned logprob (``floor_logprob``).
            res["error"] = f"{len(top)} top logprobs returned, {LOGPROBS} requested"
        res["top_logprobs"] = top
    if journal:
        journal.add(cid, res)
    return res


def _mean(values):
    return round(sum(values) / len(values), 4) if values else None


def _aggregates(rows: list) -> dict:
    per_subject = {}
    for r in rows:
        s = per_subject.setdefault(r["subject"], {"passed": 0, "total": 0})
        s["passed"] += bool(r["ok"])
        s["total"] += 1
    for s in per_subject.values():
        s["accuracy"] = round(s["passed"] / s["total"], 4)
    per_category = {}
    for subject, s in sorted(per_subject.items()):
        c = per_category.setdefault(SUBJECTS[subject], {"passed": 0, "total": 0})
        c["passed"] += s["passed"]
        c["total"] += s["total"]
    for c in per_category.values():
        c["accuracy"] = round(c["passed"] / c["total"], 4)
    scored = [r for r in rows if not r["error"]]
    return {
        "accuracy_micro": (round(sum(bool(r["ok"]) for r in rows) / len(rows), 4)
                           if rows else None),
        "accuracy_macro": _mean([s["passed"] / s["total"]
                                 for s in per_subject.values()]),
        "headline": "accuracy_micro",
        "subjects": len(per_subject),
        "per_subject": dict(sorted(per_subject.items())),
        "per_category": dict(sorted(per_category.items())),
        "absent_letter_items": sum(1 for r in scored if r.get("absent")),
        "absent_letters": sum(r.get("absent") or 0 for r in scored),
        "no_letter_items": sum(1 for r in scored if r.get("pred") is None),
        "bare_letter_items": sum(1 for r in scored
                                 if any(v is not None for v in
                                        (r.get("bare_logprobs") or {}).values())),
        "pred_distribution": {x: sum(1 for r in scored if r.get("pred") == x)
                              for x in LETTERS},
        "label_distribution": {x: sum(1 for r in rows if r["label"] == x)
                               for x in LETTERS},
    }


def _limit(options) -> int | None:
    limit = (options or {}).get("limit")
    if limit is None:
        return None
    limit = int(limit)
    if limit < 1:
        raise ValueError("mmlu --limit must be at least 1")
    return limit


def _dataset_receipt() -> dict:
    receipt = E.dataset_receipt(DATA_KEY)
    manifest = "".join(f"{n} {s}\n" for n, s in sorted(_members().items()))
    receipt["extracted"] = {"dir": EXTRACT_DIR, "files": len(_members()),
                            "manifest_sha256": _sha(manifest.encode())}
    receipt["checked_against"] = f"cais/mmlu@{CAIS_MMLU_REVISION}"
    return receipt


def run_scorer(run, target, model, modes, workers, cells, samples, *,
               policy=None, prior=None, journal=None, options=None):
    """MMLU 5-shot letter log-likelihood (see the module docstring)."""
    prior = prior or {}
    limit = _limit(options)
    dev, test = load_data()
    items = items_for(dev, test, limit)
    results = {}
    for mode in modes:
        if mode != "completion":
            raise ValueError(f"mmlu modes are {MODES}, not {mode!r}")

        def one(item):
            cid, subject, i, prompt, label = item
            if cid in prior:
                res, scored = prior[cid]
                if scored is not None:
                    return res, scored
                if res.get("top_logprobs") is None:
                    # a stored cell without its alternatives: ask again
                    res = _ask(journal, cid, target, model, prompt)
            else:
                res = _ask(journal, cid, target, model, prompt)
            scored = (letter_scores(res["top_logprobs"], label)
                      if not res["error"] else
                      {"ok": False, "pred": None, "label": label,
                       "logprobs": None, "invalid": True})
            return res, {**scored, "subject": subject, "index": i}
        if journal:
            journal.total += sum(it[0] not in prior
                                 or (prior[it[0]][1] is None
                                     and prior[it[0]][0].get("top_logprobs") is None)
                                 for it in items)
        rows = []
        for (cid, subject, i, _prompt, _label), (res, scored) in zip(
                items, _fan_out(one, items, workers)):
            cells.append(_cell(run.run_id, cid, mode,
                               [res["error"]] if res["error"] else [],
                               {"item": f"{subject}/{i}", "scorer": scored,
                                **_reused(res)}))
            sample = _sample(cid, res, scored)
            if sample._full_output is not None:
                sample._full_output["top_logprobs"] = res.get("top_logprobs")
            samples.append(sample)
            rows.append({**scored, "error": res["error"],
                         "finish_reason": res["finish_reason"]})
        summary = _summary(rows)
        # every request generates exactly one token (finish_reason "length")
        summary.pop("truncated", None)
        summary.update(_aggregates(rows))
        results[mode] = summary
    return results, {
        "source": (f"EleutherAI lm-evaluation-harness lm_eval/tasks/mmlu/default "
                   f"({LM_EVAL_COMMIT[:7]}) with --num_fewshot {SHOTS}; "
                   f"Hendrycks et al. evaluate.py (hendrycks/test "
                   f"{HENDRYCKS_COMMIT[:7]}) letter top-logprob scoring"),
        "lm_eval_commit": LM_EVAL_COMMIT,
        "hendrycks_commit": HENDRYCKS_COMMIT,
        "shots": SHOTS,
        "fewshot": "first_n: the first 5 rows of the subject's dev file, in order",
        "description": DESCRIPTION,
        "doc_to_text": DOC_TO_TEXT,
        "target_delimiter": TARGET_DELIMITER,
        "fewshot_delimiter": FEWSHOT_DELIMITER,
        "continuations": list(CONTINUATIONS),
        "token_forms": {x: list(SPACED_FORMS[x]) for x in LETTERS},
        "request": {"endpoint": "/v1/completions", "max_tokens": MAX_TOKENS,
                    "temperature": 0.0, "logprobs": LOGPROBS},
        "scoring": ("argmax of the spaced-letter log-probabilities present in "
                    "the first position's top 20 (first index on ties); "
                    "absent letters rank below every present one; none "
                    "present = no prediction, wrong"),
        "headline": ("accuracy_micro (lm-eval mmlu group: weight_by_size; "
                     "Hendrycks: mean over all items); accuracy_macro also "
                     "reported"),
        "order": "subjects alphabetical, items in file order (shared 5-shot "
                 "prefix per subject)",
        "limit": limit,
        "items": len(items),
        "thinking_policy": policy,
        "deviations": list(DEVIATIONS),
        "dataset": _dataset_receipt()}
