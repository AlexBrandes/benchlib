"""IFEval (Zhou et al. 2023, arXiv:2311.07911) as a quality-gate scorer.

Scoring is Google's reference implementation, vendored unchanged apart from
imports and logging in ``benchlib/vendor/ifeval/`` (google-research
``instruction_following_eval/`` at ``e6890f8``; see its ``SOURCE.md``): every
cell runs ``evaluation_lib.test_instruction_following_strict`` and
``test_instruction_following_loose`` on the reply, exactly as
``evaluation_main`` does. Dataset: that commit's ``data/input_data.jsonl``
(541 prompts, 834 instructions), pinned by sha256.

Generation copies lm-evaluation-harness ``lm_eval/tasks/ifeval`` (``fe13f31``,
task version 4.0, which vendors the same checker code) as its
``local-chat-completions`` model sends it: the dataset prompt as the only
user message (zero-shot, no system prompt), greedy (temperature 0), 1,280
tokens (``max_gen_toks``), no stop strings (``until: []``), seed 1234 (the
harness's request seed). One mode, ``chat``, thinking off through
``chat_template_kwargs`` like the other chat scorers; a ``--thinking-policy``
applies as in ``benchlib.evals.runner``. The scored text is the reply's content
(reasoning excluded).

Metrics per mode, as the paper and lm-eval define them: prompt-level strict
and loose accuracy (all of a prompt's instructions followed) and
instruction-level strict and loose accuracy (over all instructions). A cell's
``ok`` is prompt-level strict; its ``scorer`` payload keeps the dataset key,
the instruction ids and the per-instruction strict and loose verdicts. Cell
ids are ``ifeval.chat.<key>`` with the dataset's ``key``.

Deviations (also in the protocol's ``deviations``):

* langdetect is seeded (``DetectorFactory.seed = 0``). Upstream and lm-eval
  leave it unseeded, so ``language:response_language`` and the two
  ``change_case:english_*`` checks can flip between runs on borderline text;
  paired per-item comparison needs them deterministic.
* NLTK's punkt sentence model is the pickle-free ``punkt_tab`` (nltk >= 3.9
  refuses pickles; ``nltk.data.load("tokenizers/punkt/english.pickle")`` in
  upstream's ``instructions_util`` loads ``punkt_tab/english`` instead, as
  lm-eval's setup does too). It is read from ``<runtime>/nltk_data`` only,
  extracted from a sha256-pinned ``punkt_tab.zip``.
* absl is dropped: its ``logging.error`` calls go to a module logger, and
  ``evaluation_main``'s flag parsing and file output are this module.
* Upstream draws from the unseeded global ``random`` whenever a kwarg is
  missing or invalid. In this dataset that happens for two prompts only,
  keys 1122 and 1129: their ``keywords:letter_frequency`` kwarg ``letter`` is
  ``#`` / ``!``, not a letter, so ``build_description`` checks a random ASCII
  letter instead, drawn afresh for the strict and for the loose pass. Here
  the vendored modules draw from ``random.Random(<key>)``, re-seeded before
  each pass, so both passes check the same letter on every run.
* A checker that raises marks its cell invalid instead of aborting the run.
* Dataset: upstream's 2024-06-11 fix (26d8ccd) changed the prompt of key 2785
  to ask for "at least 3 placeholders", matching its kwargs; the Hugging Face
  ``google/IFEval`` copy that lm-eval loads still says "at least one
  placeholder". The other 540 prompts, all instruction ids and kwargs are
  identical. Scores never read the prompt text.

``reproduce_reference()`` (CLI: ``python3.11 -m benchlib.evals.ifeval
verify``) scores upstream's own GPT-4 responses
(``input_response_data_gpt4_20231107_145030.jsonl``) and compares them with
the paper's Table 3. The 539 prompts that make no random draw are
deterministic; with the two random-letter prompts enumerated over all 52
letters per draw, the paper's 76.89 / 83.57 / 79.30 / 85.37 (416/541, 697/834,
429/541, 712/834) is one of upstream's possible results. This scorer's own
seeded result is 77.08 / 83.69 / 79.67 / 85.61.

Dependencies (fail closed when missing or at another version): ``nltk``
3.10.4, ``langdetect`` 1.0.9, ``immutabledict`` 4.3.1 (the ``evals`` extra:
``pip install 'benchlib[evals]'``), and
the pinned files from ``python3.11 -m benchlib.corpus.evals fetch``; the
punkt_tab model is extracted to ``<runtime>/nltk_data`` on first use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
import sys
import threading
import zipfile
from importlib import metadata
from pathlib import Path

from benchlib.corpus import evals as E
from benchlib.corpus.builder import default_runtime_dir
from benchlib.evals.runner import (_cell, _chat_temperature,
                                              _chat_token_limit, _fan_out,
                                              _reused, _sample, _send,
                                              _summary)

__all__ = ["MODES", "IfevalSetupError", "load_evaluation_lib", "ifeval_items",
           "score_response", "ifeval_metrics", "reproduce_reference",
           "run_scorer"]

MODES = ("chat",)
IFEVAL_MAX_TOKENS = {"chat": 1280}
#: lm-eval's TemplateAPI request seed (greedy, so it only matters to engines
#: that seed anyway).
IFEVAL_SEED = 1234
LANGDETECT_SEED = 0
UPSTREAM = {
    "repo": "https://github.com/google-research/google-research",
    "path": "instruction_following_eval",
    "commit": "e6890f85757dd84e27ca6df2dd30651dafad28e0",
}
LM_EVAL = {
    "repo": "https://github.com/EleutherAI/lm-evaluation-harness",
    "path": "lm_eval/tasks/ifeval",
    "commit": "fe13f316285edad122818e39aa059152132267fd",
    "task_version": 4.0,
}
#: Package versions the scorer was verified with; another version fails closed.
REQUIRED_VERSIONS = {"nltk": "3.10.4", "langdetect": "1.0.9",
                     "immutabledict": "4.3.1"}
#: The ``punkt_tab/english`` model files inside the pinned zip.
PUNKT_FILES = {
    "collocations.tab": "8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf",
    "sent_starters.txt": "f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac",
    "abbrev_types.txt": "92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779",
    "ortho_context.tab": "4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c",
}
#: Paper Table 3 (arXiv:2311.07911v1), GPT-4, in percent.
PAPER_GPT4 = {"prompt_level_strict_acc": 76.89, "inst_level_strict_acc": 83.57,
              "prompt_level_loose_acc": 79.30, "inst_level_loose_acc": 85.37}
DEVIATIONS = [
    "langdetect seeded (DetectorFactory.seed = 0); upstream and lm-eval leave "
    "it unseeded",
    "punkt sentence model is nltk punkt_tab/english (pickle-free), loaded only "
    "from <runtime>/nltk_data, extracted from a sha256-pinned zip",
    "absl removed: logging.error -> module logger; evaluation_main replaced by "
    "this scorer",
    "upstream's unseeded global random (used for keys 1122 and 1129, whose "
    "letter_frequency 'letter' is '#' / '!', so a random ASCII letter is "
    "checked) is replaced by random.Random(<key>), re-seeded before the strict "
    "and before the loose pass",
    "a checker exception invalidates its cell instead of aborting the run",
    "dataset is upstream e6890f8 input_data.jsonl: key 2785's prompt says "
    "'at least 3 placeholders' (upstream fix 26d8ccd); HF google/IFEval used "
    "by lm-eval says 'at least one placeholder'; scoring never reads it",
    "thinking switched off via chat_template_kwargs (lm-eval sends none)",
]

#: Dataset keys whose checker draws from ``random`` (see the docstring).
RANDOM_KEYS = (1122, 1129)

_LOCK = threading.Lock()
_SCORE_LOCK = threading.Lock()
_READY: dict = {}


class IfevalSetupError(RuntimeError):
    """A dependency or the NLTK model is missing or not the pinned one."""


def _nltk_dir(runtime_dir=None) -> Path:
    return Path(runtime_dir or default_runtime_dir()) / "nltk_data"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _install_punkt(runtime_dir=None) -> Path:
    """``<runtime>/nltk_data/tokenizers/punkt_tab/english/``, extracted from
    the pinned zip when absent and verified file by file."""
    english = _nltk_dir(runtime_dir) / "tokenizers" / "punkt_tab" / "english"
    if not all((english / n).is_file() for n in PUNKT_FILES):
        try:
            zpath = E.path_for("ifeval-punkt-tab", runtime_dir)
        except E.EvalDataError as exc:
            raise IfevalSetupError(f"ifeval needs the NLTK punkt_tab model: {exc}") from exc
        english.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            for name in PUNKT_FILES:  # fixed member names only
                data = z.read(f"punkt_tab/english/{name}")
                tmp = english / (name + ".part")
                tmp.write_bytes(data)
                tmp.replace(english / name)
    for name, sha in PUNKT_FILES.items():
        got = _sha256_bytes((english / name).read_bytes())
        if got != sha:
            raise IfevalSetupError(
                f"{english / name}: sha256 {got} is not the pinned {sha}; delete "
                f"{english} and rerun to re-extract it from the pinned zip")
    return english


def load_evaluation_lib(runtime_dir=None):
    """The vendored ``evaluation_lib``, with its dependencies checked, NLTK
    pointed at the pinned model and langdetect seeded (fails closed)."""
    key = str(_nltk_dir(runtime_dir))
    with _LOCK:
        if key in _READY:
            return _READY[key]
        install = ("pip install " + " ".join(
            f"{p}=={v}" for p, v in REQUIRED_VERSIONS.items()))
        for pkg, want in REQUIRED_VERSIONS.items():
            try:
                got = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                raise IfevalSetupError(f"ifeval needs {pkg}=={want}: {install}") from None
            if got != want:
                raise IfevalSetupError(f"ifeval was verified with {pkg}=={want}, "
                                       f"found {got}: {install}")
        english = _install_punkt(runtime_dir)
        import nltk
        import langdetect
        from langdetect import detector_factory
        if key not in nltk.data.path:
            nltk.data.path.insert(0, key)
        found = Path(str(nltk.data.find("tokenizers/punkt_tab/english/"))).resolve()
        if found != english.resolve():
            raise IfevalSetupError(f"nltk resolved punkt_tab/english to {found}, "
                                   f"not the pinned copy {english}")
        detector_factory.DetectorFactory.seed = LANGDETECT_SEED
        detector_factory.init_factory()
        from benchlib.vendor.ifeval import evaluation_lib
        # The sentence tokenizer upstream loads (lru-cached) must be ours.
        from benchlib.vendor.ifeval import instructions_util
        tok = instructions_util._get_sentence_tokenizer()
        if type(tok).__name__ != "PunktTokenizer":
            raise IfevalSetupError(f"punkt loaded as {type(tok).__name__}, "
                                   "expected the pickle-free PunktTokenizer")
        if langdetect.detect("This sentence is written in English.") != "en":
            raise IfevalSetupError("langdetect self-check failed")
        _READY[key] = evaluation_lib
        return evaluation_lib


# ---------------------------------------------------------------------------
# items and scoring
# ---------------------------------------------------------------------------

def ifeval_items(rows: list, limit=None) -> list:
    """Dataset rows in file order, the first ``limit`` when set."""
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise E.EvalDataError("IFEval keys are not unique")
    return rows[:int(limit)] if limit else list(rows)


def _cid(mode: str, key) -> str:
    return f"ifeval.{mode}.{key}"


def _set_rng(rng) -> None:
    """Point the vendored modules' ``random`` at ``rng``."""
    from benchlib.vendor.ifeval import instructions, instructions_util
    instructions.random = rng
    instructions_util.random = rng


def _passes(ev, inp, response, rng_factory):
    """Upstream's strict then loose pass, each after a fresh RNG."""
    prompt_to_response = {inp.prompt: response}
    with _SCORE_LOCK:
        try:
            _set_rng(rng_factory())
            strict = ev.test_instruction_following_strict(inp, prompt_to_response)
            _set_rng(rng_factory())
            loose = ev.test_instruction_following_loose(inp, prompt_to_response)
        finally:
            _set_rng(random)
    return strict, loose


def score_response(row: dict, response: str, ev=None) -> dict:
    """Upstream's strict and loose verdicts for one reply."""
    ev = ev or load_evaluation_lib()
    inp = ev.InputExample(key=row["key"],
                          instruction_id_list=row["instruction_id_list"],
                          prompt=row["prompt"], kwargs=row["kwargs"])
    strict, loose = _passes(ev, inp, response,
                            lambda: random.Random(int(row["key"])))
    return {"ok": bool(strict.follow_all_instructions), "key": row["key"],
            "instruction_ids": list(row["instruction_id_list"]),
            "strict": [bool(x) for x in strict.follow_instruction_list],
            "loose": [bool(x) for x in loose.follow_instruction_list],
            "prompt_strict": bool(strict.follow_all_instructions),
            "prompt_loose": bool(loose.follow_all_instructions)}


def ifeval_metrics(scored: list) -> dict:
    """The four standard accuracies (fractions) plus counts and, per
    instruction id, [strict followed, loose followed, total]."""
    n = len(scored)
    strict = [x for s in scored for x in s["strict"]]
    loose = [x for s in scored for x in s["loose"]]
    per = {}
    for s in scored:
        for iid, st, lo in zip(s["instruction_ids"], s["strict"], s["loose"]):
            c = per.setdefault(iid, [0, 0, 0])
            c[0] += st
            c[1] += lo
            c[2] += 1

    def frac(a, b):
        return round(a / b, 4) if b else None
    return {
        "prompt_level_strict_acc": frac(sum(s["prompt_strict"] for s in scored), n),
        "inst_level_strict_acc": frac(sum(strict), len(strict)),
        "prompt_level_loose_acc": frac(sum(s["prompt_loose"] for s in scored), n),
        "inst_level_loose_acc": frac(sum(loose), len(loose)),
        "prompts": n, "instructions": len(strict),
        "prompts_strict_passed": sum(s["prompt_strict"] for s in scored),
        "prompts_loose_passed": sum(s["prompt_loose"] for s in scored),
        "instructions_strict_followed": sum(strict),
        "instructions_loose_followed": sum(loose),
        "per_instruction": {k: per[k] for k in sorted(per)}}


def _score_cell(row, res, ev):
    """(scored, problem): a checker exception invalidates the cell."""
    try:
        return score_response(row, "" if res["error"] else res["text"], ev), None
    except Exception as exc:  # noqa: BLE001 — recorded per cell
        n = len(row["instruction_id_list"])
        return ({"ok": False, "key": row["key"],
                 "instruction_ids": list(row["instruction_id_list"]),
                 "strict": [False] * n, "loose": [False] * n,
                 "prompt_strict": False, "prompt_loose": False},
                f"ifeval checker raised {type(exc).__name__}: {str(exc)[:200]}")


def _ifeval_body(model, row: dict) -> tuple[str, dict]:
    return "/v1/chat/completions", {
        "messages": [{"role": "user", "content": row["prompt"]}],
        "max_tokens": IFEVAL_MAX_TOKENS["chat"], "model": model,
        "temperature": 0.0, "seed": IFEVAL_SEED,
        "chat_template_kwargs": {"enable_thinking": False}}


def _environment() -> dict:
    return {"packages": {p: metadata.version(p) for p in REQUIRED_VERSIONS},
            "langdetect_seed": LANGDETECT_SEED,
            "punkt_tab_english_sha256": PUNKT_FILES}


# ---------------------------------------------------------------------------
# scorer run
# ---------------------------------------------------------------------------

def run_scorer(run, target, model, modes, workers, cells, samples, *,
               policy=None, prior=None, journal=None, options=None):
    """One quality-gate run over the IFEval prompts (module docstring)."""
    prior = prior or {}
    options = options or {}
    ev = load_evaluation_lib()
    limit = options.get("limit")
    items = ifeval_items(E.load_jsonl("ifeval-input"), limit)
    results = {}
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"ifeval modes are {MODES}, not {mode!r}")

        def ask(row):
            cid = _cid(mode, row["key"])
            if cid in prior:
                return prior[cid]
            return _send(journal, cid, target, *_ifeval_body(model, row),
                         policy), None
        if journal:
            journal.total += sum(_cid(mode, r["key"]) not in prior for r in items)
        outs = _fan_out(ask, items, workers)
        rows, scored_all = [], []
        # Scored here, in one thread: the checkers share NLTK/langdetect state.
        for row, (res, scored) in zip(items, outs):
            cid = _cid(mode, row["key"])
            problem = None
            if scored is None:
                scored, problem = _score_cell(row, res, ev)
            problems = [p for p in (res["error"], problem) if p]
            cells.append(_cell(run.run_id, cid, mode, problems,
                               {"item": row["key"], "scorer": scored,
                                **_reused(res)}))
            samples.append(_sample(cid, res, scored))
            rows.append({**scored, "error": res["error"] or problem,
                         "finish_reason": res["finish_reason"]})
            scored_all.append(scored)
        summary = _summary(rows)
        summary.update(ifeval_metrics(scored_all))
        results[mode] = summary
    return results, {
        "source": "google-research instruction_following_eval "
                  f"({UPSTREAM['commit'][:7]}) evaluation_lib strict/loose; "
                  "generation as lm-evaluation-harness lm_eval/tasks/ifeval "
                  f"({LM_EVAL['commit'][:7]}, task version 4.0)",
        "upstream": UPSTREAM, "lm_eval": LM_EVAL,
        "prompt": "dataset prompt as the only user message (zero-shot, no "
                  "system prompt)",
        "max_tokens": {"chat": _chat_token_limit(IFEVAL_MAX_TOKENS["chat"], policy)},
        "temperature": {"chat": _chat_temperature(policy)},
        "seed": IFEVAL_SEED, "stop": [],
        "thinking_policy": policy,
        "chat_template_kwargs": {"enable_thinking": bool(policy and policy["thinking"])},
        "metrics": ["prompt_level_strict_acc", "inst_level_strict_acc",
                    "prompt_level_loose_acc", "inst_level_loose_acc"],
        "cell_ok": "prompt_level_strict",
        "limit": limit,
        "rng": "random.Random(<key>) re-seeded before the strict and the "
               f"loose pass (draws only for keys {list(RANDOM_KEYS)})",
        "environment": _environment(),
        "deviations": DEVIATIONS,
        "dataset": E.dataset_receipt("ifeval-input", "ifeval-punkt-tab")}


# ---------------------------------------------------------------------------
# reference check
# ---------------------------------------------------------------------------

class _Recorder(random.Random):
    """A seeded RNG that notes each draw upstream makes."""

    def __init__(self, seed, log):
        super().__init__(seed)
        self._log = log

    def choice(self, seq):
        self._log.append("choice")
        return super().choice(seq)

    def randint(self, a, b):
        self._log.append("randint")
        return super().randint(a, b)

    def sample(self, population, k, **kw):
        self._log.append("sample")
        return super().sample(population, k, **kw)


class _Letter:
    """``random`` stand-in whose ``choice`` returns one fixed letter."""

    def __init__(self, letter):
        self.letter = letter

    def choice(self, seq):
        assert list(seq) == list(string.ascii_letters), seq
        return self.letter


def _counts(scored) -> tuple:
    return (sum(s["prompt_strict"] for s in scored),
            sum(sum(s["strict"]) for s in scored),
            sum(s["prompt_loose"] for s in scored),
            sum(sum(s["loose"]) for s in scored))


def _percent(counts, prompts, instructions) -> dict:
    p_s, i_s, p_l, i_l = counts
    return {"prompt_level_strict_acc": round(100 * p_s / prompts, 2),
            "inst_level_strict_acc": round(100 * i_s / instructions, 2),
            "prompt_level_loose_acc": round(100 * p_l / prompts, 2),
            "inst_level_loose_acc": round(100 * i_l / instructions, 2)}


def reproduce_reference(runtime_dir=None) -> dict:
    """Score upstream's GPT-4 responses and compare with the paper's Table 3.

    Responses are matched to dataset rows by position (both files are in the
    same order; upstream matches by prompt text, which differs for key 2785
    since the 2024 prompt fix, and never reads it otherwise).

    Upstream's own score is not a single number: for the prompts in
    ``RANDOM_KEYS`` it checks a random letter, drawn independently in the
    strict and the loose pass. So the check is exact in two parts: every
    other prompt must make no draw (its verdicts are deterministic), and the
    paper's four counts must be among the totals upstream can produce,
    enumerating all 52 letters for each draw. ``deterministic`` is this
    scorer's own (seeded) result."""
    ev = load_evaluation_lib(runtime_dir)
    rows = E.load_jsonl("ifeval-input", runtime_dir)
    responses = E.load_jsonl("ifeval-gpt4-responses", runtime_dir)
    mismatched = [r["key"] for r, x in zip(rows, responses)
                  if r["prompt"] != x["prompt"]]
    scored, fixed, drawing = [], [], []
    for row, x in zip(rows, responses):
        inp = ev.InputExample(key=row["key"],
                              instruction_id_list=row["instruction_id_list"],
                              prompt=row["prompt"], kwargs=row["kwargs"])
        log = []
        _passes(ev, inp, x["response"], lambda: _Recorder(int(row["key"]), log))
        s = score_response(row, x["response"], ev)
        scored.append(s)
        (drawing if log else fixed).append((row, x, inp, s))
    n_prompts = len(rows)
    n_inst = sum(len(r["instruction_id_list"]) for r in rows)
    reachable = {_counts([s for *_x, s in fixed])}
    for row, x, inp, _s in drawing:
        strict_out, loose_out = set(), set()
        for letter in string.ascii_letters:
            st, lo = _passes(ev, inp, x["response"], lambda: _Letter(letter))
            strict_out.add((int(st.follow_all_instructions),
                            sum(st.follow_instruction_list)))
            loose_out.add((int(lo.follow_all_instructions),
                           sum(lo.follow_instruction_list)))
        reachable = {(t[0] + a[0], t[1] + a[1], t[2] + b[0], t[3] + b[1])
                     for t in reachable for a in strict_out for b in loose_out}
    paper_counts = None
    for t in sorted(reachable):
        if _percent(t, n_prompts, n_inst) == PAPER_GPT4:
            paper_counts = t
    metrics = ifeval_metrics(scored)
    deterministic = {k: round(100 * metrics[k], 2) for k in PAPER_GPT4}
    return {"paper_percent": PAPER_GPT4,
            "match": (paper_counts is not None
                      and sorted(r["key"] for r, *_x in drawing) == list(RANDOM_KEYS)),
            "paper_counts": paper_counts,
            "random_keys": [r["key"] for r, *_x in drawing],
            "fixed_prompts": len(fixed),
            "fixed_prompts_counts": _counts([s for *_x, s in fixed]),
            "upstream_reachable": {
                str(t): _percent(t, n_prompts, n_inst) for t in sorted(reachable)},
            "deterministic_percent": deterministic,
            "deterministic_counts": _counts(scored),
            "prompt_text_differs_for_keys": mismatched,
            "metrics": metrics}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib.evals.ifeval")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="score upstream's GPT-4 responses against "
                                  "the paper's Table 3")
    p.parse_args(argv)
    out = reproduce_reference()
    out["metrics"].pop("per_instruction")
    print(json.dumps(out, indent=2))
    return 0 if out["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
