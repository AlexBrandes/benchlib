"""The fidelity held-out prompt set and the Wikitext-2 text.

Every prompt comes from a public dataset pinned in ``corpus/eval_pins/fidelity.json``
and none of them comes from a calibration source we use (turboderp's
``cal_trace`` and exllamav3's self-generated rows are disjoint from these
datasets; ``check_overlap`` verifies a calibration file). Selection is
deterministic: ``random.Random("fidelity-v1:<source>")`` samples the eligible
items of each source, so the set is reproducible from the pins alone.

Kinds (``KINDS``) and the source of each:

* ``prose``: Dolly-15k creative_writing and brainstorming instructions.
* ``qa``: Dolly-15k open_qa and general_qa.
* ``grounded``: Dolly-15k closed_qa, information_extraction and summarization,
  with the instruction followed by its reference context.
* ``code``: MBPP (the test split, tasks 11-510) in the MBPP paper's prompt
  ("You are an expert Python programmer, and here is your task: ...").
* ``reasoning``: MATH-500 problems with thinking ON (the only kind that
  scores reasoning traces).
* ``multilingual``: MGSM questions, four from each of the ten non-English
  languages.
* ``tools``: BFCL v4 simple_python and multiple, sent with their function
  definitions as OpenAI tools (BFCL's ``"type": "dict"`` becomes ``"object"``
  as BFCL's own OpenAI handler does).

Wikitext-2 (``wiki.test.raw`` from the llama.cpp ``get-wikitext-2.sh`` copy) is
scored the way llama.cpp's ``perplexity --kl-divergence`` scores it: the
tokenized file cut into consecutive 512-token chunks, scoring the second half of
each chunk. ``LONG_CHUNKS`` longer chunks (``LONG_TOKENS`` each) measure drift
with position for KV-cache and attention changes.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

from benchlib.corpus import evals as E

PROMPT_SET_ID = "fidelity-prompts-v1"
KINDS = {
    # kind: (count, max_tokens, thinking)
    "prose": (40, 512, False),
    "qa": (40, 512, False),
    "grounded": (40, 512, False),
    "code": (40, 768, False),
    "reasoning": (40, 2048, True),
    "multilingual": (40, 512, False),
    "tools": (40, 256, False),
}
MGSM_LANGS = ("bn", "de", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
WIKI_CHUNK = 512          # llama.cpp perplexity default n_ctx for KLD tables
LONG_TOKENS = 8192
LONG_CHUNKS = 12
MAX_CONTEXT_CHARS = 6000  # grounded prompts stay short-context


def _rng(source: str) -> random.Random:
    # The seed string is part of the frozen prompt selection: changing it would
    # select different prompts and invalidate existing reference packs.
    return random.Random(f"fidelity-v1:{source}")


def _pick(items: list, n: int, source: str) -> list:
    if len(items) < n:
        raise ValueError(f"{source}: {len(items)} eligible items, need {n}")
    return _rng(source).sample(items, n)


def _user(text: str) -> list:
    return [{"role": "user", "content": text}]


def _dolly(kind: str, cats: tuple, n: int) -> list:
    rows = E.load_jsonl("fidelity-dolly")
    elig = [(i, r) for i, r in enumerate(rows) if r["category"] in cats
            and len(r.get("context") or "") <= MAX_CONTEXT_CHARS
            and len(r["instruction"]) >= 20]
    if kind == "grounded":
        elig = [(i, r) for i, r in elig if (r.get("context") or "").strip()]
    out = []
    for i, r in _pick(elig, n, f"dolly-{kind}"):
        text = r["instruction"].strip()
        if kind == "grounded":
            text += "\n\n" + r["context"].strip()
        out.append({"source": "dolly", "source_id": i, "messages": _user(text)})
    return out


def _mbpp(n: int) -> list:
    rows = [r for r in E.load_jsonl("fidelity-mbpp") if 11 <= r["task_id"] <= 510]
    out = []
    for r in _pick(rows, n, "mbpp"):
        tests = "\n".join(r["test_list"])
        text = (f"You are an expert Python programmer, and here is your task: "
                f"{r['text']} Your code should pass these tests:\n\n{tests}")
        out.append({"source": "mbpp", "source_id": r["task_id"],
                    "messages": _user(text)})
    return out


def _math(n: int) -> list:
    rows = E.load_jsonl("fidelity-math500")
    return [{"source": "math500", "source_id": r["unique_id"],
             "messages": _user(r["problem"])} for r in _pick(rows, n, "math500")]


def _mgsm(n: int) -> list:
    per = n // len(MGSM_LANGS)
    out = []
    for lang in MGSM_LANGS:
        with open(E.path_for(f"fidelity-mgsm-{lang}"), encoding="utf-8") as f:
            rows = [r for r in csv.reader(f, delimiter="\t") if r]
        for i in sorted(_rng(f"mgsm-{lang}").sample(range(len(rows)), per)):
            out.append({"source": f"mgsm-{lang}", "source_id": i,
                        "messages": _user(rows[i][0])})
    return out


def _bfcl_tool(fn: dict) -> dict:
    def fix(node):
        if isinstance(node, dict):
            return {k: ("object" if k == "type" and v == "dict" else fix(v))
                    for k, v in node.items()}
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node
    return {"type": "function", "function": fix(fn)}


def _bfcl(n: int) -> list:
    out = []
    for key, count in (("fidelity-bfcl-simple", n // 2),
                       ("fidelity-bfcl-multiple", n - n // 2)):
        rows = E.load_jsonl(key)
        for r in _pick(rows, count, key):
            out.append({"source": key.removeprefix("fidelity-"),
                        "source_id": r["id"], "messages": r["question"][0],
                        "tools": [_bfcl_tool(f) for f in r["function"]]})
    return out


def build_prompts() -> list:
    """The frozen prompt set: one dict per prompt, in a fixed order."""
    makers = {
        "prose": lambda n: _dolly("prose", ("creative_writing", "brainstorming"), n),
        "qa": lambda n: _dolly("qa", ("open_qa", "general_qa"), n),
        "grounded": lambda n: _dolly("grounded", ("closed_qa",
                                                  "information_extraction",
                                                  "summarization"), n),
        "code": _mbpp, "reasoning": _math, "multilingual": _mgsm, "tools": _bfcl,
    }
    prompts = []
    for kind, (count, max_tokens, thinking) in KINDS.items():
        for j, p in enumerate(makers[kind](count)):
            prompts.append({"id": f"{kind}-{j:03d}", "kind": kind, **p,
                            "thinking": thinking, "max_tokens": max_tokens})
    return prompts


def wikitext() -> str:
    """``wiki.test.raw`` exactly as llama.cpp reads it."""
    with zipfile.ZipFile(E.path_for("fidelity-wikitext2")) as z:
        return z.read("wikitext-2-raw/wiki.test.raw").decode("utf-8")


def prompts_sha256(prompts: list) -> str:
    return hashlib.sha256("\n".join(json.dumps(p, sort_keys=True, ensure_ascii=False)
                                    for p in prompts).encode()).hexdigest()


def check_overlap(prompts: list, calibration_text: str, min_chars: int = 60) -> list:
    """Prompt ids whose first ``min_chars`` characters appear in a calibration
    corpus (exact substring): the eval set must be disjoint from calibration."""
    hits = []
    for p in prompts:
        text = p["messages"][-1]["content"].strip()
        probe = text[:min_chars]
        if len(probe) >= 20 and probe in calibration_text:
            hits.append(p["id"])
    return hits


def write_prompts(path: Path, prompts: list) -> str:
    buf = io.StringIO()
    for p in prompts:
        buf.write(json.dumps(p, sort_keys=True, ensure_ascii=False) + "\n")
    path.write_text(buf.getvalue(), encoding="utf-8")
    return prompts_sha256(prompts)
