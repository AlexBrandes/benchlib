"""``ruler`` quality-gate scorer: NVIDIA RULER's 13 synthetic tasks, frozen.

Upstream: NVIDIA RULER (Hsieh et al. 2024, "RULER: What's the Real Context
Size of Your Long-Context Language Models?"), github.com/NVIDIA/RULER at
``RULER_COMMIT``, Apache-2.0. Ported, not imported:

* task configs: ``scripts/synthetic.yaml`` (the 13 standard tasks, ``TASKS``
  / ``TASK_CONFIGS``);
* templates, ``tokens_to_generate`` and answer prefixes:
  ``scripts/data/synthetic/constants.py`` (``BASE_TASKS``), with
  ``scripts/data/template.py``'s ``base`` model template (what RULER uses for
  chat-API models: gpt-4, gemini);
* generators: ``scripts/data/synthetic/{niah,variable_tracking,
  common_words_extraction,freq_words_extraction,qa}.py``, line for line
  (same RNG call sequence, the same binary search over haystack size against
  the model's tokenizer, the same retry loop and answer-prefix split);
* metrics: ``scripts/eval/synthetic/constants.py`` (``string_match_all`` for
  niah / vt / cwe / fwe, ``string_match_part`` for qa) after
  ``scripts/eval/evaluate.py``'s ``postprocess_pred``; per-task score is the
  task mean x 100 rounded to 2 decimals, and the RULER average is the mean of
  the 13 task scores.

Generation is OFFLINE and FROZEN: ``build`` sizes every prompt with the served
model's tokenizer exactly as RULER does and writes one JSONL per context plus
``manifest.json`` (file sha256s, tokenizer sha256, RULER commit, seed, n,
source pins). The scorer only reads a frozen set (fails closed if it is
missing or its hashes differ), so the original model in the cloud and every
local candidate see byte-identical prompts::

    <python with tokenizers> -m benchlib.evals.ruler build \\
        --tokenizer <tokenizer.json> --contexts 32k --n 25 --seed 42 \\
        --out-dir <runtime>/corpus/ruler/default

``build`` needs the ``tokenizers`` package (the ``evals`` extra). Everything else in this module is stdlib-only. Haystack inputs:
the Paul Graham essays (``essays`` subcommand, pinned per source in
``benchlib/vendor/ruler/essay_sources.json``), SQuAD 2.0 dev and HotpotQA dev
distractor, RULER's ``english_words.json`` and nltk_data's ``punkt_tab``
(pinned in ``benchlib/corpus/eval_pins/ruler.json``). Vendored: nltk 3.9.1's
Punkt sentence splitter (inference path) and wonderwords 2.2.0's word lists
(``benchlib/vendor/ruler/``).

Requests (one mode, ``chat``): the RULER input followed by its answer prefix
as ONE user message (``input + answer_prefix``), which is exactly what RULER's
own ``pred/call_api.py`` sends for chat-API models (``OpenAIClient``,
``model_template_type base``); ``max_tokens`` = the task's
``tokens_to_generate``; greedy (``temperature`` 0, RULER's
``config_models.sh``), thinking off via ``chat_template_kwargs``; no stop
strings (RULER's default). An explicit thinking policy changes only the token
limit, thinking switch and sampling, as for the other scorers.

Per-item verdict: ``score`` is RULER's per-item metric in 0..1 (the fraction
of references found for ``string_match_all``; 0/1 for ``string_match_part``);
``ok`` = ``score == 1`` (every reference found / the answer found). Results
report RULER's own per-task scores (x100), nulls and the 13-task average per
context, besides ``_summary``'s ok-rate.

Deviations from upstream (also listed in the protocol dict):

1. Chat requests carry the answer prefix at the end of the user turn (RULER's
   API-model path), not prefilled in the assistant turn as its local-model
   path does with a model chat template; prompts are sized without the chat
   template (``base``), so the served prompt is the RULER prompt plus the
   template's few tokens.
2. Haystack essays: RULER downloads ``PaulGrahamEssays_URLs.txt`` at prepare
   time and converts the paulgraham.com pages with html2text (GPL, not
   vendored). We pin every source (sha256 of its extracted text), take the gkamradt
   NeedleInAHaystack text files at a fixed commit instead of ``main``, and
   convert the HTML pages with a stdlib approximation of html2text's
   markdown (bold, italics, inline links; no markdown escaping). Haystack
   whitespace is normalized by RULER's generator either way.
3. HotpotQA comes from RULER's own fallback mirror (the CMU host did not
   resolve when pinned); wonderwords is pinned at 2.2.0 (the release current
   when RULER was published; 3.0.1 drops four nouns); nltk Punkt at 3.9.1 /
   punkt_tab.
4. RULER's retry loops (shrink the haystack until the sample fits) spin
   forever if even the smallest haystack does not fit; ours raise.
5. Only the ``remove_newline_tab=False`` / ``chunk_amount=1`` path RULER's
   ``run.sh`` uses is ported.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import random
import re
import string
import sys
import uuid
import warnings
from functools import lru_cache
from pathlib import Path

from benchlib.corpus import evals as E
from benchlib.corpus.builder import default_runtime_dir
from benchlib.corpus.builder import corpus_root
from html.parser import HTMLParser
import urllib.request
from benchlib import plugins
from benchlib.corpus.builder import canonical_corpus
from benchlib.evals import runner as Q

__all__ = ["MODES", "TASKS", "TASK_CONFIGS", "BASE_TASKS", "RULER_COMMIT",
           "string_match_all", "string_match_part", "item_score",
           "postprocess_pred", "context_key", "build_set", "load_set",
           "run_scorer", "LegacyNumpyRandom", "html_to_text"]

RULER_REPO = "https://github.com/NVIDIA/RULER"
RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
SET_ID = "ruler"
SET_FORMAT = 1
MODES = ("chat",)
DEFAULT_SEED = 42
DEFAULT_CONTEXTS = ("32k",)
#: Frozen set the scorer reads unless ``RULER_SET_ENV`` or a plugin's
#: ``RULER_DEFAULT_SET`` names another (a directory, or a name under
#: ``<runtime>/corpus/ruler/``).
DEFAULT_SET = "default"
RULER_SET_ENV = "BENCHLIB_RULER_SET"
VENDOR_DIR = Path(__file__).resolve().parents[1] / "vendor" / "ruler"
ESSAY_SOURCES = VENDOR_DIR / "essay_sources.json"
ESSAY_FILE = "PaulGrahamEssays.json"

# scripts/config_tasks.sh, in order.
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3",
         "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe",
         "qa_1", "qa_2")

# scripts/synthetic.yaml
_NIAH = dict(type_haystack="essay", type_needle_k="words",
             type_needle_v="numbers", num_needle_k=1, num_needle_v=1,
             num_needle_q=1)
TASK_CONFIGS = {
    "niah_single_1": ("niah", {**_NIAH, "type_haystack": "noise"}),
    "niah_single_2": ("niah", dict(_NIAH)),
    "niah_single_3": ("niah", {**_NIAH, "type_needle_v": "uuids"}),
    "niah_multikey_1": ("niah", {**_NIAH, "num_needle_k": 4}),
    "niah_multikey_2": ("niah", {**_NIAH, "type_haystack": "needle"}),
    "niah_multikey_3": ("niah", {**_NIAH, "type_haystack": "needle",
                                 "type_needle_k": "uuids",
                                 "type_needle_v": "uuids"}),
    "niah_multivalue": ("niah", {**_NIAH, "num_needle_v": 4}),
    "niah_multiquery": ("niah", {**_NIAH, "num_needle_q": 4}),
    "vt": ("variable_tracking", {"type_haystack": "noise", "num_chains": 1,
                                 "num_hops": 4}),
    "cwe": ("common_words_extraction", {"freq_cw": 30, "freq_ucw": 3,
                                        "num_cw": 10}),
    "fwe": ("freq_words_extraction", {"alpha": 2.0}),
    "qa_1": ("qa", {"dataset": "squad"}),
    "qa_2": ("qa", {"dataset": "hotpotqa"}),
}

# scripts/data/synthetic/constants.py
BASE_TASKS = {
    "niah": {
        "tokens_to_generate": 128,
        "template": "Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text?",
        "answer_prefix": " The special magic {type_needle_v} for {query} mentioned in the provided text are",
    },
    "variable_tracking": {
        "tokens_to_generate": 30,
        "template": "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\nQuestion: Find all variables that are assigned the value {query} in the text above.",
        "answer_prefix": " Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables are assigned the value {query}, they are: ",
    },
    "common_words_extraction": {
        "tokens_to_generate": 120,
        "template": "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n{context}\nQuestion: What are the 10 most common words in the above list?",
        "answer_prefix": " Answer: The top 10 words that appear most often in the list are:",
    },
    "freq_words_extraction": {
        "tokens_to_generate": 50,
        "template": "Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. {context}\nQuestion: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words in the above coded text?",
        "answer_prefix": " Answer: According to the coded text above, the three most frequently appeared words are:",
    },
    "qa": {
        "tokens_to_generate": 32,
        "template": "Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}",
        "answer_prefix": " Answer:",
    },
}

# scripts/eval/synthetic/constants.py
METRICS = {"niah": "string_match_all", "variable_tracking": "string_match_all",
           "common_words_extraction": "string_match_all",
           "freq_words_extraction": "string_match_all",
           "qa": "string_match_part"}

DEVIATIONS = (
    "chat: RULER input + answer prefix as one user message (RULER's own "
    "chat-API path, model_template_type base); RULER's local-model path "
    "would prefill the prefix in the assistant turn under a chat template",
    "prompts sized with the base template; the served prompt adds the chat "
    "template's tokens",
    "Paul Graham essays: every source's text pinned by sha256; NeedleInAHaystack "
    "text files at a fixed commit; paulgraham.com HTML converted by a stdlib "
    "approximation of html2text (no markdown escaping) instead of html2text",
    "HotpotQA dev distractor from RULER's fallback mirror (HF namlh2004 "
    "@7e54db4); wonderwords 2.2.0 word lists; nltk 3.9.1 Punkt + punkt_tab",
    "retry loops raise instead of spinning when the smallest haystack does "
    "not fit",
)


# ---------------------------------------------------------------------------
# metrics (scripts/eval/synthetic/constants.py, scripts/eval/evaluate.py)
# ---------------------------------------------------------------------------

def postprocess_pred(predict_str: str) -> str:
    predict_str = predict_str.strip()
    np_pattern = re.compile(r"[\x00-\x1f]")
    return np_pattern.sub("\n", predict_str).strip()


def string_match_part(preds, refs):
    score = sum([max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref])
                 for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


def string_match_all(preds, refs):
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref])
                 / len(ref) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


_METRIC_FNS = {"string_match_all": string_match_all,
               "string_match_part": string_match_part}


def item_score(metric: str, pred: str, refs: list) -> float:
    """The per-item term of RULER's metric, in 0..1 (unrounded)."""
    if metric == "string_match_part":
        return max(1.0 if r.lower() in pred.lower() else 0.0 for r in refs)
    return sum(1.0 if r.lower() in pred.lower() else 0.0 for r in refs) / len(refs)


def context_key(ctx) -> str:
    """``32k`` / ``32768`` -> ``32k``."""
    return f"{context_tokens(ctx) // 1024}k" if context_tokens(ctx) % 1024 == 0 \
        else str(context_tokens(ctx))


def context_tokens(ctx) -> int:
    s = str(ctx).strip().lower()
    if s.endswith("k"):
        return int(s[:-1]) * 1024
    return int(s)


# ---------------------------------------------------------------------------
# RNG helpers
# ---------------------------------------------------------------------------

class LegacyNumpyRandom:
    """``np.random.seed(n)`` + ``np.random.randint(low, high)`` (legacy
    RandomState: MT19937 ``init_genrand`` seeding, masked rejection sampling
    on 32-bit draws), on the stdlib Mersenne Twister."""

    def __init__(self, seed: int):
        key, s = [], seed & 0xFFFFFFFF
        for pos in range(624):
            key.append(s)
            s = (1812433253 * (s ^ (s >> 30)) + pos + 1) & 0xFFFFFFFF
        self._mt = random.Random()
        self._mt.setstate((3, tuple(key) + (624,), None))

    def randint(self, low: int, high: int) -> int:
        rng = high - 1 - low
        if rng < 0 or rng > 0xFFFFFFFE:
            raise ValueError("randint range unsupported")
        mask = rng
        for shift in (1, 2, 4, 8, 16):
            mask |= mask >> shift
        while True:
            v = self._mt.getrandbits(32) & mask
            if v <= rng:
                return low + v


# np.round(np.linspace(0, 100, num=40, endpoint=True)).astype(int)
DEPTHS = [int(round(i * (100 / 39))) for i in range(39)] + [100]
# scipy.special.zeta(2.0) (== pi**2 / 6 bit for bit)
ZETA_2 = 1.6449340668482264


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def set_root(runtime_dir=None) -> Path:
    return corpus_root(SET_ID, runtime_dir or default_runtime_dir())


def essay_path(runtime_dir=None) -> Path:
    return set_root(runtime_dir) / "sources" / ESSAY_FILE


class _HTMLText:
    """Stdlib stand-in for ``html2text`` (ignore_images, ignore_tables,
    inline links) over the first ``<font>`` element, as RULER's
    ``soup.find('font')`` selects it."""

    def __init__(self):

        outer = self

        class P(HTMLParser):
            def handle_starttag(self, tag, attrs):
                outer.start(tag, dict(attrs))

            def handle_startendtag(self, tag, attrs):
                outer.start(tag, dict(attrs))
                if tag not in ("br", "img", "hr", "p"):
                    outer.end(tag)

            def handle_endtag(self, tag):
                outer.end(tag)

            def handle_data(self, data):
                outer.data(data)

        self.parser = P(convert_charrefs=True)
        self.depth = 0          # nesting inside the first <font>
        self.done = False
        self.out = []
        self.links = []
        self.pre = 0

    def start(self, tag, attrs):
        if self.done:
            return
        if self.depth == 0:
            if tag == "font":
                self.depth = 1
            return
        if tag == "font":
            self.depth += 1
        elif tag == "br":
            self.out.append("  \n")
        elif tag in ("p", "div", "blockquote", "ul", "ol", "table", "tr",
                     "h1", "h2", "h3", "h4", "center"):
            self.out.append("\n\n")
        elif tag == "li":
            self.out.append("\n  * ")
        elif tag in ("b", "strong"):
            self.out.append("**")
        elif tag in ("i", "em"):
            self.out.append("_")
        elif tag == "a":
            self.links.append(attrs.get("href"))
            if attrs.get("href"):
                self.out.append("[")
        elif tag in ("pre", "xmp"):
            self.pre += 1
            self.out.append("\n\n")

    def end(self, tag):
        if self.done or self.depth == 0:
            return
        if tag == "font":
            self.depth -= 1
            if self.depth == 0:
                self.done = True
        elif tag in ("b", "strong"):
            self.out.append("**")
        elif tag in ("i", "em"):
            self.out.append("_")
        elif tag == "a":
            href = self.links.pop() if self.links else None
            if href:
                self.out.append(f"]({href})")
        elif tag in ("p", "div", "blockquote", "ul", "ol", "table"):
            self.out.append("\n\n")
        elif tag in ("pre", "xmp"):
            self.pre = max(0, self.pre - 1)
            self.out.append("\n\n")

    def data(self, data):
        if self.done or self.depth == 0:
            return
        self.out.append(data if self.pre else re.sub(r"\s+", " ", data))

    def convert(self, html: str) -> str:
        self.parser.feed(html)
        self.parser.close()
        text = "".join(self.out)
        text = re.sub(r"[ \t]*\n[ \t]*\n[\s]*", "\n\n", text)
        return text.strip() + "\n\n"


def html_to_text(html: str) -> str:
    return _HTMLText().convert(html)


def _essay_urls() -> list:
    return [line.strip() for line in
            (VENDOR_DIR / "PaulGrahamEssays_URLs.txt").read_text().splitlines()]


def _fetch(url: str, timeout=60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Python-urllib/3.11"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def build_essays(runtime_dir=None, *, record=False, fetch=_fetch) -> Path:
    """Assemble RULER's ``PaulGrahamEssays.json`` from its URL list.

    Every source's extracted text is checked against ``essay_sources.json``
    (``text_sha256``) and so is the result; ``record=True`` (re)writes that
    pin file instead."""
    pins = json.loads(ESSAY_SOURCES.read_text()) if ESSAY_SOURCES.exists() else None
    if pins is None and not record:
        raise E.EvalDataError(f"{ESSAY_SOURCES} missing")
    repo_commit = (pins or {}).get("needlehaystack_commit") or _NIAH_REPO_COMMIT
    repo, html, sources = {}, {}, []
    for url in _essay_urls():
        fetch_url = url
        if ".html" not in url:
            fetch_url = url.replace(
                "https://github.com/gkamradt/LLMTest_NeedleInAHaystack/raw/main/",
                f"https://raw.githubusercontent.com/gkamradt/"
                f"LLMTest_NeedleInAHaystack/{repo_commit}/")
        entry = {"url": url, "fetched": fetch_url}
        try:
            raw = fetch(fetch_url)
        except Exception as exc:  # noqa: BLE001 — RULER skips failed downloads
            entry["error"] = f"{type(exc).__name__}: {exc}"[:200]
            sources.append(entry)
            continue
        entry["raw_sha256"] = _sha256_bytes(raw)
        if ".html" in url:
            name = url.split("/")[-1].replace(".html", ".txt")
            try:
                # RULER: website.read().decode("unicode_escape", "utf-8"); an
                # undecodable page is skipped ("Fail download").
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    content = raw.decode("unicode_escape", "utf-8")
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"decode: {type(exc).__name__}"
                sources.append(entry)
                continue
            html[name] = html_to_text(content)
            text_of = html[name]
        else:
            name = url.split("/")[-1]
            repo[name] = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            text_of = repo[name]
        entry["file"] = name
        # paulgraham.com appends a per-request server/timestamp comment, so
        # the pin is the extracted text; the raw hash is informational.
        entry["text_sha256"] = _sha256_bytes(text_of.encode("utf-8"))
        sources.append(entry)
    text = "".join(repo[k] for k in sorted(repo)) + "".join(html[k] for k in sorted(html))
    blob = json.dumps({"text": text}).encode("utf-8")
    out = essay_path(runtime_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    if record:
        ESSAY_SOURCES.write_text(json.dumps({
            "ruler_commit": RULER_COMMIT,
            "url_list": f"{RULER_REPO}/blob/{RULER_COMMIT}/scripts/data/"
                        "synthetic/json/PaulGrahamEssays_URLs.txt",
            "needlehaystack_commit": repo_commit,
            "converter": "benchlib.evals.ruler.html_to_text",
            "assembled": {"name": ESSAY_FILE, "sha256": _sha256_bytes(blob),
                          "chars": len(text), "repo_files": len(repo),
                          "html_files": len(html)},
            "sources": sources}, indent=1) + "\n")
    else:
        want = {s["url"]: s.get("text_sha256") for s in pins["sources"]}
        got = {s["url"]: s.get("text_sha256") for s in sources}
        bad = sorted(u for u in want if want[u] != got.get(u))
        if bad:
            raise E.EvalDataError(f"{len(bad)} essay sources differ from the "
                                  f"pins (first: {bad[0]})")
        if _sha256_bytes(blob) != pins["assembled"]["sha256"]:
            raise E.EvalDataError("assembled essays differ from the pinned sha256")
    tmp = out.with_suffix(".part")
    tmp.write_bytes(blob)
    tmp.rename(out)
    return out


_NIAH_REPO_COMMIT = "021385d68d3202e37893e9d3cd29011c569abe30"


class Sources:
    """Builder inputs, loaded lazily and verified against their pins."""

    def __init__(self, runtime_dir=None):
        self.runtime_dir = runtime_dir

    @lru_cache(maxsize=None)
    def essay_text(self) -> str:
        path = essay_path(self.runtime_dir)
        pins = json.loads(ESSAY_SOURCES.read_text())
        if not path.exists():
            raise E.EvalDataError(f"{path} missing; run `python3.11 -m "
                                  "benchlib.evals.ruler essays`")
        if _sha256_file(path) != pins["assembled"]["sha256"]:
            raise E.EvalDataError(f"{path}: sha256 differs from the pin")
        return json.loads(path.read_text(encoding="utf-8"))["text"]

    @lru_cache(maxsize=None)
    def essay_haystack(self) -> list:
        return re.sub(r"\s+", " ", self.essay_text()).split(" ")

    @lru_cache(maxsize=None)
    def punkt(self):
        from benchlib.vendor.ruler import punkt
        return punkt.load_punkt_params(E.path_for("ruler-punkt-tab", self.runtime_dir))

    def sent_tokenize(self, text: str) -> list:
        from benchlib.vendor.ruler import punkt
        return punkt.sent_tokenize(text, self.punkt())

    @staticmethod
    def wordlist(name: str) -> list:
        with open(VENDOR_DIR / "wonderwords" / name, encoding="utf-8") as f:
            return [w.rstrip() for w in f.readlines()]

    @lru_cache(maxsize=None)
    def niah_words(self) -> list:
        nouns = self.wordlist("nounlist.txt")
        adjs = self.wordlist("adjectivelist.txt")
        return sorted(set(f"{adj}-{noun}" for adj in adjs for noun in nouns))

    @lru_cache(maxsize=None)
    def randle_words(self) -> list:
        path = E.path_for("ruler-english-words", self.runtime_dir)
        return list(json.loads(path.read_text(encoding="utf-8")).values())

    @lru_cache(maxsize=None)
    def qa(self, dataset: str):
        if dataset == "squad":
            data = json.loads(E.path_for("ruler-squad-dev-v2", self.runtime_dir)
                              .read_text(encoding="utf-8"))
            total_docs = [p["context"] for d in data["data"] for p in d["paragraphs"]]
            total_docs = sorted(list(set(total_docs)))
            idx = {c: i for i, c in enumerate(total_docs)}
            qas = []
            for d in data["data"]:
                more_docs = [idx[p["context"]] for p in d["paragraphs"]]
                for p in d["paragraphs"]:
                    for q in p["qas"]:
                        if not q["is_impossible"]:
                            qas.append({
                                "query": q["question"],
                                "outputs": [a["text"] for a in q["answers"]],
                                "context": [idx[p["context"]]],
                                "more_context": [i for i in more_docs
                                                 if i != idx[p["context"]]]})
            return qas, total_docs
        if dataset == "hotpotqa":
            data = json.loads(E.path_for("ruler-hotpotqa-dev-distractor",
                                         self.runtime_dir).read_text(encoding="utf-8"))
            total_docs = [f"{t}\n{''.join(p)}" for d in data for t, p in d["context"]]
            total_docs = sorted(list(set(total_docs)))
            idx = {c: i for i, c in enumerate(total_docs)}
            qas = [{"query": d["question"], "outputs": [d["answer"]],
                    "context": [idx[f"{t}\n{''.join(p)}"] for t, p in d["context"]]}
                   for d in data]
            return qas, total_docs
        raise NotImplementedError(dataset)

    def receipt(self) -> dict:
        pins = json.loads(ESSAY_SOURCES.read_text())
        return {"essays": {"file": ESSAY_FILE, "sha256": pins["assembled"]["sha256"],
                           "pins": "benchlib/vendor/ruler/essay_sources.json",
                           "sources": sum(1 for s in pins["sources"] if s.get("text_sha256"))},
                "wonderwords": {"version": "2.2.0", "sha256": {
                    n: _sha256_file(VENDOR_DIR / "wonderwords" / n)
                    for n in ("nounlist.txt", "adjectivelist.txt", "verblist.txt")}},
                "punkt": "nltk 3.9.1 PunktTokenizer('english') over punkt_tab",
                "dataset": E.dataset_receipt(*_PIN_KEYS)}


_PIN_KEYS = ("ruler-squad-dev-v2", "ruler-hotpotqa-dev-distractor",
             "ruler-english-words", "ruler-punkt-tab")


class _NoFit(RuntimeError):
    pass


def _split_prefix(input_text: str, base: str):
    """RULER: rfind the first 10 characters of the answer prefix."""
    i = input_text.rfind(BASE_TASKS[base]["answer_prefix"][:10])
    return input_text[:i], input_text[i:]


def _base_template(base: str) -> str:
    # prepare.py: Templates['base'].format(task_template=...) + answer_prefix
    return "{task_template}".format(task_template=BASE_TASKS[base]["template"]) \
        + BASE_TASKS[base].get("answer_prefix", "")


def _binary_search(gen, count, lower, upper, budget):
    """RULER's haystack-size binary search (largest size that fits)."""
    best = None
    while lower <= upper:
        mid = (lower + upper) // 2
        text = gen(mid)
        if count(text) + budget["extra"] <= budget["max"]:
            best, lower = mid, mid + 1
        else:
            upper = mid - 1
    return best


def _fit(gen_sample, size, incremental, count, extra, max_len):
    """RULER's per-sample retry loop: shrink by ``incremental`` until the
    sample fits; returns (result, length)."""
    while True:
        try:
            out = gen_sample(size)
            length = count(out[0]) + extra
            if length > max_len:
                raise ValueError(f"{length} exceeds max_seq_length.")
            return out, length
        except Exception:  # noqa: BLE001 — RULER retries on any failure
            if size > incremental:
                size -= incremental
            else:
                raise _NoFit(f"no haystack size fits {max_len} tokens")


# ---------------------------------------------------------------------------
# generators (scripts/data/synthetic/*.py)
# ---------------------------------------------------------------------------

def gen_niah(a, max_seq_length, num_samples, seed, count, src):
    rng = random.Random(seed)
    num_needle_k = max(a["num_needle_k"], a["num_needle_q"])
    tok_gen = BASE_TASKS["niah"]["tokens_to_generate"]
    needle = "One of the special magic {type_needle_v} for {key} is: {value}."
    if a["type_haystack"] == "essay":
        haystack = src.essay_haystack()
    elif a["type_haystack"] == "noise":
        haystack = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    elif a["type_haystack"] == "needle":
        haystack = needle
    else:
        raise NotImplementedError(a["type_haystack"])
    words = src.niah_words() if "words" in (a["type_needle_k"], a["type_needle_v"]) else None

    def generate_random(kind):
        if kind == "numbers":
            return str(rng.randint(10 ** 6, 10 ** 7 - 1))
        if kind == "words":
            return rng.choice(words)
        if kind == "uuids":
            return str(uuid.UUID(int=rng.getrandbits(128), version=4))
        raise NotImplementedError(kind)

    def generate_input_output(num_haystack):
        keys, values, needles = [], [], []
        for _ in range(num_needle_k):
            keys.append(generate_random(a["type_needle_k"]))
            value = []
            for _ in range(a["num_needle_v"]):
                value.append(generate_random(a["type_needle_v"]))
                needles.append(needle.format(type_needle_v=a["type_needle_v"],
                                             key=keys[-1], value=value[-1]))
            values.append(value)
        random.Random(seed).shuffle(needles)
        if a["type_haystack"] == "essay":
            if num_haystack <= len(haystack):
                text = " ".join(haystack[:num_haystack])
            else:
                repeats = (num_haystack + len(haystack) - 1) // len(haystack)
                text = " ".join((haystack * repeats)[:num_haystack])
            document_sents = src.sent_tokenize(text.strip())
            insertion_positions = [0] + sorted(
                [int(len(document_sents) * (depth / 100))
                 for depth in rng.sample(DEPTHS, len(needles))]) + [len(document_sents)]
            document_sents_list = []
            for i in range(1, len(insertion_positions)):
                last_pos = insertion_positions[i - 1]
                next_pos = insertion_positions[i]
                document_sents_list.append(" ".join(document_sents[last_pos:next_pos]))
                if i - 1 < len(needles):
                    document_sents_list.append(needles[i - 1])
            context = " ".join(document_sents_list)
        else:
            if a["type_haystack"] == "noise":
                sentences = [haystack] * num_haystack
            else:
                sentences = [haystack.format(type_needle_v=a["type_needle_v"],
                                             key=generate_random(a["type_needle_k"]),
                                             value=generate_random(a["type_needle_v"]))
                             for _ in range(num_haystack)]
            indexes = sorted(rng.sample(range(num_haystack), len(needles)), reverse=True)
            for index, element in zip(indexes, needles):
                sentences.insert(index, element)
            context = "\n".join(sentences)
        indices = rng.sample(range(num_needle_k), a["num_needle_q"])
        queries = [keys[i] for i in indices]
        answers = [x for i in indices for x in values[i]]
        query = (", ".join(queries[:-1]) + ", and " + queries[-1]
                 if len(queries) > 1 else queries[0])
        template = _base_template("niah")
        type_needle_v = a["type_needle_v"]
        if a["num_needle_q"] * a["num_needle_v"] == 1:
            template = template.replace("Some", "A")
            template = template.replace("are all", "is")
            template = template.replace("are", "is")
            template = template.replace("answers", "answer")
            type_needle_v = type_needle_v[:-1]
        input_text = template.format(type_needle_v=type_needle_v, context=context,
                                     query=query)
        return input_text, answers

    incremental = {"essay": 500, "noise": 25, "needle": 25}[a["type_haystack"]]
    if a["type_haystack"] != "essay" and max_seq_length < 4096:
        incremental = 5
    sample_input_text, _ = generate_input_output(incremental)
    tokens_per_haystack = count(sample_input_text) / incremental
    estimated_max = int((max_seq_length / tokens_per_haystack) * 3)
    num_haystack = _binary_search(
        lambda n: generate_input_output(n)[0], count, incremental,
        max(estimated_max, incremental * 2),
        {"extra": tok_gen, "max": max_seq_length}) or incremental
    out = []
    for index in range(num_samples):
        (input_text, answer), length = _fit(generate_input_output, num_haystack,
                                            incremental, count, tok_gen,
                                            max_seq_length)
        input_text, answer_prefix = _split_prefix(input_text, "niah")
        answer_pos = input_text.find(answer[0])
        out.append({"index": index, "input": input_text, "outputs": answer,
                    "length": length, "length_w_model_temp": length,
                    "answer_prefix": answer_prefix,
                    "token_position_answer": count(input_text[:answer_pos]),
                    "haystack_size": num_haystack})
    return out


def gen_vt(a, max_seq_length, num_samples, seed, count, src):
    rng = random.Random(seed)
    nrng = LegacyNumpyRandom(seed)
    tokens_to_generate_arg = BASE_TASKS["variable_tracking"]["tokens_to_generate"]
    num_chains, num_hops = a["num_chains"], a["num_hops"]
    if a["type_haystack"] == "essay":
        haystack = src.essay_haystack()
    elif a["type_haystack"] == "noise":
        haystack = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
    else:
        raise NotImplementedError(a["type_haystack"])
    base_template = _base_template("variable_tracking")

    def generate_chains(is_icl):
        k = 5 if not is_icl else 3
        hops = num_hops if not is_icl else min(10, num_hops)
        vars_all = ["".join(rng.choices(string.ascii_uppercase, k=k)).upper()
                    for _ in range((hops + 1) * num_chains)]
        while len(set(vars_all)) < num_chains * (hops + 1):
            vars_all.append("".join(rng.choices(string.ascii_uppercase, k=k)).upper())
        vars_ret, chains_ret = [], []
        for i in range(0, len(vars_all), hops + 1):
            this_vars = vars_all[i:i + hops + 1]
            vars_ret.append(this_vars)
            if is_icl:
                this_chain = [f"VAR {this_vars[0]} = 12345"]
            else:
                this_chain = [f"VAR {this_vars[0]} = {str(nrng.randint(10000, 99999))}"]
            for j in range(hops):
                this_chain.append(f"VAR {this_vars[j + 1]} = VAR {this_vars[j]} ")
            chains_ret.append(this_chain)
        return vars_ret, chains_ret

    def shuffle_sublists_heap(lst):
        heap = []
        for i in range(len(lst)):
            heapq.heappush(heap, (rng.random(), i, 0))
        shuffled_result = []
        while heap:
            _, list_idx, elem_idx = heapq.heappop(heap)
            shuffled_result.append(lst[list_idx][elem_idx])
            if elem_idx + 1 < len(lst[list_idx]):
                heapq.heappush(heap, (rng.random(), list_idx, elem_idx + 1))
        return shuffled_result

    def generate_input_output(num_noises, is_icl):
        vars_, chains = generate_chains(is_icl)
        value = chains[0][0].split("=")[-1].strip()
        if a["type_haystack"] == "essay":
            text = " ".join(haystack[:num_noises])
            document_sents = src.sent_tokenize(text.strip())
            chains_flat = shuffle_sublists_heap(chains)
            insertion_positions = [0] + sorted(
                [int(len(document_sents) * (depth / 100))
                 for depth in rng.sample(DEPTHS, len(chains_flat))]) + [len(document_sents)]
            parts = []
            for i in range(1, len(insertion_positions)):
                parts.append(" ".join(document_sents[insertion_positions[i - 1]:
                                                     insertion_positions[i]]))
                if i - 1 < len(chains_flat):
                    parts.append(chains_flat[i - 1].strip() + ".")
            context = " ".join(parts)
        else:
            sentences = [haystack] * num_noises
            for chain in chains:
                positions = list(sorted(rng.sample(range(len(sentences)), len(chain))))
                for insert_pi, j in zip(positions, range(len(chain))):
                    sentences.insert(insert_pi + j, chain[j])
            context = "\n".join(sentences)
        context = context.replace(". \n", ".\n")
        # the template equals TASKS template + answer_prefix (base model
        # template), so the is_icl rewrite is a no-op
        input_text = base_template.format(context=context, query=value,
                                          num_v=num_hops + 1)
        return input_text, vars_[0]

    def randomize_icl(icl_example):
        icl_tgt = icl_example.strip().split()[-num_hops - 1:]
        for item in icl_tgt:
            new_item = "".join(rng.choices(string.ascii_uppercase, k=len(item))).upper()
            icl_example = icl_example.replace(item, new_item)
        new_value = str(nrng.randint(10000, 99999))
        return icl_example.replace("12345", new_value)

    def sys_vartrack(num_samples_, max_len, icl_example=None, final_output=False):
        add_fewshot = True
        tokens_to_generate = tokens_to_generate_arg if icl_example is not None else 0
        if icl_example:
            incremental = 500 if a["type_haystack"] == "essay" else 10
            if a["type_haystack"] != "essay" and max_seq_length < 4096:
                incremental = 5
        else:
            incremental = 50 if a["type_haystack"] == "essay" else 5
        example_tokens = 0
        if add_fewshot and icl_example is not None:
            icl_example = icl_example["input"] + " " + " ".join(icl_example["outputs"]) + "\n"
            example_tokens = count(icl_example)
        is_icl = add_fewshot & (icl_example is None)
        sample_input_text, _ = generate_input_output(incremental, is_icl)
        tokens_per_haystack = count(sample_input_text) / incremental
        estimated_max = int((max_len / tokens_per_haystack) * 3)
        num_noises = _binary_search(
            lambda n: generate_input_output(n, is_icl)[0], count, incremental,
            max(estimated_max, incremental * 2),
            {"extra": example_tokens + tokens_to_generate, "max": max_len}) or incremental
        out = []
        for index in range(num_samples_):
            def sample(n):
                input_text, answer = generate_input_output(n, is_icl)
                if add_fewshot and icl_example is not None:
                    cutoff = input_text.index(BASE_TASKS["variable_tracking"]["template"][:20])
                    input_text = (input_text[:cutoff] + randomize_icl(icl_example)
                                  + "\n" + input_text[cutoff:])
                return input_text, answer
            (input_text, answer), length = _fit(sample, num_noises, incremental,
                                                count, tokens_to_generate, max_len)
            rec = {"index": index, "input": input_text, "outputs": answer,
                   "length": length}
            if final_output:
                rec["input"], rec["answer_prefix"] = _split_prefix(
                    input_text, "variable_tracking")
                rec["length_w_model_temp"] = length
                rec["haystack_size"] = num_noises
            out.append(rec)
        return out

    icl = sys_vartrack(1, 500)[0]
    return sys_vartrack(num_samples, max_seq_length, icl_example=icl, final_output=True)


def gen_cwe(a, max_seq_length, num_samples, seed, count, src):
    rng = random.Random(seed)
    tok_gen = BASE_TASKS["common_words_extraction"]["tokens_to_generate"]
    words = src.wordlist("nounlist.txt") + src.wordlist("adjectivelist.txt") \
        + src.wordlist("verblist.txt")
    words = sorted(list(set(words)))
    random.Random(seed).shuffle(words)
    template = _base_template("common_words_extraction")
    num_fewshot, num_cw = 1, a["num_cw"]

    def get_example(num_words, common_repeats=30, uncommon_repeats=3, common_nums=10):
        if num_words <= len(words):
            word_list_full = rng.sample(words, num_words)
        else:
            word_list_full = rng.sample(src.randle_words(), num_words)
        common, uncommon = word_list_full[:common_nums], word_list_full[common_nums:]
        word_list = common * int(common_repeats) + uncommon * int(uncommon_repeats)
        random.Random(seed).shuffle(word_list)
        context = " ".join([f"{i + 1}. {word}" for i, word in enumerate(word_list)])
        return context, common

    def generate_input_output(num_words):
        few_shots = []
        if max_seq_length < 4096:
            for _ in range(num_fewshot):
                few_shots.append(get_example(20, 3, 1, num_cw))
            context, answer = get_example(num_words, 6, 1, num_cw)
        else:
            for _ in range(num_fewshot):
                few_shots.append(get_example(40, 10, 3, num_cw))
            context, answer = get_example(num_words, a["freq_cw"], a["freq_ucw"], num_cw)
        for n in range(len(few_shots)):
            few_shots[n] = template.format(num_cw=num_cw, context=few_shots[n][0],
                                           query="") + " " + " ".join(
                [f"{i + 1}. {word}" for i, word in enumerate(few_shots[n][1])])
        input_text = template.format(num_cw=num_cw, context=context, query="")
        return "\n".join(few_shots) + "\n" + input_text, answer

    incremental = 10
    sample_input_text, _ = generate_input_output(4096)
    tokens_per_words = count(sample_input_text) / 4096
    estimated_max_words = int(max_seq_length // tokens_per_words) * 2
    num_words = _binary_search(
        lambda n: generate_input_output(n)[0], count, incremental,
        max(estimated_max_words, incremental * 2),
        {"extra": tok_gen, "max": max_seq_length}) or incremental
    out = []
    for index in range(num_samples):
        (input_text, answer), length = _fit(generate_input_output, num_words,
                                            incremental, count, tok_gen,
                                            max_seq_length)
        input_text, answer_prefix = _split_prefix(input_text, "common_words_extraction")
        out.append({"index": index, "input": input_text, "outputs": answer,
                    "length": length, "length_w_model_temp": length,
                    "answer_prefix": answer_prefix, "haystack_size": num_words})
    return out


def gen_fwe(a, max_seq_length, num_samples, seed, count, src):
    rng = random.Random(seed)
    tokens_to_generate = BASE_TASKS["freq_words_extraction"]["tokens_to_generate"]
    alpha, coded_wordlen = a["alpha"], 6
    if alpha != 2.0:
        raise NotImplementedError("zeta is pinned for alpha 2.0 only")
    template = _base_template("freq_words_extraction")

    def generate_input_output(max_len, num_words=-1, vocab_size=2000, incremental=10):
        vocab = ["".join(rng.choices(string.ascii_lowercase, k=coded_wordlen))
                 for _ in range(vocab_size)]
        while len(set(vocab)) < vocab_size:
            vocab.append("".join(rng.choices(string.ascii_lowercase, k=coded_wordlen)))
        vocab = sorted(list(set(vocab)))
        random.Random(seed).shuffle(vocab)
        vocab[0] = "..."

        def gen_text(n):
            # num_words*(k**-alpha)/zeta(alpha), .astype(int)
            counts = [int(n * (k ** -alpha) / ZETA_2) for k in range(1, len(vocab) + 1)]
            sampled = [x for w, zi in zip(vocab, counts) for x in [w] * zi]
            random.Random(seed).shuffle(sampled)
            return template.format(context=" ".join(sampled), query=""), vocab[1:4]

        if num_words > 0:
            text, answer = gen_text(num_words)
            while count(text) > max_len:
                num_words -= incremental
                text, answer = gen_text(num_words)
        else:
            num_words = max_len // coded_wordlen
            text, answer = gen_text(num_words)
            while count(text) < max_len:
                num_words += incremental
                text, answer = gen_text(num_words)
            num_words -= incremental
        text, answer = gen_text(num_words)
        return text, answer, num_words

    max_len = max_seq_length - tokens_to_generate
    vocab_size = max_len // 50
    _, _, num_example_words = generate_input_output(
        max_len, vocab_size=vocab_size, incremental=max_len // 32)
    out = []
    for index in range(num_samples):
        input_text, answer, _ = generate_input_output(
            max_len, num_words=num_example_words, vocab_size=vocab_size,
            incremental=max_len // 32)
        length = count(input_text) + tokens_to_generate
        input_text, answer_prefix = _split_prefix(input_text, "freq_words_extraction")
        out.append({"index": index, "input": input_text, "outputs": answer,
                    "length": length, "length_w_model_temp": length,
                    "answer_prefix": answer_prefix,
                    "haystack_size": num_example_words})
    return out


def gen_qa(a, max_seq_length, num_samples, seed, count, src):
    rng = random.Random(seed)
    tok_gen = BASE_TASKS["qa"]["tokens_to_generate"]
    qas, docs = src.qa(a["dataset"])
    template = _base_template("qa")

    def generate_input_output(index, num_docs):
        curr_q = qas[index]["query"]
        curr_a = qas[index]["outputs"]
        curr_docs = qas[index]["context"]
        curr_more = qas[index].get("more_context", [])
        if num_docs < len(docs):
            if (num_docs - len(curr_docs)) > len(curr_more):
                exclude = set(curr_docs + curr_more)
                addition_docs = [i for i in range(len(docs)) if i not in exclude]
                all_docs = curr_docs + curr_more + rng.sample(
                    addition_docs, max(0, num_docs - len(curr_docs) - len(curr_more)))
            else:
                all_docs = curr_docs + rng.sample(curr_more, num_docs - len(curr_docs))
            all_docs = [docs[idx] for idx in all_docs]
        else:
            repeats = (num_docs + len(docs) - 1) // len(docs)
            all_docs = (docs * repeats)[:num_docs]
        random.Random(seed).shuffle(all_docs)
        context = "\n\n".join([f"Document {i + 1}:\n{d}" for i, d in enumerate(all_docs)])
        return template.format(context=context, query=curr_q), curr_a

    incremental = 10
    sample_input_text, _ = generate_input_output(0, incremental)
    tokens_per_doc = count(sample_input_text) / incremental
    estimated_max_docs = int((max_seq_length / tokens_per_doc) * 3)
    num_docs = _binary_search(
        lambda n: generate_input_output(0, n)[0], count, incremental,
        max(estimated_max_docs, incremental * 2),
        {"extra": tok_gen, "max": max_seq_length}) or incremental
    out = []
    for index in range(num_samples):
        (input_text, answer), length = _fit(
            lambda n: generate_input_output(index, n), num_docs, incremental,
            count, tok_gen, max_seq_length)
        input_text, answer_prefix = _split_prefix(input_text, "qa")
        out.append({"index": index, "input": input_text, "outputs": answer,
                    "length": length, "length_w_model_temp": length,
                    "answer_prefix": answer_prefix, "haystack_size": num_docs})
    return out


GENERATORS = {"niah": gen_niah, "variable_tracking": gen_vt,
              "common_words_extraction": gen_cwe,
              "freq_words_extraction": gen_fwe, "qa": gen_qa}


def generate_task(task, max_seq_length, num_samples, seed, count, src) -> list:
    """RULER's ``prepare.py --task <task>`` for one context: the records."""
    base, args = TASK_CONFIGS[task]
    return GENERATORS[base](args, max_seq_length, num_samples, seed, count, src)


# ---------------------------------------------------------------------------
# frozen sets
# ---------------------------------------------------------------------------

def _hf_counter(tokenizer_path):
    """Token count as RULER's HFTokenizer.text_to_tokens (``tokenize``: no
    special tokens), from a ``tokenizer.json``."""
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover — environment
        raise SystemExit("build needs the `tokenizers` package (e.g. "
                         "backends/mtplx/.venv/bin/python)") from exc
    tok = Tokenizer.from_file(str(tokenizer_path))

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)
    count.encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    return count


def _shared_prefix_stats(records, encode) -> dict:
    """Longest token prefix each item shares with an earlier item of the
    same task (what prefix caching could reuse within the set)."""
    out = {}
    by_task = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(encode(r["input"] + r["answer_prefix"]))
    for task, seqs in by_task.items():
        shared = []
        for i, s in enumerate(seqs):
            best = 0
            for t in seqs[:i]:
                n = 0
                for x, y in zip(s, t):
                    if x != y:
                        break
                    n += 1
                best = max(best, n)
            shared.append(best)
        out[task] = {"mean": round(sum(shared) / len(shared), 1), "max": max(shared)}
    return out


def build_set(tokenizer_path, contexts, n, seed, out_dir, runtime_dir=None,
              *, count=None, tasks=TASKS, log=print, src=None) -> dict:
    """Generate and freeze RULER sets for ``contexts``; returns the manifest."""
    count = count or _hf_counter(tokenizer_path)
    src = src or Sources(runtime_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "set_id": SET_ID, "format": SET_FORMAT,
        "ruler": {"repo": RULER_REPO, "commit": RULER_COMMIT,
                  "model_template_type": "base"},
        "seed": seed, "n": n, "tasks": list(tasks),
        "tokenizer": {"path": str(tokenizer_path),
                      "sha256": _sha256_file(tokenizer_path) if tokenizer_path else None},
        "sources": src.receipt(), "contexts": {}}
    for ctx in contexts:
        key, max_len = context_key(ctx), context_tokens(ctx)
        records = []
        for task in tasks:
            base = TASK_CONFIGS[task][0]
            log(f"[ruler build] {key} {task}", file=sys.stderr, flush=True)
            for rec in generate_task(task, max_len, n, seed, count, src):
                records.append({
                    "id": f"{task}.{rec['index']:03d}", "task": task,
                    "context": key, "max_seq_length": max_len,
                    "tokens_to_generate": BASE_TASKS[base]["tokens_to_generate"],
                    "metric": METRICS[base],
                    "prompt_tokens": count(rec["input"] + rec["answer_prefix"]),
                    **rec})
        path = out_dir / f"ruler-{key}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                json.dump(rec, f, ensure_ascii=True)
                f.write("\n")
        per_task = {}
        for task in tasks:
            rs = [r for r in records if r["task"] == task]
            per_task[task] = {
                "items": len(rs),
                "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
                "prompt_tokens_min": min(r["prompt_tokens"] for r in rs),
                "prompt_tokens_max": max(r["prompt_tokens"] for r in rs),
                "tokens_to_generate": rs[0]["tokens_to_generate"],
                "haystack_size": rs[0].get("haystack_size")}
        encode = getattr(count, "encode", None)
        manifest["contexts"][key] = {
            "file": path.name, "sha256": _sha256_file(path),
            "max_seq_length": max_len, "items": len(records),
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in records),
            "max_new_tokens_total": sum(r["tokens_to_generate"] for r in records),
            "per_task": per_task,
            "shared_prefix_tokens": (_shared_prefix_stats(records, encode)
                                     if encode else None)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def resolve_set_dir(runtime_dir=None) -> Path:
    name = (os.environ.get(RULER_SET_ENV)
            or plugins.first("RULER_DEFAULT_SET") or DEFAULT_SET)
    p = Path(name)
    return p if p.is_absolute() or os.sep in name else set_root(runtime_dir) / name


def load_set(contexts, set_dir=None, runtime_dir=None):
    """(records by context key, receipt) of a frozen set; fails closed."""
    set_dir = Path(set_dir) if set_dir else resolve_set_dir(runtime_dir)
    mpath = set_dir / "manifest.json"
    if not mpath.exists():
        raise E.EvalDataError(
            f"{mpath} missing: build the frozen RULER set first "
            "(`<python with tokenizers> -m benchlib.evals.ruler build "
            "--tokenizer <tokenizer.json> --contexts 32k --out-dir ...`) or point "
            f"{RULER_SET_ENV} at one")
    manifest_bytes = mpath.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (canonical_corpus(manifest.get("set_id") or "") != SET_ID
            or manifest.get("ruler", {}).get("commit") != RULER_COMMIT):
        raise E.EvalDataError(f"{mpath}: not a {SET_ID} set at RULER {RULER_COMMIT[:7]}")
    out, files = {}, {}
    for ctx in contexts:
        key = context_key(ctx)
        spec = manifest["contexts"].get(key)
        if spec is None:
            raise E.EvalDataError(f"{mpath}: no {key} context (has "
                                  f"{sorted(manifest['contexts'])})")
        path = set_dir / spec["file"]
        if not path.exists() or _sha256_file(path) != spec["sha256"]:
            raise E.EvalDataError(f"{path}: missing or sha256 differs from the manifest")
        with open(path, encoding="utf-8") as f:
            out[key] = [json.loads(line) for line in f if line.strip()]
        if len(out[key]) != spec["items"]:
            raise E.EvalDataError(f"{path}: {len(out[key])} items, manifest says "
                                  f"{spec['items']}")
        files[key] = {"file": spec["file"], "sha256": spec["sha256"],
                      "items": spec["items"],
                      "prompt_tokens_total": spec["prompt_tokens_total"]}
    return out, {"set_id": SET_ID, "set_name": set_dir.name,
                 "manifest_sha256": _sha256_bytes(manifest_bytes),
                 "ruler_commit": manifest["ruler"]["commit"],
                 "seed": manifest["seed"], "n": manifest["n"],
                 "tokenizer_sha256": manifest["tokenizer"]["sha256"],
                 "files": files}


# ---------------------------------------------------------------------------
# scorer
# ---------------------------------------------------------------------------

def _body(model, rec, policy) -> tuple[str, dict]:
    return "/v1/chat/completions", {
        "messages": [{"role": "user", "content": rec["input"] + rec["answer_prefix"]}],
        "max_tokens": rec["tokens_to_generate"], "model": model,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False}}


def _cid(mode, rec) -> str:
    return f"ruler.{mode}.{rec['context']}.{rec['task']}.{rec['index']:03d}"


def _aggregate(rows) -> dict:
    """RULER's per-task scores (metric x100, 2 dp), nulls and the average,
    per context."""
    out = {}
    for ctx in sorted({r["context"] for r in rows}, key=context_tokens):
        per_task, nulls = {}, {}
        for task in TASKS:
            rs = [r for r in rows if r["context"] == ctx and r["task"] == task]
            if not rs:
                continue
            fn = _METRIC_FNS[rs[0]["metric"]]
            per_task[task] = fn([r["pred"] for r in rs], [r["label"] for r in rs])
            nulls[task] = f"{sum(len(r['pred']) == 0 for r in rs)}/{len(rs)}"
        out[ctx] = {"per_task": per_task, "nulls": nulls,
                    "average": (round(sum(per_task.values()) / len(per_task), 2)
                                if per_task else None),
                    "complete": len(per_task) == len(TASKS)}
    return out


def run_scorer(run, target, model, modes, workers, cells, samples, *,
               policy=None, prior=None, journal=None, options=None):
    prior = prior or {}
    options = options or {}
    contexts = [context_key(c) for c in (options.get("contexts") or DEFAULT_CONTEXTS)]
    limit = options.get("limit")
    if limit is not None and int(limit) < 1:
        raise ValueError("--limit must be at least 1")
    by_ctx, set_receipt = load_set(contexts)
    items = []
    for ctx in contexts:
        recs = by_ctx[ctx]
        if limit is not None:
            recs = [r for r in recs if r["index"] < int(limit)]
        items.extend(recs)
    results = {}
    for mode in modes:
        def one(rec):
            cid = _cid(mode, rec)
            if cid in prior:
                res, scored = prior[cid]
                if scored is not None:
                    return res, scored
            else:
                path, body = _body(model, rec, policy)
                res = Q._send(journal, cid, target, path, body, policy)
            pred = postprocess_pred(res["text"]) if not res["error"] else ""
            score = item_score(rec["metric"], pred, rec["outputs"])
            return res, {"ok": score == 1.0, "score": score, "task": rec["task"],
                         "context": rec["context"], "index": rec["index"],
                         "metric": rec["metric"], "pred": pred[:2000],
                         "label": rec["outputs"],
                         "prompt_tokens_set": rec["prompt_tokens"]}
        if journal:
            journal.total += sum(_cid(mode, r) not in prior for r in items)
        rows = []
        for rec, (res, scored) in zip(items, Q._fan_out(one, items, workers)):
            cid = _cid(mode, rec)
            cells.append(Q._cell(run.run_id, cid, mode,
                                 [res["error"]] if res["error"] else [],
                                 {"item": rec["id"], "task": rec["task"],
                                  "context": rec["context"], "score": scored["score"],
                                  "ok": scored["ok"], "scorer": scored,
                                  **Q._reused(res)}))
            samples.append(Q._sample(cid, res, scored))
            rows.append({**scored, "error": res["error"],
                         "finish_reason": res["finish_reason"]})
        summary = Q._summary(rows)
        summary["mean_score"] = (round(sum(r["score"] for r in rows) / len(rows), 4)
                                 if rows else None)
        summary["ruler"] = _aggregate(rows)
        results[mode] = summary
    return results, {
        "source": f"NVIDIA RULER {RULER_REPO} @ {RULER_COMMIT}",
        "tasks": {t: {"task": TASK_CONFIGS[t][0], "args": TASK_CONFIGS[t][1],
                      "tokens_to_generate": BASE_TASKS[TASK_CONFIGS[t][0]]["tokens_to_generate"],
                      "metric": METRICS[TASK_CONFIGS[t][0]]} for t in TASKS},
        "templates": {b: {"template": v["template"], "answer_prefix": v["answer_prefix"]}
                      for b, v in BASE_TASKS.items()},
        "model_template_type": "base",
        "request": "chat: one user message = RULER input + answer prefix",
        "contexts": contexts, "limit": limit,
        "max_tokens": {"chat": {t: Q._chat_token_limit(
            BASE_TASKS[TASK_CONFIGS[t][0]]["tokens_to_generate"], policy) for t in TASKS}},
        "temperature": {"chat": Q._chat_temperature(policy)},
        "thinking_policy": policy,
        "chat_template_kwargs": {"enable_thinking": bool(policy and policy["thinking"])},
        "postprocess": "evaluate.py postprocess_pred: strip, [\\x00-\\x1f] -> \\n, strip",
        "score": "per item: RULER metric term in 0..1; per task: metric x100 "
                 "rounded to 2 dp; average: mean of the task scores",
        "ok": "score == 1 (all references found; qa: the answer found)",
        "deviations": list(DEVIATIONS),
        "set": set_receipt}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib.evals.ruler")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate and freeze RULER sets")
    b.add_argument("--tokenizer", required=True, help="the model's tokenizer.json")
    b.add_argument("--contexts", required=True, help="comma list, e.g. 32k,64k")
    b.add_argument("--n", type=int, default=25, help="samples per task")
    b.add_argument("--seed", type=int, default=DEFAULT_SEED)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--tasks", default=None, help="comma list (default: all 13)")
    es = sub.add_parser("essays", help="assemble the pinned Paul Graham essays")
    es.add_argument("--record", action="store_true",
                    help="(re)write essay_sources.json from what is fetched now")
    args = p.parse_args(argv)
    if args.cmd == "essays":
        print(build_essays(record=args.record))
        return 0
    tasks = tuple(t.strip() for t in args.tasks.split(",")) if args.tasks else TASKS
    unknown = [t for t in tasks if t not in TASK_CONFIGS]
    if unknown:
        p.error(f"unknown tasks {unknown}")
    manifest = build_set(args.tokenizer, [c.strip() for c in args.contexts.split(",")],
                         args.n, args.seed, args.out_dir, tasks=tasks)
    for key, spec in manifest["contexts"].items():
        print(f"{key}: {spec['items']} items, {spec['prompt_tokens_total']} prompt "
              f"tokens, {spec['max_new_tokens_total']} max new tokens -> "
              f"{spec['file']} {spec['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
