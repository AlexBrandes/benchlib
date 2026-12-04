"""Document-QA corpus: varied real prose plus questions about it.

The question and prose constants below are the corpus source (they came from
an earlier benchmark runner and are kept verbatim). Provenance is recorded via
``source_path`` + a constant-set fingerprint as ``source_sha256``, so the
corpus is byte-identical on any machine.

Semantics (unchanged from the gateway runner, per design §4 tier 3):
a genuine doc-QA shape — instruction header + tiled real prose sections +
a real question tail — deterministic per token target, cut never mid-word.

Token accounting for v1 is honest-estimate: ``tokenizer_class =
"estimate-4-chars-per-token"`` (matches the gateway's
``estimatePromptTokens``); ``token_count`` = measured chars // 4. The
measured char count is recorded in ``bucket_json``.
"""
from __future__ import annotations

import json
from typing import Iterable, Sequence

from .builder import CorpusEntry, content_sha256

# Questions about the corpus prose (BENCH_QUESTIONS).
BENCH_QUESTIONS = [
    "What's the difference between TCP and UDP, and when would you pick one over the other?",
    "Explain how a hash map works and what happens when two keys collide.",
    "Write a Python function that returns the nth Fibonacci number using memoization.",
    "I'm getting a CORS error when calling my API from the browser. What causes it and how do I fix it?",
    "Summarize the main causes of the 2008 financial crisis in a few sentences.",
    "What are the main trade-offs between SQL and NoSQL databases?",
    "How do I center a div both horizontally and vertically with modern CSS?",
    "Explain the difference between machine learning and deep learning to a non-expert.",
    "What's a good weeknight dinner I can make in about 30 minutes with chicken and rice?",
    "Draft a short, polite email asking a client to pay an invoice that's two weeks overdue.",
    "Why is my Docker container exiting immediately after it starts, and how do I debug it?",
    "What does the `async`/`await` pattern actually do under the hood in JavaScript?",
]
# Document questions (BENCH_DOC_QUESTIONS).
BENCH_DOC_QUESTIONS = [
    "Summarize the key points of the text above in a few bullet points.",
    "Based on the passage above, what are the main themes discussed?",
    "Identify any recurring topics in the document above and briefly explain each.",
    "Write a concise, one-paragraph summary of everything above for a busy reader.",
    "According to the text above, what are the most important takeaways?",
]
# Varied real prose (BENCH_CORPUS) so
# a tiled long context reads like a genuine structured document.
BENCH_CORPUS = [
    "The modern internet grew out of ARPANET, a research network funded in the late 1960s to let universities and defense labs share scarce computing resources. Its designers favored packet switching over dedicated circuits, so that if one link failed, traffic could route around it. That resilience, plus open protocols like TCP/IP published without licensing fees, let independent networks interconnect into a single global system rather than a handful of walled gardens.",
    "Photosynthesis converts light energy into chemical energy stored as sugar. In the chloroplasts of plant cells, chlorophyll absorbs sunlight and uses it to split water molecules, releasing oxygen as a byproduct. The resulting energy carriers drive a cycle of reactions that fix carbon dioxide from the air into glucose. Nearly all the oxygen in Earth's atmosphere, and most of the food chain, ultimately traces back to this process.",
    "A good risotto rewards patience over heat. You toast the rice briefly in fat, then add warm stock one ladle at a time, stirring almost constantly so the grains release their starch and turn creamy without ever drying out or turning to mush. The dish is finished off the heat with cold butter and grated cheese, beaten in vigorously to emulsify the sauce into something glossy that loosely coats the back of a spoon.",
    "Compound interest is often called the most powerful force in personal finance because returns themselves earn returns. A sum invested early has decades to double and redouble, so the final balance depends far more on time in the market than on the size of any single contribution. The same mechanism works against borrowers: unpaid credit-card balances compound monthly, which is why high-interest debt can grow faster than a person can pay it down.",
    "Distant galaxies appear to recede from us in every direction, and the farther away they are, the faster they go. This observation, first quantified by Edwin Hubble, is the cornerstone of the expanding-universe model. Running the expansion backward implies everything was once compressed into an extraordinarily hot, dense state, and the faint microwave glow left over from that early era can still be measured today in every patch of the sky.",
    "Version control lets a team of engineers work on the same codebase without overwriting each other's changes. Each contributor commits small, self-contained units of work with a message explaining the intent, and branches let risky or experimental changes develop in isolation until they are ready to merge. When a bug appears, the recorded history makes it possible to pinpoint exactly which change introduced it and to revert cleanly if necessary.",
    "Sleep is not a passive shutdown but an active period of maintenance for the brain and body. During deep slow-wave sleep the brain consolidates memories from the day, moving them from fragile short-term storage into more durable form, while the glymphatic system clears metabolic waste that accumulates during waking hours. Chronic sleep deprivation degrades attention, mood, and immune function long before a person consciously feels impaired.",
    "The Silk Road was never a single paved highway but a shifting web of overland and maritime routes linking East Asia, Central Asia, the Middle East, and Europe. Merchants rarely traveled the whole length; goods, and just as importantly ideas, religions, and technologies, passed hand to hand across many intermediaries. A bolt of silk that began in a Chinese workshop might change owners a dozen times before reaching a market in the Mediterranean.",
]
BENCH_CHARS_PER_TOKEN = 4  # rough English average, matches estimatePromptTokens

# Canonical ladder rungs (design §5): 128 -> 128k.
LADDER_TARGETS: tuple[int, ...] = (128, 512, 2048, 8192, 32768, 65536, 98304, 131072)

TOKENIZER_CLASS = "estimate-4-chars-per-token"
HEADER = "Read the following document carefully, then answer the question at the end.\n\n"
DOCQA_TIER = "docqa"

#: Provenance pointer recorded in the corpus manifest: the constants in this
#: module (fingerprinted by ``source_fingerprint``).
SOURCE_PATH = "benchlib/corpus/docqa.py#BENCH_QUESTIONS+BENCH_DOC_QUESTIONS+BENCH_CORPUS"


def source_fingerprint() -> str:
    """sha256 over the canonical serialization of the copied constants.

    This is the honest ``source_sha256`` for a promoted-by-copy corpus: it
    binds the fixture set to the exact constant text."""
    payload = json.dumps(
        {
            "questions": BENCH_QUESTIONS,
            "doc_questions": BENCH_DOC_QUESTIONS,
            "corpus": BENCH_CORPUS,
            "chars_per_token": BENCH_CHARS_PER_TOKEN,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return content_sha256(payload.encode("utf-8"))


def _tile_doc(body_chars: int, corpus_index: int) -> str:
    """Tiled ``Section N. <prose>`` document, at least ``body_chars`` long."""
    doc = ""
    sec = 1
    ci = corpus_index
    while len(doc) < body_chars:
        doc += f"Section {sec}. " + BENCH_CORPUS[ci % len(BENCH_CORPUS)] + "\n\n"
        sec += 1
        ci += 1
    return doc


def render_prompt(target_tokens: int, salt: str | None = None) -> str:
    """Deterministic doc-QA prompt for ``target_tokens`` (port of
    ``realisticPrompt()``; same selection/modulo/cut logic => same bytes).

    ``salt`` prepends a nonce line (cold-cache cells); the unsalted body is
    byte-identical either way."""
    target = max(1, min(200000, int(target_tokens)))
    q = BENCH_QUESTIONS[target % len(BENCH_QUESTIONS)]
    # Tiny target: a single plain question is the realistic shape.
    if target <= 40:
        prompt = q
    else:
        target_chars = target * BENCH_CHARS_PER_TOKEN
        dq = BENCH_DOC_QUESTIONS[target % len(BENCH_DOC_QUESTIONS)]
        tail = "\n\nQuestion: " + dq
        body_chars = max(0, target_chars - len(HEADER) - len(tail))
        doc = _tile_doc(body_chars, target % len(BENCH_CORPUS))
        if len(doc) > body_chars:
            doc = doc[:body_chars]
            last_space = doc.rfind(" ")
            if last_space > 0:
                doc = doc[:last_space]  # don't cut mid-word
        prompt = HEADER + doc.rstrip() + tail
    if salt:
        prompt = f"[bench-salt {salt}]\n\n" + prompt
    return prompt


def build_fixtures(
    targets: Sequence[int] = LADDER_TARGETS,
    salt: str | None = None,
) -> list[tuple[CorpusEntry, bytes]]:
    """Build ``(CorpusEntry, bytes)`` pairs for the doc-QA ladder.

    ``token_count`` is the honest 4-chars/token estimate of the measured
    char count (recorded in ``bucket_json`` as ``chars``); no real tokenizer
    is claimed for v1."""
    src_sha = source_fingerprint()
    out: list[tuple[CorpusEntry, bytes]] = []
    for target in targets:
        text = render_prompt(target, salt)
        data = text.encode("utf-8")
        if salt:
            fixture_id = f"docqa-{target}-salt{content_sha256(salt.encode('utf-8'))[:8]}"
        else:
            fixture_id = f"docqa-{target}"
        bucket = {
            "kind": "docqa",
            "target_tokens": int(target),
            "chars": len(text),
            "chars_per_token": BENCH_CHARS_PER_TOKEN,
            "salted": bool(salt),
        }
        entry = CorpusEntry(
            fixture_id=fixture_id,
            sha256=content_sha256(data),
            token_count=len(text) // BENCH_CHARS_PER_TOKEN,
            tokenizer_class=TOKENIZER_CLASS,
            source_path=SOURCE_PATH,
            source_sha256=src_sha,
            tier=DOCQA_TIER,
            bucket_json=json.dumps(bucket, sort_keys=True),
        )
        out.append((entry, data))
    return out
