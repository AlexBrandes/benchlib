"""benchlib core.fixtures — corpus access, exact-token padding, salt, hashing.

Fixtures are content-addressed (sha256) and durable: fixtures and their
generators live in the corpus store, never inside a removable backend tree.

``exact_prompt`` sizes a fixture to a target token count deterministically:
* growth: repeat at SECTION boundaries (blank-line-separated blocks), never
  lorem/filler — the fixture's own real prose is the padding material;
* trim: cut at a space so the prompt never ends mid-word;
* salt: an optional nonce prefix (cache_state.salt_prefix) for cold cells.

Token counting is engine-side truth; here we use a deterministic
chars-per-token heuristic per tokenizer class purely to pick the cut point
(determinism + word-boundary are the contract; adapters re-measure and the
cache-boundary gate enforces reality). A caller-supplied ``token_counter``
takes precedence when exact counts are available.
"""
from __future__ import annotations

import hashlib
import os

from benchlib.corpus.builder import fixture_file_path
from benchlib.core.cache_state import SALT_MARKER, salt_prefix
from benchlib.core.model import Fixture
from benchlib.corpus.builder import corpus_names

__all__ = ["load_corpus", "exact_prompt", "content_hash", "estimate_tokens",
           "SALT_MARKER"]

#: Heuristic chars-per-token by tokenizer class (cut-point selection only).
CHARS_PER_TOKEN = {
    "default": 4.0,
    "llama-bpe": 4.0,
    "gpt2-bpe": 3.5,
    "sentencepiece": 3.8,
}


def content_hash(text: str) -> str:
    """sha256 hex of UTF-8 text — the content-address for prompts/outputs."""
    if isinstance(text, bytes):
        return hashlib.sha256(text).hexdigest()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_corpus(corpus_id: str, store) -> list[Fixture]:
    """All fixture rows for one corpus id, ordered by fixture_id (append-only
    corpus store; ordering makes plans reproducible from the store state)."""
    names = corpus_names(corpus_id)
    rows = store.query(
        "SELECT corpus_id, fixture_id, sha256, token_count, tokenizer_class,"
        " source_path, source_sha256, tier, bucket_json"
        f" FROM fixtures WHERE corpus_id IN ({', '.join('?' for _ in names)})"
        " ORDER BY fixture_id",
        tuple(names),
    )
    return [
        Fixture(
            corpus_id=r["corpus_id"], fixture_id=r["fixture_id"],
            sha256=r["sha256"], token_count=r["token_count"],
            tokenizer_class=r["tokenizer_class"], source_path=r["source_path"],
            source_sha256=r["source_sha256"], tier=r["tier"],
            bucket_json=r["bucket_json"],
        ) for r in rows
    ]


def fixture_text(fixture) -> str:
    """Resolve fixture body from memory, a live source, or corpus storage."""
    text = getattr(fixture, "text", None)
    if isinstance(text, str) and text:
        return text
    get = fixture.get if isinstance(fixture, dict) else (
        lambda key, default=None: getattr(fixture, key, default))
    source_path = get("source_path")
    if source_path and os.path.isfile(source_path):
        path = source_path
    else:
        corpus_id = get("corpus_id")
        sha256 = get("sha256")
        if not corpus_id or not sha256:
            raise ValueError("fixture has neither readable source_path nor "
                             "content-addressed corpus identity")
        path = fixture_file_path(corpus_id, sha256)
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


def estimate_tokens(text: str, tokenizer_class: str | None = None) -> int:
    cpt = CHARS_PER_TOKEN.get(tokenizer_class or "default",
                              CHARS_PER_TOKEN["default"])
    return int(round(len(text) / cpt))


def _sections(text: str) -> list[str]:
    parts = [p.strip("\n") for p in text.split("\n\n") if p.strip()]
    return parts or [text]


def _cut_at_space(text: str, char_budget: int) -> str:
    """Trim to <= char_budget, snapping back to the last space (never
    mid-word). If the budget is smaller than the first word, keep the word
    (can't cut inside it) — the caller's estimate is heuristic anyway."""
    if len(text) <= char_budget:
        return text
    cut = text[:char_budget]
    sp = cut.rfind(" ")
    if sp <= 0:
        return cut
    return cut[:sp]


def exact_prompt(fixture, target_tokens: int, tokenizer_class: str | None = None,
                 salt: str | None = None, token_counter=None) -> str:
    """Deterministically size ``fixture`` to ~``target_tokens`` + salt prefix.

    Growing repeats whole sections of the fixture in rotation (real prose,
    never filler); trimming cuts at a space boundary. ``token_counter``
    (text -> int) replaces the heuristic when the caller has a real
    tokenizer. Same (fixture, target, tokenizer_class, salt) ⇒ identical
    prompt string.
    """
    if target_tokens is None or int(target_tokens) < 1:
        raise ValueError("exact_prompt: target_tokens must be >= 1")
    target = int(target_tokens)
    body = fixture_text(fixture).strip()
    counter = token_counter or (lambda t: estimate_tokens(t, tokenizer_class))

    if counter(body) > target:
        # trim: binary-search the char budget to approach the token target
        lo, hi = 1, len(body)
        best = body
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = _cut_at_space(body, mid)
            if not cand:
                lo = mid + 1
                continue
            if counter(cand) <= target:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        sized = best
    else:
        # grow: rotate sections until at/over target, then snap to space cut
        secs = _sections(body)
        units: list[str] = []
        total = counter(body)
        i = 0
        while total < target:
            units.append(secs[i % len(secs)])
            i += 1
            total = counter(body + "\n\n" + "\n\n".join(units))
        sized = body if not units else body + "\n\n" + "\n\n".join(units)
        # snap down to the token target at a space boundary
        lo, hi = 1, len(sized)
        best = sized
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = _cut_at_space(sized, mid)
            if not cand:
                lo = mid + 1
                continue
            if counter(cand) <= target:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        sized = best

    if salt:
        return salt_prefix(sized, salt)
    return sized
