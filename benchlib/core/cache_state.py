"""benchlib core.cache_state — cache-state establishment + salted prompts.

Adapters implement ``CacheController`` (duck-typed protocol, same convention
as the adapter ``Target`` interface): ``clear()`` via admin API / fresh KV
dir / cache-clear endpoint; ``seed(cell)`` sends a warmup request with the
salted fixture so the prefix lands in the cache; ``verify(sample)`` returns
the cache receipt used by ``protocol.gate_cache_boundary`` (the boundary
invariants themselves live in protocol — single source of truth).

Cold cells MUST carry a per-rep nonce (salt) prefix so the prompt can never
hit a cache entry established by any earlier rep, run, or fixture variant
(design doc §5: "nonce-salt prefix … assert cached_tokens == 0").
"""
from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

__all__ = ["CacheController", "salt_prefix", "SALT_MARKER"]

#: Marker prefix of the nonce line; kept stable — corpus/tooling may key on it.
SALT_MARKER = "[benchlib-nonce:"


@runtime_checkable
class CacheController(Protocol):
    """Cache-state establishment, implemented by engine adapters."""

    def clear(self) -> dict:
        """Drop all engine cache (admin endpoint / fresh KV dir).

        Returns a receipt dict (what was cleared, engine-reported counts).
        """
        ...

    def seed(self, cell) -> dict:
        """Send one warmup request carrying the salted fixture for ``cell``
        so the following measured requests hit the prefix cache. Receipt out."""
        ...

    def verify(self, sample) -> dict:
        """Cache receipt for one measured sample (cached_tokens observed,
        engine cache-mode strings). Consumed by gate_cache_boundary."""
        ...


def salt_prefix(fixture_text: str, salt) -> str:
    """Nonce-prefix a fixture so its prompt hash is unique to this rep/run.

    Deterministic: identical (fixture_text, salt) ⇒ identical prompt. The
    nonce sits on its own first line, so the fixture body is byte-identical
    after the marker line and downstream doc-QA offsets stay meaningful.

    The nonce opens with a 12-hex digest of the salt, so the first token after
    the marker already differs between requests. Salts start with the shared
    run id; with it first, chat template + marker + run id exceeded a 32-token
    prefix-cache block, and every "cold" request on a small-block engine
    (Inkling 2: 32-token hit unit) hit one cached block (2026-11-21).
    """
    if fixture_text is None:
        raise ValueError("salt_prefix: fixture_text is required")
    if salt is None or salt == "":
        raise ValueError("salt_prefix: salt is required (cold cells need a nonce)")
    digest = hashlib.sha256(str(salt).encode()).hexdigest()[:12]
    return f"{SALT_MARKER}{digest}:{salt}]\n{fixture_text}"
