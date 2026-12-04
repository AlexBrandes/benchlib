"""Agent-shaped transcript renderer.

Consumes a session JSONL in these event shapes:

- ``{"type": "user/message", "data": {"content": [{"text": ...}, ...]}}``
- ``{"type": "assistant/message",
   "data": {"message": {"content": [{"reasoning"|"text": ..., |
   {"type": "tool-call", "toolName": ..., "args": {...}}], ...}}}``
- ``{"type": "tool/result",
   "data": {"message": {"content": [{"content": [{"text": ...}]}]}}}``

Renders alternating user/assistant messages sized to a context target
(tool results fold into the next user message), closing with a real-feeling
user ask so generation is agentic. Byte-deterministic for a given JSONL:
fixture bytes are the canonical JSON serialization of the message list.

Transcript corpora are built from operator-supplied session files (privacy:
raw transcripts are the operator's own); the seed corpus does not bundle one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from .builder import CorpusEntry, content_sha256

CHARS_PER_TOKEN = 4  # same honest estimate as docqa v1
TOKENIZER_CLASS = "estimate-4-chars-per-token"
TRANSCRIPT_TIER = "transcript"

DEFAULT_SYSTEM = (
    "You are a coding agent working in a web-game repository "
    "(three.js third-person shooter). You edit files, run tests, "
    "and iterate on play-test feedback."
)
DEFAULT_CLOSING_ASK = (
    "Play-test feedback: aiming feels floaty on iPhone and headshots on the "
    "large NPCs still miss high. Diagnose the likely cause in the hit-scan "
    "code and propose the exact fix, step by step."
)

# Sensible default rungs for agent-turn cells (design §5 agent-turns).
DEFAULT_TARGETS: tuple[int, ...] = (32768, 65536, 98304, 131072)

_MAX_BLOCK_CHARS = 60_000


def transcript_blocks(path: str | Path) -> list[tuple[str, str]]:
    """Ordered ``(role, text)`` blocks from a session JSONL (malformed lines
    are skipped)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"session transcript {path} not found; pass a session JSONL path "
            "(QUICKBENCH_TRANSCRIPT-style event stream)")
    blocks: list[tuple[str, str]] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            t = ev.get("type")
            d = ev.get("data") or {}
            if t == "user/message":
                parts = d.get("content") or []
                txt = "\n".join(p.get("text", "") for p in parts
                                if isinstance(p, dict))
                if txt.strip():
                    blocks.append(("user", txt))
            elif t == "assistant/message":
                parts = (d.get("message") or {}).get("content") or []
                out = []
                for p in parts:
                    if not isinstance(p, dict):
                        continue
                    if p.get("reasoning"):
                        out.append(p["reasoning"])
                    if p.get("text"):
                        out.append(p["text"])
                    if p.get("type") == "tool-call" or p.get("toolName"):
                        out.append("[tool call] %s(%s)" % (
                            p.get("toolName", "tool"),
                            json.dumps(p.get("args", {}))[:400]))
                txt = "\n".join(out)
                if txt.strip():
                    blocks.append(("assistant", txt))
            elif t == "tool/result":
                parts = (d.get("message") or {}).get("content") or []
                out = []
                for p in parts:
                    if isinstance(p, dict):
                        for q in p.get("content") or []:
                            if isinstance(q, dict) and q.get("text"):
                                out.append(q["text"])
                txt = "\n".join(out)
                if txt.strip():
                    blocks.append(("tool", txt))
    return blocks


def render_messages(
    blocks: Sequence[tuple[str, str]],
    target_tokens: int,
    start: int = 0,
    system: str = DEFAULT_SYSTEM,
    closing_ask: str = DEFAULT_CLOSING_ASK,
) -> tuple[list[dict], int]:
    """Alternating user/assistant messages from ``blocks[start:]``, sized to
    ~``target_tokens`` (estimate: 4 chars/token). Tool results fold into user
    messages. Returns ``(messages, next_index)``; consecutive ladder rungs
    pass the previous
    ``next_index`` as ``start`` to consume the transcript without overlap."""
    budget = int(target_tokens * CHARS_PER_TOKEN)
    msgs: list[dict] = [{"role": "system", "content": system}]
    used = len(system)
    pend_user: list[str] = []
    i = start
    while used < budget and i < len(blocks):
        role, txt = blocks[i]
        txt = txt[:_MAX_BLOCK_CHARS]
        if role in ("user", "tool"):
            pend_user.append(txt)
        else:
            if pend_user:
                joined = "\n\n".join(pend_user)
                msgs.append({"role": "user", "content": joined})
                used += len(joined)
                pend_user = []
            else:
                msgs.append({"role": "user", "content": "(continue)"})
            msgs.append({"role": "assistant", "content": txt})
            used += len(txt)
        i += 1
    # Close with a real-feeling user ask so generation is agentic.
    msgs.append({"role": "user", "content": closing_ask})
    return msgs, i


def build_fixtures(
    session_jsonl: str | Path,
    targets: Sequence[int] = DEFAULT_TARGETS,
    system: str = DEFAULT_SYSTEM,
    closing_ask: str = DEFAULT_CLOSING_ASK,
) -> list[tuple[CorpusEntry, bytes]]:
    """Render one fixture per context rung from a real session JSONL.

    Fixture bytes are the canonical (sorted-key) JSON serialization of the
    rendered message list, so the corpus entry is content-addressable and
    the exact multi-turn payload is reproducible. Consecutive rungs consume
    the transcript in order (no block overlap between rungs)."""
    source = Path(session_jsonl)
    blocks = transcript_blocks(source)
    src_sha = content_sha256(source.read_bytes())
    out: list[tuple[CorpusEntry, bytes]] = []
    idx = 0
    for target in targets:
        msgs, idx = render_messages(blocks, target, start=idx,
                                    system=system, closing_ask=closing_ask)
        data = (json.dumps(msgs, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        chars = sum(len(m["content"]) for m in msgs)
        bucket = {
            "kind": "transcript",
            "target_tokens": int(target),
            "messages": len(msgs),
            "chars": chars,
            "chars_per_token": CHARS_PER_TOKEN,
            "blocks_consumed": idx,
        }
        entry = CorpusEntry(
            fixture_id=f"transcript-{target}",
            sha256=content_sha256(data),
            token_count=chars // CHARS_PER_TOKEN,
            tokenizer_class=TOKENIZER_CLASS,
            source_path=str(source),
            source_sha256=src_sha,
            tier=TRANSCRIPT_TIER,
            bucket_json=json.dumps(bucket, sort_keys=True),
        )
        out.append((entry, data))
    return out
