"""Speculative-decoding content-mix corpus (``specmix``) from agent sessions.

MTP / DFlash / PLD speed depends on what the model is generating: drafts
accept far more often in code or copied text than in free reasoning. This
builder turns real coding-agent sessions into request fixtures whose *natural next output* is one of four content kinds,
in the proportions agent traffic actually produces them:

- ``reasoning``  — a thinking-enabled turn (the reasoning trace is the output);
- ``code``       — the next action writes code (``edit``/``write``/``bash``/``eval``);
- ``structured`` — the next action is a JSON tool call (``read``/``grep``/...);
- ``prose``      — the next output is a final natural-language answer.

Each fixture is a complete chat request rendered as canonical JSON:
``{"content_kind", "messages", "tools", "chat_template_kwargs"}``. The
conversation prefix is the session history before that turn (thinking blocks
dropped, oversized tool results clipped), trimmed oldest-first to fit a
context bucket. Sessions record neither the client's system prompt nor its
tool schemas, so every fixture carries a fixed generic agent system prompt
and the standard tool set below: the prompts are realistic, not a replay of
the original requests.

Privacy: input sessions are the operator's own. Every string is passed
through :func:`sanitize` (secrets, credentials, emails, addresses, home
paths) and turns that touched secret material are dropped. Fixtures are
written only under the runtime corpus directory (never Git).

Input: a directory of session files, one JSON event per line, in the format
the omp / pi coding agents write (``~/.omp/agent/sessions``)::

    {"type": "message", "message": {"role": "user",
        "content": [{"type": "text", "text": "..."}]}}
    {"type": "message", "message": {"role": "assistant", "provider": "...",
        "content": [{"type": "thinking", "thinking": "..."},
                    {"type": "text", "text": "..."},
                    {"type": "toolCall", "id": "c1", "name": "edit",
                     "arguments": {...}}]}}
    {"type": "message", "message": {"role": "toolResult", "toolCallId": "c1",
        "toolName": "edit", "content": [{"type": "text", "text": "..."}]}}
    {"type": "compaction", "summary": "..."}

Other events are ignored. ``--provider`` keeps only the assistant turns one
serving stack produced (the message's ``provider`` field). Sessions from
other agents need converting to this shape first.

CLI::

    python3.11 -m benchlib.corpus.specmix build \\
        [--sessions ~/.omp/agent/sessions] [--provider NAME] \\
        [--corpus-id specmix] [--per-bucket 8] [--buckets 4k,16k,32k,64k]
    python3.11 -m benchlib.corpus.specmix sample [--corpus-id specmix]
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from .builder import CorpusEntry, build_corpus, content_sha256
from benchlib import plugins
import math
from benchlib.corpus.builder import fixture_file_path
from benchlib.corpus.builder import load_manifest, fixture_file_path

CORPUS_ID = "specmix"
KINDS = ("reasoning", "code", "structured", "prose")
TIER_PREFIX = "specmix-"
TOKENIZER_CLASS = "estimate-4-chars-per-token"
CHARS_PER_TOKEN = 4
DEFAULT_BUCKETS = ("4k", "16k", "32k", "64k")
BUCKET_TOKENS = {"4k": 4096, "16k": 16384, "32k": 32768, "64k": 65536}
#: A fixture must fill at least this share of its bucket (no tiny prompts
#: standing in for a long-context cell).
MIN_BUCKET_FILL = 0.6
TOOL_RESULT_MAX_CHARS = 6000
MAX_PER_SESSION_PER_CELL = 2
#: Sessions mix models; ``--provider`` keeps only turns one serving stack
#: produced (a plugin's ``SPECMIX_PROVIDER`` sets the default). None = all.
DEFAULT_PROVIDER = None

CODE_TOOLS = frozenset({"edit", "write", "bash", "eval"})
MIN_REASONING_CHARS = 400
MIN_PROSE_CHARS = 200

SYSTEM_PROMPT = (
    "You are an autonomous coding agent working in a software repository on "
    "a Linux/macOS workstation. Use the provided tools to inspect files, run "
    "commands, and edit code. Think through the problem, act with tools when "
    "needed, and answer the user concisely when the task is complete."
)


def _tool(name: str, description: str, props: dict, required: list) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}


_S = {"type": "string"}
_I = {"type": "integer"}
#: The standard tool set: the tools agent sessions actually use, with their
#: observed argument names.
STANDARD_TOOLS = [
    _tool("read", "Read a file (optionally a line range).",
          {"path": _S, "offset": _I, "limit": _I}, ["path"]),
    _tool("edit", "Apply an edit to a file. `input` holds the patch.",
          {"path": _S, "input": _S}, ["input"]),
    _tool("write", "Write a whole file.", {"path": _S, "content": _S},
          ["path", "content"]),
    _tool("bash", "Run a shell command.",
          {"command": _S, "cwd": _S, "timeout": _I}, ["command"]),
    _tool("grep", "Search file contents with a regex.",
          {"pattern": _S, "path": _S}, ["pattern"]),
    _tool("glob", "List files matching a glob.", {"path": _S}, ["path"]),
    _tool("eval", "Run a code snippet.",
          {"language": _S, "code": _S, "title": _S}, ["language", "code"]),
]

# ---------------------------------------------------------------------------
# sanitization
# ---------------------------------------------------------------------------

#: Turns whose history touched these are dropped entirely. Plugins add
#: site-specific secret locations as ``SECRET_PATH_PATTERNS`` (regex strings).
SECRET_PATH_PATTERNS = (
    r"\.config/[^\s/]+/env\b", r"/\.ssh/", r"id_(rsa|ed25519|ecdsa)\b",
    r"auth\.json", r"credentials(\.json)?\b", r"\.netrc", r"\.aws/",
    r"\.npmrc", r"\.pypirc",
)


def secret_path_re() -> re.Pattern:
    extra = [p for table in plugins.hooks("SECRET_PATH_PATTERNS") for p in table]
    return re.compile("(" + "|".join((*SECRET_PATH_PATTERNS, *extra)) + ")",
                      re.IGNORECASE)

_SUBS: list[tuple[re.Pattern, object]] = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE"
                r" KEY-----", re.S), "<REDACTED_PRIVATE_KEY>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+"),
     "<REDACTED_JWT>"),
    (re.compile(r"\b(sk|pk|rk)-[A-Za-z0-9_-]{16,}"), "<REDACTED_KEY>"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
     "<REDACTED_KEY>"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "<REDACTED_KEY>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<REDACTED_KEY>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "<REDACTED_KEY>"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{12,}"),
     r"\1 <REDACTED_TOKEN>"),
    (re.compile(r"(?i)(x-gateway-exclusive-token|authorization|api[_-]?key|"
                r"access[_-]?token|refresh[_-]?token|secret|password|passwd|"
                r"lease[_-]?token|\btoken)(\"?\s*[:=]\s*\"?)"
                r"([^\s\"',;}{]{6,})"),
     r"\1\2<REDACTED>"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
     "user@example.com"),
    (re.compile(r"(/Users|/home)/[A-Za-z0-9._-]+"), "/home/user"),
    # ssh-style user@<IPv4>: the user name is identity, the address is
    # replaced separately below.
    (re.compile(r"\b[A-Za-z_][A-Za-z0-9._-]*@(?=(?:\d{1,3}\.){3}\d{1,3}\b)"),
     "user@"),
]

_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
#: Candidate secret runs: 32+ chars of key-alphabet characters bounded by
#: non-path characters (so file paths, URLs and dotted names never match).
_KEYLIKE = re.compile(r"(?<![\w./-])[A-Za-z0-9_+-]{32,}={0,2}(?![\w./-])")
#: Random keys/tokens sit near log2(62) ~ 5.9 bits/char; long identifiers
#: and words stay well below this.
MIN_SECRET_ENTROPY = 4.3


def _entropy(text: str) -> float:
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _keylike_sub(match: re.Match) -> str:
    text = match.group(0)
    if (any(c.islower() for c in text) and any(c.isupper() for c in text)
            and any(c.isdigit() for c in text)
            and _entropy(text) >= MIN_SECRET_ENTROPY):
        return "<REDACTED_TOKEN>"
    return text


def _ip_sub(match: re.Match) -> str:
    text = match.group(0)
    try:
        ip = ipaddress.IPv4Address(text)
    except ValueError:
        return text
    if ip.is_loopback or ip.is_unspecified:
        return text
    digest = int(hashlib.sha256(text.encode()).hexdigest()[:4], 16)
    return f"10.0.{digest % 250 + 1}.{digest // 250 % 250 + 1}" \
        if ip.is_private else f"203.0.113.{digest % 250 + 1}"


def sanitize(text: str) -> str:
    """Redact secrets, credentials and personal identifiers from one string."""
    if not text:
        return text
    for pattern, repl in _SUBS:
        text = pattern.sub(repl, text)
    text = _IPV4.sub(_ip_sub, text)
    return _KEYLIKE.sub(_keylike_sub, text)


def _sanitize_obj(obj, key=None):
    if isinstance(obj, str):
        if key == "arguments":
            # Tool-call arguments are a JSON string: redact the parsed value
            # and re-serialize, so a substitution can never eat an escaped
            # quote and leave invalid JSON (specmix-reasoning-32k-02).
            try:
                parsed = json.loads(obj)
            except ValueError:
                return sanitize(obj)
            return json.dumps(_sanitize_obj(parsed), ensure_ascii=False)
        return sanitize(obj)
    if isinstance(obj, list):
        return [_sanitize_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v, k) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# session parsing
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    """One gateway-served assistant turn and the history before it."""

    source_id: str
    index: int
    history: list          # OpenAI-format messages before the turn (shared:
                           # valid only until the generator advances)
    sizes: list            # serialized chars per history message
    kinds: tuple           # content kinds this turn can stand for
    output_chars: dict     # kind -> chars of that kind in the real turn


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        if isinstance(c, dict) and c.get("type") == "text":
            parts.append(c.get("text") or "")
    return "\n".join(p for p in parts if p)


def _args_of(call: dict) -> str:
    args = call.get("arguments")
    if isinstance(args, dict):
        return json.dumps(args, ensure_ascii=False)
    if isinstance(args, str):
        try:
            return json.dumps(json.loads(args), ensure_ascii=False)
        except ValueError:
            partial = call.get("partialArgs")
            if isinstance(partial, str):
                try:
                    return json.dumps(json.loads(partial), ensure_ascii=False)
                except ValueError:
                    pass
            return json.dumps({"input": args}, ensure_ascii=False)
    return "{}"


def _render(message: dict) -> dict | None:
    """omp session message -> OpenAI chat message (None to skip)."""
    role = message.get("role")
    if role in ("user", "developer"):
        text = _text_of(message.get("content"))
        return {"role": "user", "content": text} if text else None
    if role == "assistant":
        content = message.get("content") or []
        text = _text_of(content)
        calls = [c for c in content if isinstance(c, dict)
                 and c.get("type") == "toolCall"]
        out: dict = {"role": "assistant", "content": text or ""}
        if calls:
            out["tool_calls"] = [{
                "id": str(c.get("id") or f"call_{i}"), "type": "function",
                "function": {"name": str(c.get("name") or "tool"),
                             "arguments": _args_of(c)}}
                for i, c in enumerate(calls)]
        return out if (text or calls) else None
    if role == "toolResult":
        text = _text_of(message.get("content"))
        if len(text) > TOOL_RESULT_MAX_CHARS:
            keep = TOOL_RESULT_MAX_CHARS // 2
            text = (text[:keep] + "\n[... output clipped ...]\n"
                    + text[-keep:])
        return {"role": "tool",
                "tool_call_id": str(message.get("toolCallId") or ""),
                "content": text or "(no output)"}
    return None


def _turn_kinds(message: dict) -> tuple[tuple, dict]:
    content = message.get("content") or []
    reasoning = sum(len(c.get("thinking") or "") for c in content
                    if isinstance(c, dict) and c.get("type") == "thinking")
    calls = [c for c in content if isinstance(c, dict)
             and c.get("type") == "toolCall"]
    text = _text_of(content)
    chars = {"reasoning": reasoning, "code": 0, "structured": 0,
             "prose": 0}
    for c in calls:
        size = len(_args_of(c))
        if str(c.get("name")) in CODE_TOOLS:
            chars["code"] += size
        else:
            chars["structured"] += size
    if not calls:
        chars["prose"] = len(text)
    kinds = []
    if reasoning >= MIN_REASONING_CHARS:
        kinds.append("reasoning")
    if chars["code"]:
        kinds.append("code")
    elif chars["structured"]:
        kinds.append("structured")
    elif chars["prose"] >= MIN_PROSE_CHARS:
        kinds.append("prose")
    return tuple(kinds), chars


def iter_sessions(root, provider: str | None = None) -> Iterator[Path]:
    """Session files (``*.jsonl`` below ``root``); with ``provider``, only
    those that contain at least one turn from it."""
    needle = (re.compile(rb'"provider"\s*:\s*"' + re.escape(provider.encode()) + rb'"')
              if provider else None)
    for dirpath, _dirs, files in os.walk(os.path.expanduser(str(root))):
        for name in sorted(files):
            if name.endswith(".jsonl"):
                path = Path(dirpath) / name
                if needle is None:
                    yield path
                    continue
                with open(path, "rb") as fh:
                    if needle.search(fh.read()):
                        yield path


def iter_turns(path: Path, provider: str | None = None) -> Iterator[Turn]:
    """Assistant turns of one session (only ``provider``'s when given), with
    their history.

    History restarts after a compaction event (the client's context then
    holds the compaction summary, not the earlier messages)."""
    source_id = hashlib.sha256(str(path).encode()).hexdigest()[:12]
    history: list = []
    sizes: list = []
    index = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "compaction":
                summary = (event.get("summary") or
                           (event.get("data") or {}).get("summary") or "")
                history = ([{"role": "user", "content":
                             f"Summary of the conversation so far:\n{summary}"}]
                           if summary else [])
                sizes = [_size(m) for m in history]
                continue
            if kind != "message":
                continue
            message = event.get("message") or {}
            if (message.get("role") == "assistant"
                    and (provider is None or message.get("provider") == provider)):
                kinds, chars = _turn_kinds(message)
                if kinds and any(m["role"] == "user" for m in history):
                    yield Turn(source_id, index, history, sizes, kinds, chars)
                index += 1
            rendered = _render(message)
            if rendered is not None:
                history.append(rendered)
                sizes.append(_size(rendered))


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _size(message: dict) -> int:
    return len(json.dumps(message, ensure_ascii=False)) + 1


def estimate_tokens(request: dict) -> int:
    return len(json.dumps(request, ensure_ascii=False)) // CHARS_PER_TOKEN


def _valid_tool_sequence(messages: list) -> bool:
    """Every tool result must follow the assistant call that issued it."""
    open_ids: set = set()
    for m in messages:
        if m["role"] == "assistant":
            open_ids = {c["id"] for c in m.get("tool_calls") or []}
        elif m["role"] == "tool":
            if m.get("tool_call_id") not in open_ids:
                return False
    return True


def fit_to_bucket(history: list, sizes: list, kind: str,
                  budget_tokens: int) -> dict | None:
    """Build the request for ``kind`` from ``history``, trimmed oldest-first
    (the first user message is kept as the task statement) to fit
    ``budget_tokens``; None when it cannot fill MIN_BUCKET_FILL of it."""
    first_user = next((i for i, m in enumerate(history)
                       if m["role"] == "user"), None)
    if first_user is None:
        return None
    req = {"content_kind": kind,
           "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                        history[first_user]],
           "tools": STANDARD_TOOLS,
           "chat_template_kwargs": {"enable_thinking": kind == "reasoning"}}
    budget = budget_tokens * CHARS_PER_TOKEN - len(
        json.dumps(req, ensure_ascii=False))
    rest = first_user + 1
    total = sum(sizes[rest:])
    start = rest
    # drop oldest messages until the suffix fits; never open on a tool result
    while start < len(history) and (total > budget
                                     or history[start]["role"] == "tool"):
        total -= sizes[start]
        start += 1
    if total > budget:
        return None
    req["messages"].extend(history[start:])
    if estimate_tokens(req) < MIN_BUCKET_FILL * budget_tokens:
        return None
    return req if _valid_tool_sequence(req["messages"]) else None


def _touches_secrets(request: dict) -> bool:
    return bool(secret_path_re().search(json.dumps(request, ensure_ascii=False)))


def _rank(turn, kind: str, bucket: str) -> str:
    return hashlib.sha256(
        f"{turn.source_id}:{turn.index}:{kind}:{bucket}".encode()).hexdigest()


def collect(sessions_root, *, buckets=DEFAULT_BUCKETS, per_bucket: int = 8,
            kinds=KINDS, provider: str | None = None) -> tuple[list, dict]:
    """Select fixtures: per (kind, bucket) up to ``per_bucket`` requests.

    Each session contributes at most MAX_PER_SESSION_PER_CELL candidates per
    (kind, bucket): its lowest-hash eligible turns, so picks spread through
    the session instead of clustering at its start; the final pick per cell
    is again the lowest-hash candidates across sessions (deterministic)."""
    stats = {"sessions": 0, "turns": 0, "dropped_secret": 0}
    pools: dict = {(k, b): [] for k in kinds for b in buckets}
    for path in iter_sessions(sessions_root, provider):
        stats["sessions"] += 1
        kept: dict = {}  # (kind, bucket) -> [(rank, turn_meta, request)]
        for turn in iter_turns(path, provider):
            stats["turns"] += 1
            for kind in turn.kinds:
                if kind not in kinds:
                    continue
                for bucket in buckets:
                    slot = kept.setdefault((kind, bucket), [])
                    rank = _rank(turn, kind, bucket)
                    if (len(slot) >= MAX_PER_SESSION_PER_CELL
                            and rank >= max(r for r, _m, _q in slot)):
                        continue
                    req = fit_to_bucket(turn.history, turn.sizes, kind,
                                        BUCKET_TOKENS[bucket])
                    if req is None:
                        continue
                    if _touches_secrets(req):
                        stats["dropped_secret"] += 1
                        continue
                    slot.append((rank, (turn.source_id, turn.index), req))
                    slot.sort(key=lambda item: item[0])
                    del slot[MAX_PER_SESSION_PER_CELL:]
        for key, slot in kept.items():
            pools[key].extend(slot)
    selected = []
    for (kind, bucket), pool in sorted(pools.items()):
        pool.sort(key=lambda item: item[0])
        chosen = pool[:per_bucket]
        stats[f"{kind}@{bucket}"] = f"{len(chosen)}/{len(pool)}"
        for n, (_rank_, meta, req) in enumerate(chosen):
            selected.append((kind, bucket, n, meta, _sanitize_obj(req)))
    return selected, stats


def to_entries(selected) -> list:
    out = []
    for kind, bucket, n, (source_id, turn_index), req in selected:
        data = json.dumps(req, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
        sha = content_sha256(data)
        out.append((CorpusEntry(
            fixture_id=f"{TIER_PREFIX}{kind}-{bucket}-{n:02d}",
            sha256=sha, token_count=estimate_tokens(req),
            tokenizer_class=TOKENIZER_CLASS,
            source_path=f"omp-session:{source_id}#turn{turn_index}",
            source_sha256=sha, tier=f"{TIER_PREFIX}{kind}",
            bucket_json=json.dumps({"bucket": bucket,
                                    "tokens": BUCKET_TOKENS[bucket]})),
            data))
    return out


def build(sessions_root, *, corpus_id: str = CORPUS_ID,
          buckets=DEFAULT_BUCKETS, per_bucket: int = 8,
          runtime_dir=None, provider: str | None = None) -> tuple:
    selected, stats = collect(sessions_root, buckets=buckets,
                              per_bucket=per_bucket, provider=provider)
    entries = to_entries(selected)
    if not entries:
        raise ValueError("specmix: no fixtures selected")
    manifest = build_corpus(
        corpus_id, entries, runtime_dir=runtime_dir, tier="specmix",
        version=1, notes=[
            "content-kind mix for speculative decoding: reasoning, code, "
            "structured, prose",
            "source: sanitized agent sessions served by the local gateway; "
            "generic system prompt + standard tool set (not a replay)",
        ])
    return manifest, stats


def classify_output(content: str, reasoning: str,
                    tool_calls: list) -> tuple[str, dict]:
    """Content kind of one generated response: the kind holding the most
    generated characters (reasoning trace, code-tool payload, other tool
    payload, or plain text)."""
    chars = {"reasoning": len(reasoning or ""), "code": 0,
             "structured": 0, "prose": len(content or "")}
    for call in tool_calls or []:
        args = call.get("arguments")
        size = len(args if isinstance(args, str) else json.dumps(args or {}))
        chars["code" if call.get("name") in CODE_TOOLS
              else "structured"] += size
    if not any(chars.values()):
        return "empty", chars
    return max(KINDS, key=lambda k: chars[k]), chars


def request_of(fixture) -> dict | None:
    """The chat request carried by a specmix fixture (None otherwise)."""
    try:
        path = fixture_file_path(fixture.corpus_id, fixture.sha256)
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        return data
    return None


def fixture_bucket(fixture) -> str | None:
    try:
        return json.loads(fixture.bucket_json).get("bucket")
    except (TypeError, ValueError, AttributeError):
        return None


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="benchlib.corpus.specmix")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sessions", default="~/.omp/agent/sessions",
                   help="directory of session JSONL files (see the module docstring)")
    b.add_argument("--provider", default=None,
                   help="keep only assistant turns whose provider field equals this "
                        "(default: a plugin's SPECMIX_PROVIDER, else every turn)")
    b.add_argument("--corpus-id", default=CORPUS_ID)
    b.add_argument("--per-bucket", type=int, default=8)
    b.add_argument("--buckets", default=",".join(DEFAULT_BUCKETS))
    s = sub.add_parser("sample")
    s.add_argument("--corpus-id", default=CORPUS_ID)
    s.add_argument("--kind", default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "build":
        provider = args.provider or plugins.first("SPECMIX_PROVIDER")
        manifest, stats = build(args.sessions, corpus_id=args.corpus_id,
                                buckets=tuple(args.buckets.split(",")),
                                per_bucket=args.per_bucket, provider=provider)
        print(json.dumps({"corpus_id": manifest.corpus_id,
                          "entries": len(manifest.entries), **stats},
                         indent=2))
        return 0
    manifest = load_manifest(args.corpus_id)
    for e in manifest.entries:
        if args.kind and not e.tier.endswith(args.kind):
            continue
        req = json.loads(fixture_file_path(args.corpus_id, e.sha256)
                         .read_text("utf-8"))
        tail = req["messages"][-1]
        print(f"== {e.fixture_id} ~{e.token_count} tok "
              f"({len(req['messages'])} msgs) last={tail['role']}")
        print(str(tail.get("content"))[:400].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
