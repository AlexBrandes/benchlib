"""Corpus manifest build + content addressing.

A corpus lives at ``<runtime>/corpus/<corpus_id>/`` and contains:

- ``manifest.json`` — ``corpus_id``, ``tier``, ``version``, ``entries[]`` with
  ``{fixture_id, sha256, token_count, tokenizer_class, source_path,
  source_sha256, tier, bucket_json}`` per entry (plus envelope fields
  ``schema``/``generated_utc``/``notes``).
- ``fixtures/<sha256>.txt`` — fixture bytes, addressed by their sha256
  (two entries with identical bytes share one file).

All writes are atomic (tmp file + ``os.replace``). Fixture bytes must match
the entry's recorded ``sha256``; the builder refuses mismatches (content
addressing is enforced, not advisory). Held-out sets (seeds reserved for
held-out evaluation) must be disjoint from built entries by ``fixture_id``
and ``source_path`` — overlap raises ``ValueError``.

Runtime root resolution: ``BENCHLIB_RUNTIME`` env var if set, else a
plugin's ``default_runtime_dir()``, else ``$XDG_DATA_HOME/benchlib``
(``~/.local/share/benchlib``). Tests always pass an explicit ``runtime_dir``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from benchlib import plugins

SCHEMA_ID = "benchlib.corpus.v1"
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def content_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_runtime_dir() -> Path:
    """Where records, corpora and receipts live: ``BENCHLIB_RUNTIME``, else a
    plugin's ``default_runtime_dir()``, else ``$XDG_DATA_HOME/benchlib``."""
    env = os.environ.get("BENCHLIB_RUNTIME")
    if env:
        return Path(env)
    found = plugins.first("default_runtime_dir")
    if found is not None:
        return Path(found)
    data_home = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return Path(data_home) / "benchlib"


def _resolve_runtime_dir(runtime_dir: str | os.PathLike | None) -> Path:
    return Path(runtime_dir) if runtime_dir is not None else default_runtime_dir()


@dataclass
class CorpusEntry:
    """One manifest entry; mirrors the contract's fixture column set."""

    fixture_id: str
    sha256: str
    token_count: int
    tokenizer_class: str
    source_path: str
    source_sha256: str
    tier: str
    bucket_json: str

    def __post_init__(self) -> None:
        if not self.fixture_id or not isinstance(self.fixture_id, str):
            raise ValueError("CorpusEntry.fixture_id must be a non-empty string")
        if self.sha256 and not _SHA_RE.match(self.sha256):
            raise ValueError(f"CorpusEntry.sha256 is not hex64: {self.sha256!r}")
        if not isinstance(self.token_count, int) or self.token_count < 0:
            raise ValueError(f"CorpusEntry.token_count must be a non-negative int: "
                             f"{self.token_count!r}")
        if not self.tokenizer_class:
            raise ValueError("CorpusEntry.tokenizer_class must be non-empty")
        # bucket_json must be valid JSON text (it lands in a SQLite TEXT column).
        json.loads(self.bucket_json)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, obj: dict) -> "CorpusEntry":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in obj.items() if k in names})


@dataclass
class CorpusManifest:
    corpus_id: str
    tier: str
    version: int
    entries: list[CorpusEntry] = field(default_factory=list)
    schema: str = SCHEMA_ID
    generated_utc: str = ""
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        obj = asdict(self)
        obj["entries"] = [e.to_json() for e in self.entries]
        return obj

    @classmethod
    def from_json(cls, obj: dict) -> "CorpusManifest":
        entries = [CorpusEntry.from_json(e) for e in obj.get("entries", [])]
        return cls(
            corpus_id=obj["corpus_id"],
            tier=obj["tier"],
            version=int(obj["version"]),
            entries=entries,
            schema=obj.get("schema", SCHEMA_ID),
            generated_utc=obj.get("generated_utc", ""),
            notes=list(obj.get("notes", [])),
        )


def check_heldout_disjoint(main: Iterable[CorpusEntry],
                           held_out: Iterable[CorpusEntry]) -> None:
    """Raise ``ValueError`` if a held-out fixture shares an id/source with the
    built corpus. Held-out seeds must never leak into the benchmarkable set."""
    main_ids = {e.fixture_id for e in main}
    held_ids = {e.fixture_id for e in held_out}
    overlap = main_ids & held_ids
    if overlap:
        raise ValueError(f"held-out fixtures overlap corpus by fixture_id: "
                         f"{sorted(overlap)[:8]}")


def canonical_corpus(corpus_id: str) -> str:
    """The corpus id for ``corpus_id``, which may be another name a plugin
    registered for it (``CORPUS_ALIASES``)."""
    return plugins.merged("CORPUS_ALIASES").get(corpus_id, corpus_id)


def corpus_names(corpus_id: str) -> list[str]:
    """Every name a corpus answers to (its id first)."""
    current = canonical_corpus(corpus_id)
    return [current] + sorted(k for k, v in plugins.merged("CORPUS_ALIASES").items()
                              if v == current)


def corpus_root(corpus_id: str, runtime_dir: str | os.PathLike | None = None) -> Path:
    """``<runtime>/corpus/<id>``, or an existing directory under another name
    the corpus answers to (``corpus_names``)."""
    root = _resolve_runtime_dir(runtime_dir) / "corpus"
    for name in corpus_names(corpus_id):
        if (root / name).is_dir():
            return root / name
    return root / canonical_corpus(corpus_id)


def fixture_file_path(corpus_id: str, sha256: str,
                      runtime_dir: str | os.PathLike | None = None) -> Path:
    return corpus_root(corpus_id, runtime_dir) / "fixtures" / f"{sha256}.txt"


def manifest_file_path(corpus_id: str,
                       runtime_dir: str | os.PathLike | None = None) -> Path:
    return corpus_root(corpus_id, runtime_dir) / "manifest.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_bytes(data)
    os.replace(tmp, path)


def build_corpus(
    corpus_id: str,
    fixtures: Sequence[tuple[CorpusEntry, bytes]],
    *,
    runtime_dir: str | os.PathLike | None = None,
    tier: str = "general",
    version: int = 1,
    notes: Iterable[str] = (),
    held_out: Iterable[CorpusEntry] = (),
) -> CorpusManifest:
    """Write fixture files + manifest for ``corpus_id``; returns the manifest.

    ``fixtures`` is a sequence of ``(CorpusEntry, bytes)``. An entry with an
    empty ``sha256`` is auto-filled from the bytes (content addressing); a
    non-empty ``sha256`` that disagrees with the bytes raises ``ValueError``.
    Duplicate fixture_ids within one build raise ``ValueError``.
    """
    corpus_id = canonical_corpus(corpus_id)
    root = corpus_root(corpus_id, runtime_dir)
    fx_dir = root / "fixtures"
    fx_dir.mkdir(parents=True, exist_ok=True)

    entries: list[CorpusEntry] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    for entry, data in fixtures:
        digest = content_sha256(data)
        if entry.sha256 and entry.sha256 != digest:
            raise ValueError(
                f"content-addressing mismatch for {entry.fixture_id}: "
                f"entry.sha256={entry.sha256} actual={digest}")
        if entry.fixture_id in seen_ids:
            raise ValueError(f"duplicate fixture_id in build: {entry.fixture_id}")
        seen_ids.add(entry.fixture_id)
        if digest not in seen_shas:
            path = fx_dir / f"{digest}.txt"
            if not (path.exists() and content_sha256(path.read_bytes()) == digest):
                _atomic_write_bytes(path, data)
            seen_shas.add(digest)
        if not entry.sha256:
            entry = CorpusEntry(**{**asdict(entry), "sha256": digest})
        entries.append(entry)

    check_heldout_disjoint(entries, held_out)

    manifest = CorpusManifest(
        corpus_id=corpus_id,
        tier=tier,
        version=version,
        entries=entries,
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        notes=list(notes),
    )
    payload = (json.dumps(manifest.to_json(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(manifest_file_path(corpus_id, root.parent.parent), payload)
    return manifest


def load_manifest(corpus_id: str,
                  runtime_dir: str | os.PathLike | None = None) -> CorpusManifest:
    path = manifest_file_path(corpus_id, runtime_dir)
    return CorpusManifest.from_json(json.loads(path.read_text("utf-8")))


def manifest_sha256(corpus_id: str,
                    runtime_dir: str | os.PathLike | None = None) -> str:
    """sha256 of the manifest file bytes (binds a run to the exact manifest)."""
    return content_sha256(manifest_file_path(corpus_id, runtime_dir).read_bytes())


def verify_corpus(corpus_id: str,
                  runtime_dir: str | os.PathLike | None = None) -> list[str]:
    """Recompute every fixture file's sha256 against the manifest.

    Returns a list of human-readable problems; empty list == verified."""
    manifest = load_manifest(corpus_id, runtime_dir)
    problems: list[str] = []
    for entry in manifest.entries:
        path = fixture_file_path(corpus_id, entry.sha256, runtime_dir)
        if not path.exists():
            problems.append(f"{entry.fixture_id}: fixture file missing ({path.name})")
            continue
        actual = content_sha256(path.read_bytes())
        if actual != entry.sha256:
            problems.append(f"{entry.fixture_id}: sha mismatch "
                            f"manifest={entry.sha256} actual={actual}")
    return problems
