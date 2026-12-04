"""Real coding-prompt suite loader.

Imports the mtplx prompt suites (JSONL) as corpus fixtures with category
buckets — the design's "real coding prompts" source:

    vendor/mtplx_prompts/*.jsonl   (MTPLX, Apache-2.0; see SOURCE.md)

Two line shapes are supported (both occur in the suites):

- coding: ``{"id", "category", "max_tokens", "prompt"}``
- AIME:   ``{"id", "set", "year", "index", "problem"}`` (prompt := problem,
  category := set name)

Loading is fail-closed: a line missing ``id`` or a prompt/problem raises
``ValueError`` with the line number. Fixture bytes are the prompt text;
``source_sha256`` binds to the exact suite file bytes at load time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .builder import CorpusEntry, content_sha256

CODING_TIER = "coding"
TOKENIZER_CLASS = "estimate-4-chars-per-token"
CHARS_PER_TOKEN = 4

#: The suites, vendored byte-identical from MTPLX (``vendor/mtplx_prompts``).
DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "vendor" / "mtplx_prompts"

#: The five suites included in the default corpus (a fixed list).
SUITE_FILES: tuple[str, ...] = (
    "default.jsonl",
    "long_code.jsonl",
    "python_modules_long.jsonl",
    "aime_2026.jsonl",
    "calibration_coding.jsonl",
)


@dataclass
class CodingCase:
    fixture_id: str
    suite: str          # suite file stem, e.g. "default"
    category: str       # bucket: warm_coding / cold_coding / "AIME I" / ...
    prompt: str
    max_tokens: int | None
    source_path: Path
    source_sha256: str


def load_suite(path: str | Path) -> list[CodingCase]:
    """Parse one JSONL prompt suite. Raises ValueError (with line number) on
    a missing id/prompt; blank lines are skipped."""
    path = Path(path)
    sha = content_sha256(path.read_bytes())
    stem = path.stem
    cases: list[CodingCase] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{lineno}: invalid JSON: {exc}") from exc
            case_id = obj.get("id")
            prompt = obj.get("prompt") or obj.get("problem")
            if not case_id or not prompt:
                raise ValueError(f"{path.name}:{lineno}: missing id or prompt/problem")
            category = obj.get("category") or obj.get("set") or stem
            max_tokens = obj.get("max_tokens")
            cases.append(CodingCase(
                fixture_id=f"coding-{stem}-{case_id}",
                suite=stem,
                category=str(category),
                prompt=str(prompt),
                max_tokens=int(max_tokens) if max_tokens is not None else None,
                source_path=path,
                source_sha256=sha,
            ))
    return cases


def load_suites(prompts_dir: str | Path = DEFAULT_PROMPTS_DIR,
                suites: Sequence[str] = SUITE_FILES) -> list[CodingCase]:
    out: list[CodingCase] = []
    for name in suites:
        out.extend(load_suite(Path(prompts_dir) / name))
    return out


def build_fixtures(
    prompts_dir: str | Path = DEFAULT_PROMPTS_DIR,
    suites: Sequence[str] = SUITE_FILES,
) -> list[tuple[CorpusEntry, bytes]]:
    """Load the real suites and return ``(CorpusEntry, bytes)`` pairs.

    ``bucket_json`` carries the category bucket (``category``), suite name,
    and the suite's own ``max_tokens`` when present."""
    out: list[tuple[CorpusEntry, bytes]] = []
    for case in load_suites(prompts_dir, suites):
        data = case.prompt.encode("utf-8")
        bucket = {
            "kind": "coding",
            "suite": case.suite,
            "category": case.category,
            "max_tokens": case.max_tokens,
            "chars": len(case.prompt),
            "chars_per_token": CHARS_PER_TOKEN,
        }
        entry = CorpusEntry(
            fixture_id=case.fixture_id,
            sha256=content_sha256(data),
            token_count=len(case.prompt) // CHARS_PER_TOKEN,
            tokenizer_class=TOKENIZER_CLASS,
            source_path=str(case.source_path),
            source_sha256=case.source_sha256,
            tier=CODING_TIER,
            bucket_json=json.dumps(bucket, sort_keys=True),
        )
        out.append((entry, data))
    return out
