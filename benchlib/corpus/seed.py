"""Seed the canonical ``default``.

Builds ``<runtime>/corpus/default/`` — manifest + content-addressed
fixture files — merging:

- **docqa tier**: the promoted gateway realisticPrompt ladder
  (128→128k, ``benchlib.corpus.docqa``),
- **coding tier**: the five real mtplx prompt suites
  (``benchlib.corpus/coding.py``),
- **transcript tier: placeholder (documented, empty)**. Rendering transcript
  fixtures requires an operator-supplied real session JSONL
  (``benchlib.corpus.transcript.build_fixtures(session_jsonl)``); raw session
  text is never bundled into the seed corpus, so default ships zero
  transcript entries and records that fact in the manifest ``notes``.

Fixtures are also registered into ``benchlib.sqlite`` via
``benchlib.core.store.BenchStore.write_fixtures`` (INSERT OR REPLACE ⇒
rebuild is idempotent). CLI-callable:

    python3.11 -m benchlib.corpus.seed [--runtime-dir DIR] [--corpus-id ID]
                                       [--store PATH] [--prompts-dir DIR]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from . import builder, coding, docqa
from .builder import CorpusEntry
from benchlib.core.model import Fixture
from benchlib.core.store import open_store

CORPUS_ID = "default"
SEED_TIER = "general"
TRANSCRIPT_PLACEHOLDER_NOTE = (
    "transcript tier placeholder: default ships zero transcript entries; "
    "render them from an operator-supplied session JSONL via "
    "benchlib.corpus.transcript.build_fixtures(session_jsonl) and rebuild "
    "(raw session text is never bundled here)."
)


@dataclass
class SeedBuild:
    manifest: builder.CorpusManifest
    runtime_dir: Path
    store_path: Path
    manifest_sha256: str


def collect_seed_fixtures(prompts_dir: str | Path = coding.DEFAULT_PROMPTS_DIR,
                          docqa_targets: tuple[int, ...] = docqa.LADDER_TARGETS,
                          ) -> list[tuple[CorpusEntry, bytes]]:
    """docqa ladder + coding suites; deterministic order (docqa rung order,
    then suite order)."""
    fixtures = docqa.build_fixtures(docqa_targets)
    fixtures += coding.build_fixtures(prompts_dir)
    return fixtures


def build_seed_corpus(
    runtime_dir: str | Path | None = None,
    corpus_id: str = CORPUS_ID,
    store_path: str | Path | None = None,
    prompts_dir: str | Path = coding.DEFAULT_PROMPTS_DIR,
    docqa_targets: tuple[int, ...] = docqa.LADDER_TARGETS,
) -> SeedBuild:
    """Build manifest + fixture files and register fixtures in the store.

    ``runtime_dir`` defaults to ``benchlib.builder.default_runtime_dir()``
    (``benchlib.corpus.builder.default_runtime_dir()``); ``store_path``
    defaults to ``<runtime_dir>/benchlib.sqlite``."""
    rt = Path(runtime_dir) if runtime_dir is not None else builder.default_runtime_dir()
    fixtures = collect_seed_fixtures(prompts_dir, docqa_targets)
    manifest = builder.build_corpus(
        corpus_id, fixtures,
        runtime_dir=rt,
        tier=SEED_TIER,
        version=1,
        notes=[TRANSCRIPT_PLACEHOLDER_NOTE],
    )

    # CONTRACT: benchlib.core.model.Fixture / benchlib.core.store.open_store
    # (owned by CoreData; landed per contract — keyword construction,
    # bucket_json as plain dict, write_fixtures INSERT OR REPLACE).

    store_file = Path(store_path) if store_path is not None else rt / "benchlib.sqlite"
    store = open_store(store_file)
    store.write_fixtures([
        Fixture(
            corpus_id=corpus_id,
            fixture_id=e.fixture_id,
            sha256=e.sha256,
            token_count=e.token_count,
            tokenizer_class=e.tokenizer_class,
            source_path=e.source_path,
            source_sha256=e.source_sha256,
            tier=e.tier,
            bucket_json=json.loads(e.bucket_json),
        )
        for e in manifest.entries
    ])

    return SeedBuild(
        manifest=manifest,
        runtime_dir=rt,
        store_path=store_file,
        manifest_sha256=builder.manifest_sha256(corpus_id, rt),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="benchlib.corpus.seed",
        description=f"build {CORPUS_ID} (docqa ladder + coding suites) "
                    "into the corpus store and register fixtures")
    ap.add_argument("--runtime-dir", default=None,
                    help="runtime root (default: benchlib.corpus.builder.default_runtime_dir())")
    ap.add_argument("--corpus-id", default=CORPUS_ID)
    ap.add_argument("--store", default=None,
                    help="sqlite path (default: <runtime-dir>/benchlib.sqlite)")
    ap.add_argument("--prompts-dir", default=str(coding.DEFAULT_PROMPTS_DIR))
    args = ap.parse_args(argv)

    result = build_seed_corpus(
        runtime_dir=args.runtime_dir,
        corpus_id=args.corpus_id,
        store_path=args.store,
        prompts_dir=args.prompts_dir,
    )
    tiers: dict[str, int] = {}
    for e in result.manifest.entries:
        tiers[e.tier] = tiers.get(e.tier, 0) + 1
    print(json.dumps({
        "corpus_id": result.manifest.corpus_id,
        "manifest_path": str(builder.manifest_file_path(
            result.manifest.corpus_id, result.runtime_dir)),
        "manifest_sha256": result.manifest_sha256,
        "store_path": str(result.store_path),
        "entries": len(result.manifest.entries),
        "tiers": tiers,
        "verify_problems": builder.verify_corpus(result.manifest.corpus_id,
                                                 result.runtime_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
