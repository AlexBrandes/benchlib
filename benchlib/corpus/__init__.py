"""benchlib corpus store: realistic, content-addressed fixture corpora.

Tiers (design §4):
- ``docqa``      — promoted gateway realisticPrompt ladder (deterministic
                   128→128k doc-QA), see :mod:`benchlib.corpus.docqa`.
- ``coding``     — real coding/AIME prompt suites from mtplx, see
                   :mod:`benchlib.corpus.coding`.
- ``transcript`` — agent-shaped multi-turn renders of a real session JSONL,
                   see :mod:`benchlib.corpus.transcript` (operator-supplied
                   input; placeholder tier in default).

:mod:`benchlib.corpus.builder` owns the manifest format + content
addressing; :mod:`benchlib.corpus.seed` builds ``default``.
"""
from .builder import (
    CorpusEntry,
    CorpusManifest,
    build_corpus,
    check_heldout_disjoint,
    content_sha256,
    corpus_root,
    default_runtime_dir,
    fixture_file_path,
    load_manifest,
    manifest_file_path,
    manifest_sha256,
    verify_corpus,
)

__all__ = [
    "CorpusEntry",
    "CorpusManifest",
    "build_corpus",
    "check_heldout_disjoint",
    "content_sha256",
    "corpus_root",
    "default_runtime_dir",
    "fixture_file_path",
    "load_manifest",
    "manifest_file_path",
    "manifest_sha256",
    "verify_corpus",
]
