"""Tests for benchlib.corpus.builder (manifest build + content addressing)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchlib.corpus import builder
from benchlib.corpus.builder import CorpusEntry, build_corpus, content_sha256


def make_entry(fixture_id: str, data: bytes, tier: str = "docqa",
               sha: str | None = None, **kw) -> CorpusEntry:
    return CorpusEntry(
        fixture_id=fixture_id,
        sha256=content_sha256(data) if sha is None else sha,
        token_count=kw.pop("token_count", len(data) // 4),
        tokenizer_class=kw.pop("tokenizer_class", "estimate-4-chars-per-token"),
        source_path=kw.pop("source_path", f"test/{fixture_id}"),
        source_sha256=kw.pop("source_sha256", "0" * 64),
        tier=tier,
        bucket_json=kw.pop("bucket_json", json.dumps({"kind": tier})),
    )


class BuilderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.rt = Path(self._tmp.name) / "runtime"

    def test_build_writes_manifest_and_content_addressed_fixtures(self):
        a, b = b"alpha prompt text", b"beta prompt text"
        m = build_corpus("c-test", [(make_entry("f-a", a), a),
                                    (make_entry("f-b", b), b)],
                         runtime_dir=self.rt, tier="docqa")
        self.assertEqual(m.corpus_id, "c-test")
        manifest_path = builder.manifest_file_path("c-test", self.rt)
        self.assertTrue(manifest_path.exists())
        raw = json.loads(manifest_path.read_text("utf-8"))
        self.assertEqual({k: raw[k] for k in ("corpus_id", "tier", "version")},
                         {"corpus_id": "c-test", "tier": "docqa", "version": 1})
        for eid, data in (("f-a", a), ("f-b", b)):
            sha = content_sha256(data)
            fx = builder.fixture_file_path("c-test", sha, self.rt)
            self.assertTrue(fx.exists(), f"fixture file for {eid} missing")
            self.assertEqual(fx.read_bytes(), data)
        # verify_corpus passes; manifest sha256 is the file's own digest
        self.assertEqual(builder.verify_corpus("c-test", self.rt), [])
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.assertEqual(builder.manifest_sha256("c-test", self.rt), digest)

    def test_manifest_roundtrip_and_entry_fields(self):
        data = b"x" * 100
        m = build_corpus("c-rt", [(make_entry("f-x", data), data)],
                         runtime_dir=self.rt, notes=["n1"])
        loaded = builder.load_manifest("c-rt", self.rt)
        self.assertEqual(loaded.to_json(), m.to_json())
        e = loaded.entries[0]
        self.assertEqual(
            {k: getattr(e, k) for k in
             ("fixture_id", "sha256", "token_count", "tokenizer_class",
              "source_path", "source_sha256", "tier")},
            {"fixture_id": "f-x", "sha256": content_sha256(data),
             "token_count": 25, "tokenizer_class": "estimate-4-chars-per-token",
             "source_path": "test/f-x", "source_sha256": "0" * 64,
             "tier": "docqa"})
        self.assertEqual(json.loads(e.bucket_json), {"kind": "docqa"})
        self.assertEqual(loaded.notes, ["n1"])

    def test_duplicate_bytes_share_one_fixture_file(self):
        same = b"identical bytes"
        build_corpus("c-dup", [(make_entry("f-1", same), same),
                               (make_entry("f-2", same), same)],
                     runtime_dir=self.rt)
        fx_dir = builder.corpus_root("c-dup", self.rt) / "fixtures"
        self.assertEqual(list(fx_dir.iterdir()),
                         [fx_dir / f"{content_sha256(same)}.txt"])

    def test_sha_mismatch_and_duplicate_id_rejected(self):
        data = b"real bytes"
        bad = make_entry("f-bad", data, sha="f" * 64)
        with self.assertRaisesRegex(ValueError, "content-addressing mismatch"):
            build_corpus("c-bad", [(bad, data)], runtime_dir=self.rt)
        with self.assertRaisesRegex(ValueError, "duplicate fixture_id"):
            build_corpus("c-dupeid", [(make_entry("f-s", data), data),
                                      (make_entry("f-s", b"other bytes"), b"other bytes")],
                         runtime_dir=self.rt)

    def test_empty_sha_autofilled_from_bytes(self):
        data = b"content addressed"
        e = make_entry("f-auto", data, sha="")
        m = build_corpus("c-auto", [(e, data)], runtime_dir=self.rt)
        self.assertEqual(m.entries[0].sha256, content_sha256(data))
        self.assertEqual(builder.verify_corpus("c-auto", self.rt), [])

    def test_tampered_fixture_detected(self):
        data = b"immutable bytes"
        build_corpus("c-tamper", [(make_entry("f-t", data), data)],
                     runtime_dir=self.rt)
        fx = builder.fixture_file_path("c-tamper", content_sha256(data), self.rt)
        fx.write_bytes(b"tampered!!")
        problems = builder.verify_corpus("c-tamper", self.rt)
        self.assertEqual(len(problems), 1)
        self.assertIn("f-t", problems[0])
        self.assertIn("sha mismatch", problems[0])

    def test_heldout_disjointness_enforced(self):
        d1, d2 = b"held out doc", b"benchable doc"
        h = make_entry("held-1", d1, source_path="heldout/src")
        build_corpus("c-hold", [(make_entry("main-1", d2), d2)],
                     runtime_dir=self.rt, held_out=[h])  # disjoint: ok
        clash = make_entry("main-1", d1, source_path="other")
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_corpus("c-hold2", [(make_entry("main-1", d2), d2)],
                         runtime_dir=self.rt, held_out=[clash])

    def test_entry_validation(self):
        with self.assertRaises(ValueError):
            make_entry("f", b"x", sha="not-hex")
        with self.assertRaises(ValueError):
            make_entry("f", b"x", token_count=-1)
        with self.assertRaises(ValueError):
            make_entry("f", b"x", bucket_json="{not json")


if __name__ == "__main__":
    unittest.main()
