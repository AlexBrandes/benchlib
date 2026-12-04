"""Tests for benchlib.corpus.seed (default builder, tmp runtime only)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchlib.corpus import builder, coding, docqa, seed

# CONTRACT: CoreData-owned core modules (landed per contract).
from benchlib.core.store import open_store


class SeedTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.rt = Path(self._tmp.name) / "runtime"

    def test_builds_corpus_v1_and_manifest_sha_verifies(self):
        res = seed.build_seed_corpus(runtime_dir=self.rt)
        manifest_path = builder.manifest_file_path("default", self.rt)
        self.assertTrue(manifest_path.exists())
        self.assertEqual(res.manifest.corpus_id, "default")
        # manifest sha256 verifies against the file's own bytes
        import hashlib
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.assertEqual(res.manifest_sha256, digest)
        self.assertEqual(builder.manifest_sha256("default", self.rt), digest)
        # every fixture file's content matches its recorded sha256
        self.assertEqual(builder.verify_corpus("default", self.rt), [])

    def test_tiers_docqa_coding_and_transcript_placeholder_documented(self):
        res = seed.build_seed_corpus(runtime_dir=self.rt)
        tiers = {}
        for e in res.manifest.entries:
            tiers[e.tier] = tiers.get(e.tier, 0) + 1
        self.assertEqual(set(tiers), {"docqa", "coding"})
        self.assertEqual(tiers["docqa"], len(docqa.LADDER_TARGETS))
        self.assertEqual(tiers["coding"], len(coding.load_suites()))
        raw = json.loads(builder.manifest_file_path("default", self.rt)
                         .read_text("utf-8"))
        self.assertTrue(any("transcript tier placeholder" in n
                            for n in raw["notes"]))

    def test_fixtures_registered_in_store(self):
        res = seed.build_seed_corpus(runtime_dir=self.rt)
        self.assertEqual(res.store_path, self.rt / "benchlib.sqlite")
        store = open_store(res.store_path)
        rows = store.query(
            "SELECT fixture_id, sha256, tier, token_count FROM fixtures "
            "WHERE corpus_id=? ORDER BY fixture_id", ("default",))
        by_id = {e.fixture_id: e for e in res.manifest.entries}
        self.assertEqual({r["fixture_id"] for r in rows}, set(by_id))
        for r in rows:
            e = by_id[r["fixture_id"]]
            self.assertEqual(r["sha256"], e.sha256)
            self.assertEqual(r["tier"], e.tier)
            self.assertEqual(r["token_count"], e.token_count)

    def test_rebuild_is_idempotent(self):
        r1 = seed.build_seed_corpus(runtime_dir=self.rt)
        r2 = seed.build_seed_corpus(runtime_dir=self.rt)
        self.assertEqual([e.sha256 for e in r1.manifest.entries],
                         [e.sha256 for e in r2.manifest.entries])
        self.assertEqual(builder.verify_corpus("default", self.rt), [])
        store = open_store(r2.store_path)
        n = store.query("SELECT COUNT(*) AS n FROM fixtures")[0]["n"]
        self.assertEqual(n, len(r2.manifest.entries))

    def test_cli_main(self):
        rc = seed.main(["--runtime-dir", str(self.rt)])
        self.assertEqual(rc, 0)
        self.assertTrue(builder.manifest_file_path("default", self.rt).exists())


if __name__ == "__main__":
    unittest.main()
