"""Tests for benchlib.corpus.docqa (promoted gateway realisticPrompt corpus)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchlib.corpus import docqa
from benchlib.corpus.builder import content_sha256


class DocqaDeterminismTest(unittest.TestCase):
    def test_same_target_same_bytes_and_stable_sha(self):
        for t in docqa.LADDER_TARGETS:
            self.assertEqual(docqa.render_prompt(t), docqa.render_prompt(t),
                             f"render_prompt({t}) not deterministic")
        f1 = docqa.build_fixtures()
        f2 = docqa.build_fixtures()
        self.assertEqual([(e.fixture_id, e.sha256) for e, _ in f1],
                         [(e.fixture_id, e.sha256) for e, _ in f2])

    def test_ladder_fixture_shapes(self):
        fixtures = docqa.build_fixtures()
        ids = [e.fixture_id for e, _ in fixtures]
        self.assertEqual(ids, [f"docqa-{t}" for t in docqa.LADDER_TARGETS])
        for entry, data in fixtures:
            text = data.decode("utf-8")
            bucket = json.loads(entry.bucket_json)
            self.assertEqual(entry.tier, "docqa")
            self.assertEqual(entry.tokenizer_class, "estimate-4-chars-per-token")
            self.assertEqual(entry.sha256, content_sha256(data))
            # honest estimate: token_count == measured chars // 4
            self.assertEqual(entry.token_count, len(text) // 4)
            self.assertEqual(bucket["chars"], len(text))
            self.assertTrue(text.startswith(docqa.HEADER))
            self.assertIn("\n\nQuestion: ", text)
            # ladder within 10% of the 4-chars/token estimate (varied prose)
            self.assertLess(abs(len(text) - 4 * bucket["target_tokens"]),
                            0.1 * 4 * bucket["target_tokens"])

    def test_padding_never_cuts_mid_word(self):
        for t in docqa.LADDER_TARGETS:
            prompt = docqa.render_prompt(t)
            dq = docqa.BENCH_DOC_QUESTIONS[t % len(docqa.BENCH_DOC_QUESTIONS)]
            tail = "\n\nQuestion: " + dq
            self.assertTrue(prompt.endswith(tail))
            body = prompt[len(docqa.HEADER): len(prompt) - len(tail)]
            body_chars = max(0, t * docqa.BENCH_CHARS_PER_TOKEN
                             - len(docqa.HEADER) - len(tail))
            full = docqa._tile_doc(body_chars, t % len(docqa.BENCH_CORPUS))
            # body is a prefix of the fully-tiled doc and the cut point (if
            # any) sits at a whitespace boundary — never mid-word.
            self.assertTrue(full.startswith(body), f"target {t}: body not prefix")
            if len(body) < len(full):
                self.assertTrue(full[len(body)].isspace(),
                                f"target {t}: cut is mid-word")
                self.assertFalse(body[-1].isspace())
                if len(full) > body_chars:  # a truncation actually occurred
                    self.assertEqual(full[len(body)], " ")

    def test_salt_prefix_works_and_ids_differ(self):
        base = docqa.render_prompt(2048)
        salted = docqa.render_prompt(2048, salt="run42")
        prefix = "[bench-salt run42]\n\n"
        self.assertTrue(salted.startswith(prefix))
        self.assertEqual(salted[len(prefix):], base)
        plain = {e.fixture_id: e.sha256 for e, _ in docqa.build_fixtures((2048,))}
        sfx = docqa.build_fixtures((2048,), salt="run42")
        self.assertEqual(len(sfx), 1)
        e, data = sfx[0]
        self.assertNotIn(e.fixture_id, plain)
        self.assertEqual(data.decode("utf-8"), salted)
        self.assertEqual(json.loads(e.bucket_json)["salted"], True)

    def test_tiny_target_is_plain_question(self):
        self.assertEqual(docqa.render_prompt(20),
                         docqa.BENCH_QUESTIONS[20 % len(docqa.BENCH_QUESTIONS)])

    def test_source_fingerprint_binds_constants(self):
        fp = docqa.source_fingerprint()
        self.assertEqual(fp, docqa.source_fingerprint())
        self.assertEqual(len(fp), 64)
        fixtures = docqa.build_fixtures((512,))
        self.assertEqual(fixtures[0][0].source_sha256, fp)
        self.assertIn("benchlib/corpus/docqa.py", fixtures[0][0].source_path)


if __name__ == "__main__":
    unittest.main()
