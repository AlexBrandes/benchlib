"""Tests for benchlib.corpus.coding (real mtplx prompt suite loader).

Reads the five suite files vendored from MTPLX (vendor/mtplx_prompts)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchlib.corpus import coding
from benchlib.corpus.builder import content_sha256

PROMPTS = coding.DEFAULT_PROMPTS_DIR


class CodingLoaderTest(unittest.TestCase):
    def test_all_five_real_suites_parse(self):
        self.assertTrue(PROMPTS.is_dir(), f"missing {PROMPTS}")
        cases = coding.load_suites()
        suites = {c.suite for c in cases}
        self.assertEqual(suites, {Path(s).stem for s in coding.SUITE_FILES})
        self.assertGreaterEqual(len(cases), 40)  # 6+1+1+30+24 in practice
        ids = [c.fixture_id for c in cases]
        self.assertEqual(len(ids), len(set(ids)), "fixture ids must be unique")
        for c in cases:
            self.assertTrue(c.prompt.strip())
            self.assertTrue(c.category)
            self.assertEqual(len(c.source_sha256), 64)

    def test_build_fixtures_content_addressed_with_category_buckets(self):
        cases = {c.fixture_id: c for c in coding.load_suites()}
        fixtures = coding.build_fixtures()
        self.assertEqual(set(cases), {e.fixture_id for e, _ in fixtures})
        cats = set()
        for entry, data in fixtures:
            case = cases[entry.fixture_id]
            self.assertEqual(data.decode("utf-8"), case.prompt)
            self.assertEqual(entry.sha256, content_sha256(data))
            self.assertEqual(entry.tier, "coding")
            self.assertEqual(entry.token_count, len(case.prompt) // 4)
            self.assertEqual(entry.source_sha256, case.source_sha256)
            self.assertEqual(entry.source_sha256,
                             content_sha256(Path(entry.source_path).read_bytes()))
            bucket = json.loads(entry.bucket_json)
            self.assertEqual(bucket["kind"], "coding")
            self.assertEqual(bucket["category"], case.category)
            self.assertEqual(bucket["suite"], case.suite)
            self.assertEqual(bucket["max_tokens"], case.max_tokens)
            cats.add(bucket["category"])
        self.assertIn("warm_coding", cats)
        self.assertIn("cold_coding", cats)

    def test_aime_rows_use_problem_field_and_set_category(self):
        cases = coding.load_suite(PROMPTS / "aime_2026.jsonl")
        self.assertEqual(len(cases), 30)
        raw = json.loads((PROMPTS / "aime_2026.jsonl")
                         .read_text("utf-8").splitlines()[0])
        self.assertEqual(cases[0].prompt, raw["problem"])
        self.assertEqual(cases[0].category, raw["set"])
        self.assertIsNone(cases[0].max_tokens)
        self.assertTrue(all(c.fixture_id.startswith("coding-aime_2026-")
                            for c in cases))

    def test_fail_closed_on_bad_lines(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.jsonl"
            bad.write_text('{"id":"a","prompt":"ok"}\nnot json\n', "utf-8")
            with self.assertRaisesRegex(ValueError, r"bad\.jsonl:2"):
                coding.load_suite(bad)
            missing = Path(td) / "missing.jsonl"
            missing.write_text('{"id":"a","category":"warm_coding"}\n', "utf-8")
            with self.assertRaisesRegex(ValueError, "missing id or prompt"):
                coding.load_suite(missing)
            blank = Path(td) / "blank.jsonl"
            blank.write_text('{"id":"a","prompt":"p"}\n\n', "utf-8")
            self.assertEqual(len(coding.load_suite(blank)), 1)

    def test_determinism(self):
        a = [(e.fixture_id, e.sha256) for e, _ in coding.build_fixtures()]
        b = [(e.fixture_id, e.sha256) for e, _ in coding.build_fixtures()]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
