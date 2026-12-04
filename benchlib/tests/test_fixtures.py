"""Offline unit tests for benchlib.core.fixtures."""
import hashlib
import os
import tempfile
import unittest
from unittest import mock
from benchlib.core import fixtures


def make_fixture(text):
    """minimal fixture: exact_prompt accepts any object with .text."""
    return type("F", (), {"text": text})()


class TestContentHash(unittest.TestCase):
    def test_known_sha256(self):
        want = hashlib.sha256(b"abc").hexdigest()
        self.assertEqual(fixtures.content_hash("abc"), want)

    def test_bytes_and_str_agree(self):
        self.assertEqual(fixtures.content_hash("x"),
                         fixtures.content_hash(b"x"))


class _FakeStore:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def query(self, sql, params=()):
        self.calls.append((sql, params))
        return sorted((r for r in self.rows if r["corpus_id"] == params[0]),
                      key=lambda r: r["fixture_id"])


class TestLoadCorpus(unittest.TestCase):
    ROWS = [
        {"corpus_id": "c1", "fixture_id": "f002", "sha256": "b" * 64,
         "token_count": 100, "tokenizer_class": "llama-bpe",
         "source_path": "/x/2.txt", "source_sha256": None, "tier": "docQA",
         "bucket_json": None},
        {"corpus_id": "c1", "fixture_id": "f001", "sha256": "a" * 64,
         "token_count": 50, "tokenizer_class": "llama-bpe",
         "source_path": "/x/1.txt", "source_sha256": None, "tier": "docQA",
         "bucket_json": None},
        {"corpus_id": "c2", "fixture_id": "f003", "sha256": "c" * 64,
         "token_count": 10, "tokenizer_class": None, "source_path": "/x/3.txt",
         "source_sha256": None, "tier": None, "bucket_json": None},
    ]

    def test_filters_by_corpus_and_orders(self):
        store = _FakeStore(self.ROWS)
        out = fixtures.load_corpus("c1", store)
        self.assertEqual([f.fixture_id for f in out], ["f001", "f002"])
        self.assertTrue(all(isinstance(f, fixtures.Fixture) for f in out))
        sql, params = store.calls[0]
        self.assertIn("WHERE corpus_id IN (?)", sql)
        self.assertEqual(params, ("c1",))

    def test_plugin_corpus_aliases_are_queried_too(self):
        import types
        from unittest import mock
        plugin = types.SimpleNamespace(CORPUS_ALIASES={"older-name": "default"})
        store = _FakeStore(self.ROWS)
        with mock.patch("benchlib.plugins.loaded", return_value=[plugin]):
            fixtures.load_corpus("default", store)
        sql, params = store.calls[0]
        self.assertEqual(params, ("default", "older-name"))

    def test_fixture_text_falls_back_to_content_addressed_corpus(self):
        text = "content-addressed benchmark fixture"
        sha = fixtures.content_hash(text)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "corpus", "c1", "fixtures",
                                f"{sha}.txt")
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(text)
            fixture = fixtures.Fixture(
                corpus_id="c1", fixture_id="f1", sha256=sha,
                token_count=4, tokenizer_class="default",
                source_path="descriptive/source#not-a-file",
                source_sha256=sha, tier="docqa", bucket_json=None)
            with mock.patch.dict(os.environ,
                                 {"BENCHLIB_RUNTIME": tmp}):
                self.assertEqual(fixtures.fixture_text(fixture), text)


class TestExactPrompt(unittest.TestCase):
    WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa "

    def _words(self, n):
        return (self.WORDS * ((n // 10) + 1)).split()[:n]

    def counter(self, text):
        return len(text.split())

    def test_trim_cuts_at_word_boundary_deterministic(self):
        f = make_fixture(" ".join(self._words(60)))
        p1 = fixtures.exact_prompt(f, 20, salt=None, token_counter=self.counter)
        p2 = fixtures.exact_prompt(f, 20, salt=None, token_counter=self.counter)
        self.assertEqual(p1, p2)                       # determinism
        self.assertLessEqual(self.counter(p1), 20)
        self.assertEqual(self.counter(p1), 20)         # targets the budget
        body = " ".join(self._words(60))
        self.assertTrue(body.startswith(p1))           # pure prefix
        rest = body[len(p1):]
        self.assertTrue(rest.startswith(" ") or rest == "")  # never mid-word

    def test_grow_repeats_real_sections_never_filler(self):
        body = "The gateway routes requests.\n\nThe scheduler admits work."
        f = make_fixture(body)
        p = fixtures.exact_prompt(f, 40, salt=None, token_counter=self.counter)
        self.assertGreater(self.counter(p), self.counter(body))
        self.assertLessEqual(self.counter(p), 40)
        # grown material is the fixture's own prose, rotated
        self.assertIn("The scheduler admits work.", p[40:])
        self.assertNotIn("lorem", p.lower())

    def test_salt_prefix_applied(self):
        f = make_fixture("hello world foo bar")
        p = fixtures.exact_prompt(f, 2, salt="run42.r1",
                                  token_counter=self.counter)
        self.assertTrue(p.startswith(fixtures.SALT_MARKER))
        self.assertIn("run42.r1", p)
        self.assertIn("hello world", p)

    def test_invalid_target_raises(self):
        f = make_fixture("hello world")
        with self.assertRaises(ValueError):
            fixtures.exact_prompt(f, 0)
        with self.assertRaises(ValueError):
            fixtures.exact_prompt(f, None)

    def test_estimate_tokens_default_ratio(self):
        # default heuristic: 4 chars/token
        self.assertEqual(fixtures.estimate_tokens("x" * 400), 100)


if __name__ == "__main__":
    unittest.main()
