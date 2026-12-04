"""Offline unit tests for benchlib.core.cache_state."""
import unittest

from benchlib.core.cache_state import SALT_MARKER, CacheController, salt_prefix


class TestSaltPrefix(unittest.TestCase):
    def test_deterministic_and_marked(self):
        p1 = salt_prefix("fixture body here", "run7-cold-3")
        p2 = salt_prefix("fixture body here", "run7-cold-3")
        self.assertEqual(p1, p2)
        self.assertTrue(p1.startswith(SALT_MARKER))
        self.assertIn("run7-cold-3", p1)

    def test_body_preserved_verbatim_after_nonce_line(self):
        body = "line one\nline two\n"
        p = salt_prefix(body, "s1")
        self.assertEqual(p.split("\n", 1)[1], body)

    def test_different_salts_different_prompts(self):
        self.assertNotEqual(salt_prefix("x", "a"), salt_prefix("x", "b"))

    def test_empty_or_none_salt_rejected(self):
        with self.assertRaises(ValueError):
            salt_prefix("x", None)
        with self.assertRaises(ValueError):
            salt_prefix("x", "")
        with self.assertRaises(ValueError):
            salt_prefix(None, "s")


class _GoodController:
    def clear(self) -> dict:
        return {"cleared": True}

    def seed(self, cell) -> dict:
        return {"seeded": cell}

    def verify(self, sample) -> dict:
        return {"cached_tokens": 0}


class _BadController:
    def clear(self) -> dict:
        return {}


class TestControllerProtocol(unittest.TestCase):
    def test_duck_typing_accepts_full_controller(self):
        self.assertIsInstance(_GoodController(), CacheController)

    def test_incomplete_controller_rejected(self):
        self.assertNotIsInstance(_BadController(), CacheController)


if __name__ == "__main__":
    unittest.main()
