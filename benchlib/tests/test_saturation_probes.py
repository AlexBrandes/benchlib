"""compare: concurrency saturation probes common to both runs leave the inferential pairing (2026-11-23)."""
import json
import tempfile
import unittest
from pathlib import Path

from benchlib.core.compare import _saturation_probes


class _Store:
    def __init__(self, paths):
        self.paths = paths

    def query(self, sql, params):
        return [{"receipt_path": str(self.paths[params[0]])}]


def _receipt(d: Path, name: str, levels: dict) -> Path:
    p = d / f"{name}.json"
    p.write_text(json.dumps({"escalation": {b: {"stopping_level": lv} for b, lv in levels.items()}}))
    return p


class SaturationProbes(unittest.TestCase):
    def test_common_and_differing(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            store = _Store({"a": _receipt(d, "a", {"16k": 4, "32k": 4, "64k": 2}),
                            "b": _receipt(d, "b", {"16k": 4, "32k": 4, "64k": 2, "4k": 8})})
            r = _saturation_probes(store, "a", "b")
            self.assertEqual(r["common"], {("16k", 4), ("32k", 4), ("64k", 2)})
            self.assertEqual(r["differing"], {"4k": [None, 8]})

    def test_different_levels_exclude_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            store = _Store({"a": _receipt(d, "a", {"16k": 4}), "b": _receipt(d, "b", {"16k": 2})})
            r = _saturation_probes(store, "a", "b")
            self.assertEqual(r["common"], set())
            self.assertEqual(r["differing"], {"16k": [4, 2]})

    def test_missing_receipt_is_empty(self):
        class S:
            def query(self, sql, params):
                return [{"receipt_path": None}]
        r = _saturation_probes(S(), "a", "b")
        self.assertEqual(r["common"], set())
        self.assertIsNone(r["differing"])


if __name__ == "__main__":
    unittest.main()
