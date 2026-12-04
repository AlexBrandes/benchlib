"""benchlib.report: standard serving rows from cells + samples."""
from __future__ import annotations

import unittest

from benchlib.report import render_markdown, serving_rows


def _sample(cell, start, ttft, total, prompt=1000, out=100, decode_tps=None):
    return {"cell_id": cell,
            "client_json": {"window_start_ms": start, "window_end_ms": start + total},
            "started_utc": None, "ttft_ms": ttft, "total_ms": total,
            "prompt_tokens": prompt, "new_prefill_tokens": prompt,
            "completion_tokens": out,
            "decode_tps": decode_tps if decode_tps is not None
            else out / ((total - ttft) / 1000)}


class _Store:
    def __init__(self, cells, samples):
        self.cells, self.samples = cells, samples

    def query_cells(self, run_id):
        return self.cells

    def query_samples(self, run_id):
        return self.samples


def _cell(cid, conc, verdict="valid", warm=False, ctx="4k"):
    return {"cell_id": cid, "cache_state": "cold", "context_bucket": ctx,
            "concurrency": conc, "verdict": verdict, "is_warmup": warm}


class TestServingRows(unittest.TestCase):

    def test_single_stream_aggregate_equals_per_stream(self):
        store = _Store([_cell("a", 1)], [_sample("a", 0, 500, 1500)])
        (row,) = serving_rows(store, "r")
        self.assertAlmostEqual(row["prefill_tps"], 2000.0)   # 1000 tok / 0.5 s
        self.assertAlmostEqual(row["decode_agg_tps"], 100.0)  # 100 tok / 1.0 s
        self.assertAlmostEqual(row["decode_stream_tps"], 100.0)
        self.assertEqual(row["ttft_p50_ms"], 500)

    def test_concurrent_windows_use_unions_not_sums(self):
        # Stream 2 queues behind stream 1's prefill: prefill union [0, 1000],
        # decode union [500, 2000].
        store = _Store([_cell("b", 2)],
                       [_sample("b", 0, 500, 1500), _sample("b", 0, 1000, 2000)])
        (row,) = serving_rows(store, "r")
        self.assertAlmostEqual(row["prefill_tps"], 2000.0)   # 2000 tok / 1.0 s
        self.assertAlmostEqual(row["decode_agg_tps"], 200 / 1.5)
        self.assertAlmostEqual(row["decode_stream_tps"], 100.0)

    def test_warmup_skipped_and_stopped_cells_kept_as_not_run(self):
        store = _Store([_cell("w", 1, warm=True), _cell("a", 1),
                        _cell("s", 4, verdict="not-run")],
                       [_sample("w", 0, 9000, 9100), _sample("a", 0, 500, 1500)])
        rows = serving_rows(store, "r")
        self.assertEqual([(r["concurrency"], r["cells"]) for r in rows],
                         [(1, 1), (4, 0)])
        self.assertEqual(rows[0]["ttft_p50_ms"], 500)
        table = render_markdown(rows)
        self.assertIn("not run", table)

    def test_baseline_delta_is_plain_change(self):
        cand = _Store([_cell("a", 1)], [_sample("a", 0, 600, 1600)])
        base = _Store([_cell("a", 1)], [_sample("a", 0, 500, 1500)])
        table = render_markdown(serving_rows(cand, "c"), serving_rows(base, "b"))
        self.assertIn("600 ms (+20%)", table)   # slower TTFT reads +
        self.assertIn("1,667 (-17%)", table)    # lower prefill rate reads -

    def test_rows_sorted_by_numeric_context(self):
        store = _Store([_cell("x", 1, ctx="64k"), _cell("y", 1, ctx="4k"),
                        _cell("z", 1, ctx="16k")],
                       [_sample(c, 0, 500, 1500) for c in "xyz"])
        self.assertEqual([r["context_bucket"] for r in serving_rows(store, "r")],
                         ["4k", "16k", "64k"])


if __name__ == "__main__":
    unittest.main()
