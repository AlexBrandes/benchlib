"""Offline unit tests for benchlib.core.timing parsers against REAL formats."""
import unittest

from benchlib.core import timing


class TestRegistry(unittest.TestCase):

    def test_client_mono_is_exploratory_only(self):
        self.assertEqual(timing.EXPLORATORY_ONLY_SOURCES,
                         {"client-mono", "client-stream"})
        f = timing.parse_client_mono(0.0, 0.5, 2.5, 100)
        self.assertTrue(f["exploratory_only"])
        self.assertEqual(f["timing_source"], "client-mono")
        self.assertAlmostEqual(f["ttft_ms"], 500.0)
        self.assertAlmostEqual(f["total_ms"], 2500.0)
        self.assertAlmostEqual(f["decode_ms"], 2000.0)
        self.assertAlmostEqual(f["decode_tps"], 50.0)   # 100 tok / 2.0 s

    def test_unknown_source_raises(self):
        with self.assertRaises(KeyError):
            timing.get_timing_source("nope")

    def test_request_timing_excludes_queue_and_prefill_from_decode_rate(self):
        parse = timing.get_timing_source("vllm-request")
        result = parse({"queue_time_ms": 20, "time_to_first_token_ms": 80,
                        "generation_time_ms": 200,
                        "tokens_per_second": 40 / 0.28}, 40)
        self.assertEqual(result["ttft_ms"], 100)
        self.assertEqual(result["total_ms"], 300)
        self.assertEqual(result["decode_tps"], 200)
        self.assertEqual(result["engine_prefill_ms"], 80)

    def test_request_timing_rejects_speculation_only_metrics(self):
        parse = timing.get_timing_source("vllm-request")
        with self.assertRaises(ValueError):
            parse({"speculative_decoding": {"num_drafts": 8}}, 40)


class TestDs4Log(unittest.TestCase):
    # Fixture lines use the real ds4-server format parsed by
    # ds4-server log format (decode-only avg).
    LINES = [
        "[12:00:00] prefill chunk 2048 avg=812.44 t/s\n",
        "[12:00:03] chat ctx=0..32768:32768 gen=64 thinking 40% "
        "decoding 100.0% avg=41.2 t/s\n",
        "[12:00:05] chat ctx=0..32768:32768 gen=64 finish=stop 2.51s\n",
        # second request: no decoding line -> decode_tps must be None,
        # never carry over from the previous request
        "[12:00:07] chat ctx=32768..32880:112 gen=8 finish=stop 0.30s\n",
    ]

    def test_records_decode_only_average_and_prefill(self):
        reqs = timing.parse_ds4_log(self.LINES)
        self.assertEqual(len(reqs), 2)
        r0, r1 = reqs
        self.assertAlmostEqual(r0["decode_tps"], 41.2)
        self.assertAlmostEqual(r0["cold_prefill_tps"], 812.44)
        self.assertEqual(r0["completion_tokens"], 64)
        self.assertEqual(r0["finish"], "stop")
        self.assertAlmostEqual(r0["total_ms"], 2510.0)
        # decode-only: 64 tok @ 41.2 t/s
        self.assertAlmostEqual(r0["decode_ms"], 64 / 41.2 * 1000.0, places=6)
        self.assertIsNone(r1["decode_tps"])       # no carry-over
        self.assertIsNone(r1["cold_prefill_tps"])
        self.assertEqual(r1["span_n"], 112)       # incremental 111-tok pattern

    def test_empty_log(self):
        self.assertEqual(timing.parse_ds4_log([]), [])


class TestOmlxUsage(unittest.TestCase):
    def test_seconds_to_ms_and_cached(self):
        usage = {
            "prompt_tokens": 32768, "completion_tokens": 256,
            "total_tokens": 33024,
            "prompt_tokens_details": {"cached_tokens": 32767},
            "time_to_first_token": 0.42,
            "prompt_eval_duration": 0.40,
            "generation_duration": 6.1,
            "total_time": 6.55,
            "prompt_tokens_per_second": 2.5,       # stale engine field, ignored
            "generation_tokens_per_second": 41.97,
        }
        f = timing.parse_omlx_usage(usage)
        self.assertEqual(f["timing_source"], "omlx-usage")
        self.assertAlmostEqual(f["ttft_ms"], 420.0)
        self.assertAlmostEqual(f["prefill_ms"], 400.0)
        self.assertAlmostEqual(f["decode_ms"], 6100.0)
        self.assertAlmostEqual(f["total_ms"], 6550.0)
        self.assertEqual(f["cached_tokens"], 32767)
        self.assertEqual(f["new_prefill_tokens"], 1)
        self.assertAlmostEqual(f["decode_tps"], 256 / 6.1)   # recomputed, not the stale field
        self.assertAlmostEqual(f["cold_prefill_tps"], 1 / 0.400)
        self.assertAlmostEqual(f["cached_prefill_tps"], 32768 / 0.420)

    def test_missing_fields_stay_none(self):
        f = timing.parse_omlx_usage({"prompt_tokens": 10})
        self.assertIsNone(f["ttft_ms"])
        self.assertIsNone(f["cached_tokens"])
        self.assertIsNone(f["new_prefill_tokens"])
        self.assertIsNone(f["decode_tps"])


class TestMtplxStats(unittest.TestCase):
    def test_authoritative_fields(self):
        stats = {
            "prompt_tokens": 8192, "completion_tokens": 128,
            "cached_tokens": 8191, "new_prefill_tokens": 1,
            "elapsed_s": 4.25, "prompt_eval_time_s": 0.02,
            "decode_elapsed_s": 4.0, "tok_s": 32.0, "end_to_end_tok_s": 30.1,
        }
        f = timing.parse_mtplx_stats(stats)
        self.assertEqual(f["timing_source"], "mtplx-stats")
        self.assertAlmostEqual(f["prefill_ms"], 20.0)
        self.assertAlmostEqual(f["decode_ms"], 4000.0)
        self.assertAlmostEqual(f["total_ms"], 4250.0)
        self.assertAlmostEqual(f["decode_tps"], 128 / 4.0)
        self.assertAlmostEqual(f["end_to_end_tps"], 30.1)
        self.assertAlmostEqual(f["cached_prefill_tps"], 8192 / 0.020)

    def test_decode_derived_from_elapsed_when_missing(self):
        stats = {"elapsed_s": 10.0, "prompt_eval_time_s": 3.0,
                 "cache_restore_time_s": 0.5, "completion_tokens": 131,
                 "cached_tokens": 0, "prompt_tokens": 100}
        f = timing.parse_mtplx_stats(stats)
        self.assertAlmostEqual(f["decode_ms"], 6500.0)   # 10 - 3 - 0.5
        self.assertEqual(f["new_prefill_tokens"], 100)
        self.assertIsNone(f["cached_prefill_tps"])       # cold row


class TestMlxserveTimings(unittest.TestCase):
    def test_server_zig_object(self):
        # shape emitted by server.zig formatTimingsObject
        timings = {"prompt_n": 1024, "cached_n": 1023, "prompt_ms": 12.5,
                   "prompt_per_second": 80.0, "predicted_n": 64,
                   "predicted_ms": 1600.0, "predicted_per_second": 40.0,
                   "tokenize_ms": 0.0}
        f = timing.parse_mlxserve_timings(timings)
        self.assertEqual(f["prompt_tokens"], 1024)
        self.assertEqual(f["cached_tokens"], 1023)
        self.assertEqual(f["new_prefill_tokens"], 1)
        self.assertAlmostEqual(f["prefill_ms"], 12.5)
        self.assertAlmostEqual(f["decode_tps"], 64 / 1.6)
        self.assertAlmostEqual(f["cold_prefill_tps"], 1 / 0.0125)

    def test_falls_back_to_engine_rate(self):
        f = timing.parse_mlxserve_timings(
            {"prompt_n": 100, "cached_n": 0, "prompt_ms": 0.0,
             "prompt_per_second": 512.0, "predicted_n": 0,
             "predicted_ms": 0.0, "predicted_per_second": 0.0})
        self.assertIsNone(f["decode_tps"])       # zero denominator -> None
        self.assertAlmostEqual(f["cold_prefill_tps"], 512.0)


class TestGatewaySqliteRow(unittest.TestCase):
    ROW = {
        "queue_ms": 5.0, "ttft_ms": 1000.0, "prefill_ms": 900.0,
        "decode_ms": 2000.0, "total_ms": 3010.0, "tpot_ms": 15.6,
        "prompt_tokens": 4096, "completion_tokens": 128,
        "cached_tokens": 0, "new_prefill_tokens": 4096,
        "prefill_tps": 4551.1, "decode_tps": 64.0,
        "status": "ok", "timing_source": "backend",
        "route_id": "r-7", "host_id": "host-a", "fallback": 0,
        "requested_model": "glm-5.3-flash",
    }

    def test_maps_and_recomputes_rates(self):
        f = timing.parse_gateway_sqlite_row(dict(self.ROW))
        self.assertAlmostEqual(f["prefill_ms"], 900.0)
        self.assertAlmostEqual(f["decode_tps"], 128 / 2.0)   # recomputed
        self.assertAlmostEqual(f["cold_prefill_tps"], 4096 / 0.900)
        self.assertIsNone(f["cached_prefill_tps"])           # cold row: no warm rate
        self.assertEqual(f["client_json"], {"route_id": "r-7", "host_id": "host-a",
                                            "fallback": 0, "requested_model": "glm-5.3-flash"})

    def test_warm_row_and_new_prefill_derivation(self):
        row = dict(self.ROW, cached_tokens=4095, new_prefill_tokens=None,
                   prefill_tps=None)
        f = timing.parse_gateway_sqlite_row(row)
        self.assertEqual(f["new_prefill_tokens"], 1)
        self.assertAlmostEqual(f["cold_prefill_tps"], 1 / 0.900)
        self.assertAlmostEqual(f["cached_prefill_tps"], 4096 / 1.000)

    def test_nulls_stay_null(self):
        row = dict(self.ROW, decode_ms=None, decode_tps=None, ttft_ms=None)
        f = timing.parse_gateway_sqlite_row(row)
        self.assertIsNone(f["decode_tps"])
        self.assertIsNone(f["cached_prefill_tps"])


class TestAggregateMath(unittest.TestCase):
    def test_union_wall_merges_overlaps(self):
        self.assertAlmostEqual(
            timing.union_wall_ms([(0, 100), (50, 150)]), 150.0)
        self.assertAlmostEqual(
            timing.union_wall_ms([(0, 100), (200, 300)]), 200.0)
        self.assertIsNone(timing.union_wall_ms([]))
        self.assertIsNone(timing.union_wall_ms([(5, 1)]))   # reversed span dropped

    def test_aggregate_uses_union_not_sum(self):
        # two 100 ms streams fully overlapped: union 100 ms, NOT 200 ms
        wall = timing.union_wall_ms([(0, 100), (0, 100)])
        self.assertAlmostEqual(timing.aggregate_output_tps(200, wall), 2000.0)

    def test_rate_guards(self):
        self.assertIsNone(timing.cached_prefill_tps(100, 0))
        self.assertIsNone(timing.cached_prefill_tps(None, 10))
        self.assertIsNone(timing.cold_prefill_tps(0, 10))
        self.assertIsNone(timing.decode_rate(10, None))
        self.assertAlmostEqual(timing.cached_prefill_tps(1000, 500), 2000.0)
        self.assertAlmostEqual(timing.cold_prefill_tps(4096, 2048), 2000.0)


if __name__ == "__main__":
    unittest.main()
