"""Round-trip and validation tests for benchlib.core.model."""

import dataclasses
import json
import unittest

from benchlib.core import model as m


def full_run() -> m.Run:
    return m.Run(
        run_id="run-001",
        created_utc="2026-09-23T12:00:00Z",
        purpose="baseline",
        host=m.HostIdentity(host_id="host-a", platform="mac", gpu="M1 Ultra",
                            memory_gb=128, os_build="25.5.0", power_mode="high",
                            extra={"arch": "arm64"}),
        model=m.ModelIdentity(requested_id="qwen38", resolved_id="/models/qwen38",
                              path="/models/qwen38/4bit", sha256="ab" * 32,
                              revision="v3", dtype="fp16", quantization="q4",
                              tokenizer_class="hf-qwen2-bpe"),
        engine=m.EngineIdentity(name="mtplx", revision="deadbeef", dirty=False,
                                config_sha256="cd" * 32, timing_source="mtplx-stats",
                                flags={"mtp": True}),
        gateway=m.GatewayIdentity(url="http://127.0.0.1:8080",
                                  config_sha256="ef" * 32, lease_owner="bench",
                                  lease_acquired_utc="2026-09-23T11:59:00Z",
                                  lease_drain_ms=250, route_id="r7"),
        workload=m.WorkloadIdentity(workload_class="ladder",
                                    workload_version="2.0", corpus_id="default",
                                    corpus_sha256="01" * 32,
                                    fixture_ids=["f512", "f8k"],
                                    context_bucket="8k", output_target=256,
                                    cache_state="cold", concurrency=1,
                                    temperature=0.0, seed=1234),
        decision_margin=m.DecisionMargin(primary_metric="decode_tps",
                                         direction="up", required_delta_pct=10.0,
                                         ci_lower_pct=5.0, tail_reg_pct=0.0,
                                         quality_reg_pp=0.0),
        manifest_sha256="ff" * 32,
        verdict="valid",
        provenance_completeness="complete",
        receipt_path="runtime/benchlib/runs/run-001/receipt.json",
        dir_path="runtime/benchlib/runs/run-001",
        notes=["paired ABBA"],
    )


def full_sample() -> m.Sample:
    return m.Sample(
        run_id="run-001", cell_id="c-8k-cold-1", sample_idx=2,
        request_key="req-42", started_utc="2026-09-23T12:00:01Z", status=200,
        timing_source="gateway-sqlite", queue_ms=1.5, ttft_ms=812.25,
        prefill_ms=700.0, decode_ms=1500.5, total_ms=2312.75, tpot_ms=11.2,
        prompt_tokens=8192, completion_tokens=256, cached_tokens=0,
        new_prefill_tokens=8192, cold_prefill_tps=11703.1,
        cached_prefill_tps=None, decode_tps=170.6,
        engagement_json={"lease": True, "route": "r7"},
        correctness_json={"output_sha256": "aa" * 32},
        output_sha256="aa" * 32,
        client_json={"mono_ms": 2320.0},
    )


class RoundTripTest(unittest.TestCase):
    def assert_roundtrip(self, obj):
        data = obj.to_json()
        json.dumps(data)  # must be JSON-serializable
        back = type(obj).from_json(data)
        self.assertEqual(obj, back)

    def test_run_roundtrip(self):
        self.assert_roundtrip(full_run())

    def test_sample_roundtrip(self):
        self.assert_roundtrip(full_sample())

    def test_every_dataclass_roundtrip(self):
        objs = [
            m.HostIdentity(host_id="h", platform="mac", gpu="g", memory_gb=64,
                           os_build="1", power_mode="auto", extra={}),
            m.ModelIdentity(requested_id="r", resolved_id="s", path="p",
                            sha256="h", revision="1", dtype="bf16",
                            quantization="q8", tokenizer_class="t"),
            m.EngineIdentity(name="ds4", revision="abc", dirty=True,
                             config_sha256="d", timing_source="ds4-log", flags={}),
            m.GatewayIdentity(url="u", config_sha256="c", lease_owner="o",
                              lease_acquired_utc="t", lease_drain_ms=0, route_id="r"),
            m.WorkloadIdentity(workload_class="c", workload_version="2",
                               corpus_id="cid", corpus_sha256="cs",
                               fixture_ids=["a"], context_bucket="512",
                               output_target=128, cache_state="warm",
                               concurrency=4, temperature=0.7, seed=9),
            m.DecisionMargin(primary_metric="ttft_ms", direction="down",
                             required_delta_pct=10.0, ci_lower_pct=5.0,
                             tail_reg_pct=2.0, quality_reg_pp=1.0),
            m.Cell(run_id="r", cell_id="c", arm="A", cache_state="cold",
                   context_bucket="512", output_target=128, concurrency=1,
                   order_seed=7, rep_index=0, is_warmup=True, verdict="valid",
                   invalid_reason=None, cell_json={"fixture_id": "f"}),
            full_sample(),
            m.Fixture(corpus_id="default", fixture_id="f512", sha256="be" * 32,
                      token_count=512, tokenizer_class="hf-qwen2-bpe",
                      source_path="benchlib/corpus", source_sha256="de" * 32,
                      tier="docqa", bucket_json={"prompt": "0-8K"}),
        ]
        for obj in objs:
            with self.subTest(type(obj).__name__):
                self.assert_roundtrip(obj)

    def test_schema_ids(self):
        self.assertEqual(full_run().to_json()["schema_id"], "benchlib.run.v2")
        self.assertEqual(m.Cell(run_id="r", cell_id="c").to_json()["schema_id"],
                         "benchlib.cell.v2")
        self.assertEqual(m.Sample(run_id="r", cell_id="c", sample_idx=0).to_json()["schema_id"],
                         "benchlib.sample.v2")
        self.assertEqual(m.SCHEMA_ID_RUN, "benchlib.run.v2")
        self.assertEqual(m.SCHEMA_ID_CELL, "benchlib.cell.v2")
        self.assertEqual(m.SCHEMA_ID_SAMPLE, "benchlib.sample.v2")


class ValidationTest(unittest.TestCase):
    def test_invalid_purpose_rejected(self):
        with self.assertRaises(ValueError):
            m.Run(run_id="r", purpose="vibes")

    def test_invalid_verdict_rejected(self):
        with self.assertRaises(ValueError):
            m.Run(run_id="r", verdict="probably")
        with self.assertRaises(ValueError):
            m.Cell(run_id="r", cell_id="c", cache_state="lukewarm")

    def test_none_literals_allowed_for_importers(self):
        run = m.Run(run_id="r")  # purpose/verdict absent -> NULL, never invented
        self.assertIsNone(run.purpose)
        self.assertIsNone(run.verdict)

    def test_from_json_forward_tolerant(self):
        data = full_run().to_json()
        data["future_field"] = {"surprise": 1}
        back = m.Run.from_json(data)
        self.assertEqual(back, full_run())
        self.assertFalse(hasattr(back, "future_field"))

    def test_from_json_missing_fields_are_none(self):
        back = m.Sample.from_json({"run_id": "r", "cell_id": "c"})
        self.assertEqual(back.run_id, "r")
        self.assertIsNone(back.decode_tps)
        self.assertIsNone(back.engagement_json)

    def test_enum_constant_sets(self):
        self.assertEqual(set(m.CACHE_STATES), {"cold", "partial", "warm", "unknown"})
        self.assertEqual(set(m.VERDICTS), {"valid", "invalid", "not-run", "stop"})
        self.assertEqual(set(m.PURPOSES),
                         {"baseline", "candidate", "quality", "resource", "exploratory",
                          "screen"})


if __name__ == "__main__":
    unittest.main()
