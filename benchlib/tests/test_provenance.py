"""Tests for benchlib.core.provenance — manifest envelope + completeness."""

import json
import tempfile
import unittest
from pathlib import Path

from benchlib.core import model as m
from benchlib.core import provenance as prov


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
        notes=["paired ABBA"],
    )

def complete_run_dict() -> dict:
    run = full_run()
    run.host.os_build = "25.5.0"
    run.engine.timing_source = "mtplx-stats"
    run.workload.cache_state = "cold"
    return run.to_json()


class ShaHelpersTest(unittest.TestCase):
    def test_sha256_known_vectors(self):
        self.assertEqual(
            prov.sha256_text("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertEqual(prov.sha256_bytes(b""),
                         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b"
                         "7852b855")

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "blob"
            p.write_bytes(b"abc")
            self.assertEqual(prov.sha256_file(p), prov.sha256_text("abc"))

    def test_canonical_json_stable_across_key_order(self):
        a = prov.sha256_json({"x": 1, "y": [1, 2]})
        b = prov.sha256_json({"y": [1, 2], "x": 1})
        self.assertEqual(a, b)
        self.assertEqual(prov.canonical_json({"b": 1, "a": 2}), '{"a":2,"b":1}')


class ManifestTest(unittest.TestCase):
    def test_build_manifest_binds_hash_and_plan(self):
        run = full_run()
        manifest = prov.build_manifest(
            run, arms=["A", "B"],
            cells=[{"cell_id": "c1", "cache_state": "cold"}],
            order_seed=1234, reps=4, slos={"ttft_ms_512": 200})
        self.assertEqual(manifest["schema_id"], "benchlib.manifest.v2")
        self.assertEqual(manifest["run_id"], "run-001")
        self.assertEqual(manifest["arms"], ["A", "B"])
        self.assertEqual(manifest["reps"], 4)
        self.assertEqual(manifest["order_seed"], 1234)  # inherited from workload.seed
        self.assertEqual(manifest["sha256"], prov.manifest_hash(manifest))

    def test_manifest_records_the_repetition_policy(self):
        # Honest pre-registration (§2 rule 1): the manifest states why the
        # planned reps were allowed, so a thin screen lane can never be read
        # back later as a confirm run.
        from benchlib.core import protocol
        policy = protocol.reps_policy("ladder", "screen")
        manifest = prov.build_manifest(full_run(), arms=["A"], reps=1,
                                       reps_policy=policy)
        self.assertEqual(manifest["reps"], 1)
        self.assertEqual(manifest["reps_policy"]["purpose"], "screen")
        self.assertTrue(manifest["reps_policy"]["screen"])
        self.assertFalse(manifest["reps_policy"]["promotable"])
        self.assertEqual(manifest["sha256"], prov.manifest_hash(manifest))
        tampered = dict(manifest)
        tampered["reps_policy"] = dict(policy, purpose="baseline",
                                       screen=False, promotable=True)
        self.assertNotEqual(tampered["sha256"], prov.manifest_hash(tampered))
        # runs planned without a policy keep the previous envelope shape
        self.assertNotIn("reps_policy",
                         prov.build_manifest(full_run(), arms=["A"]))

    def test_manifest_hash_deterministic_and_sensitive(self):
        run = full_run()
        m1 = prov.build_manifest(run, arms=["A"])
        m2 = prov.build_manifest(run, arms=["A"])
        self.assertEqual(m1["sha256"], m2["sha256"])
        m3 = prov.build_manifest(run, arms=["B"])
        self.assertNotEqual(m1["sha256"], m3["sha256"])

    def test_tamper_detected(self):
        manifest = prov.build_manifest(full_run(), arms=["A"])
        manifest["reps"] = 99  # post-registration tampering
        self.assertNotEqual(manifest["sha256"], prov.manifest_hash(manifest))

    def test_write_manifest_immutable(self):
        manifest = prov.build_manifest(full_run())
        with tempfile.TemporaryDirectory() as td:
            path = prov.write_manifest(manifest, td)
            self.assertTrue(prov.verify_manifest(path))
            with self.assertRaises(FileExistsError):
                prov.write_manifest(manifest, td)
            # tampered manifest refused at write time
            bad = dict(manifest)
            bad["reps"] = 42
            with self.assertRaises(ValueError):
                prov.write_manifest(bad, Path(td) / "other")

    def test_manifest_carries_no_secrets(self):
        # envelope keys must never include secret-ish fields (lease TOKENS
        # and API keys are not part of the identity dataclasses by design)
        manifest = prov.build_manifest(full_run())

        def keys(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    yield k
                    yield from keys(v)
            elif isinstance(obj, list):
                for v in obj:
                    yield from keys(v)

        secret_keys = {"token", "lease_token", "api_key", "apikey", "secret"}
        for key in keys(manifest):
            self.assertNotIn(key.lower(), secret_keys)

class ValidateProvenanceTest(unittest.TestCase):
    def test_complete_run(self):
        completeness, missing = prov.validate_provenance(complete_run_dict())
        self.assertEqual(completeness, "complete")
        self.assertEqual(missing, [])

    def test_partial_run_reports_exact_missing_fields(self):
        data = complete_run_dict()
        del data["model"]["sha256"]
        data["engine"]["revision"] = None
        data["manifest_sha256"] = "   "  # blank string counts as absent
        completeness, missing = prov.validate_provenance(data)
        self.assertEqual(completeness, "partial")
        self.assertEqual(missing, ["manifest_sha256", "model.sha256",
                                   "engine.revision"])

    def test_empty_run_is_unknown(self):
        completeness, missing = prov.validate_provenance({})
        self.assertEqual(completeness, "unknown")
        self.assertEqual(missing, list(prov.REQUIRED_PROVENANCE))

    def test_gateway_fields_optional(self):
        data = complete_run_dict()
        data["gateway"] = None  # direct-engine run: still complete
        completeness, missing = prov.validate_provenance(data)
        self.assertEqual((completeness, missing), ("complete", []))

    def test_mixed_cache_provenance_from_bound_manifest(self):
        run = full_run()
        run.workload.cache_state = None
        with tempfile.TemporaryDirectory() as directory:
            run.dir_path = directory
            manifest = prov.build_manifest(run, cells=[
                {"cell_id": "cold", "cache_state": "cold"},
                {"cell_id": "warm", "cache_state": "warm"},
            ])
            run.manifest_sha256 = manifest["sha256"]
            self.assertIn("workload.cache_state",
                          prov.validate_provenance(run.to_json())[1])
            prov.write_manifest(manifest, directory)
            self.assertEqual(prov.validate_provenance(run.to_json()),
                             ("complete", []))

    def test_cache_manifest_evidence_fails_closed(self):
        for fault in ("tampered", "foreign-run", "foreign-workload",
                      "missing-state", "unknown-state", "empty-plan"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                run = full_run()
                run.workload.cache_state = None
                run.dir_path = directory
                manifest = prov.build_manifest(run, cells=[
                    {"cell_id": "cold", "cache_state": "cold"},
                    {"cell_id": "warm", "cache_state": "warm"},
                ])
                if fault == "foreign-run":
                    manifest["run_id"] = "other-run"
                elif fault == "foreign-workload":
                    manifest["workload"]["corpus_sha256"] = "other-corpus"
                elif fault == "missing-state":
                    del manifest["cells"][1]["cache_state"]
                elif fault == "unknown-state":
                    manifest["cells"][1]["cache_state"] = "unknown"
                elif fault == "empty-plan":
                    manifest["cells"] = []
                manifest["sha256"] = prov.manifest_hash(manifest)
                run.manifest_sha256 = manifest["sha256"]
                if fault == "tampered":
                    manifest["cells"][1]["cache_state"] = "partial"
                Path(directory, "manifest.json").write_text(json.dumps(manifest))
                completeness, missing = prov.validate_provenance(run.to_json())
                self.assertEqual(completeness, "partial")
                self.assertIn("workload.cache_state", missing)

    def test_store_row_aliases(self):
        row = {
            "run_id": "r", "created_utc": "t", "purpose": "baseline",
            "manifest_sha256": "h",
            "host_json": json.dumps({"host_id": "host-a", "platform": "mac",
                                     "gpu": "M1 Ultra", "memory_gb": 128,
                                     "os_build": "25.5.0"}),
            "model_json": json.dumps({"requested_id": "q", "resolved_id": "/q",
                                      "sha256": "ab"}),
            "engine_json": "{}",  # empty placeholder = absent, not present
            "gateway_json": "{}",
            "workload_json": json.dumps({"workload_class": "ladder",
                                         "workload_version": "2",
                                         "corpus_id": "c", "corpus_sha256": "s",
                                         "cache_state": "cold"}),
        }
        completeness, missing = prov.validate_provenance(row)
        self.assertEqual(completeness, "partial")
        self.assertIn("engine.name", missing)
        self.assertNotIn("host.host_id", missing)


if __name__ == "__main__":
    unittest.main()
