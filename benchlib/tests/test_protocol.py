"""Offline unit tests for benchlib.core.protocol (plans + gates + finalize)."""
import unittest

from benchlib.core import protocol
from benchlib.core.contention import ContentionReceipt


class _S:
    """attribute-shaped sample (gates must work on dicts AND objects)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class TestWorkloadClasses(unittest.TestCase):
    def test_registry_has_all_classes(self):
        self.assertEqual(
            sorted(protocol.WORKLOAD_CLASSES),
            sorted(["agent-turns", "compaction", "concurrency",
                    "correctness", "ladder", "mixed", "sparkdash",
                    "quality-gate", "quality-trial", "spec-decode",
                    "vision"]))

    def test_every_class_carries_full_manifest(self):
        for cid, cls in protocol.WORKLOAD_CLASSES.items():
            with self.subTest(cid):
                self.assertTrue(cls.version)
                self.assertTrue(cls.phases)
                self.assertIn(cls.warmups, (0, 1))   # 0 = staged escalation
                self.assertTrue(cls.cache_states)
                self.assertTrue(cls.version)
                self.assertTrue(cls.slos)
                self.assertTrue(cls.gates)
                self.assertIsNotNone(cls.decision_margin)
                self.assertTrue(cls.stop_rules)
                self.assertTrue(
                    set(cls.warmup_cache_states or ()) <= set(cls.cache_states))

    def test_ladder_manifest_details(self):
        cls = protocol.WORKLOAD_CLASSES["ladder"]
        self.assertEqual(cls.version, "3")
        self.assertEqual(cls.warmup_cache_states, ["cold"])
        self.assertEqual(cls.pairing, "ABBA")
        self.assertEqual(cls.cache_states, ["cold", "warm"])
        self.assertEqual(cls.context_buckets,
                         ["4k", "16k", "32k", "64k"])
        self.assertTrue(cls.gates["cache_boundary"])
        self.assertTrue(cls.gates["engagement"])


class TestPlanCells(unittest.TestCase):
    def test_determinism_same_seed(self):
        p1 = protocol.plan_cells("ladder", ["A", "B"], ["cold"], ["8k"], 4, 1234)
        p2 = protocol.plan_cells("ladder", ["A", "B"], ["cold"], ["8k"], 4, 1234)
        self.assertEqual([c.cell_id for c in p1], [c.cell_id for c in p2])

    def test_warmup_first_and_excluded_from_reps(self):
        plans = protocol.plan_cells("ladder", ["A", "B"], ["cold", "warm"],
                                    ["8k"], 4, 7)
        # ladder warmups are cold-only (manifest warmup_cache_states):
        # first two cells are the per-arm cold warmups
        self.assertTrue(all(p.is_warmup for p in plans[:2]))
        measured = [p for p in plans if not p.is_warmup]
        warmups = [p for p in plans if p.is_warmup]
        self.assertEqual(len(warmups), 2)          # 2 arms x cold only
        self.assertEqual(len(measured), 16)        # 2 arms x 2 states x 4 reps
        for arm in ("A", "B"):
            for state in ("cold", "warm"):
                n = sum(1 for p in measured
                        if p.arm == arm and p.cache_state == state)
                self.assertEqual(n, 4)

    def test_warmups_default_to_every_state(self):
        plans = protocol.plan_cells(
            "agent-turns", ["A", "B"], ["cold", "warm"], ["8k"], 4, 7)
        warmups = [p for p in plans if p.is_warmup]
        self.assertEqual(len(warmups), 4)          # 2 arms x 2 states

    def test_abba_order_present(self):
        # 2-arm ABBA: every pair of rounds is ABBA or BAAB (mirror-balanced)
        plans = protocol.plan_cells("ladder", ["A", "B"], ["cold"], ["8k"],
                                    4, 99)
        sched = [p.arm for p in plans if not p.is_warmup]
        self.assertEqual(len(sched), 8)
        for i in range(0, 8, 2):
            pair = sched[i:i + 2]
            self.assertEqual(sorted(pair), ["A", "B"])
        pattern = sched[0:4]
        self.assertTrue(pattern in (["A", "B", "B", "A"], ["B", "A", "A", "B"]))

    def test_min_reps_enforced(self):
        with self.assertRaises(ValueError):
            protocol.plan_cells("ladder", ["A", "B"], ["cold"], ["8k"], 3, 1)

    def test_pairing_none_single_arm_ok(self):
        plans = protocol.plan_cells("quality-gate", ["candidate"], ["unknown"],
                                    ["4k"], 4, 5)
        self.assertTrue(all(p.arm == "candidate" for p in plans))


class TestPurposeAwareReps(unittest.TestCase):
    """Purpose-aware repetition minima (METHODOLOGY §2 rules 4/6)."""

    def test_confirm_purposes_keep_their_class_minimum(self):
        # Every class keeps its OWN minimum — nothing is forced to 4 — and a
        # confirm-grade purpose may not plan below it.
        for cid, cls in protocol.WORKLOAD_CLASSES.items():
            for purpose in ("baseline", "candidate"):
                with self.subTest(cid=cid, purpose=purpose):
                    policy = protocol.reps_policy(cid, purpose)
                    self.assertEqual(policy["min_reps_per_arm"],
                                     cls.min_reps_per_arm)
                    self.assertEqual(policy["class_min_reps_per_arm"],
                                     cls.min_reps_per_arm)
                    self.assertTrue(policy["promotable"])
                    self.assertFalse(policy["screen"])
                    protocol.validate_reps(cid, cls.min_reps_per_arm, purpose)
                    if cls.min_reps_per_arm > 1:
                        with self.assertRaises(ValueError):
                            protocol.plan_cells(
                                cid, ["A", "B"], cls.cache_states[:1], ["8k"],
                                cls.min_reps_per_arm - 1, 1, purpose=purpose)

    def test_minima_are_per_class(self):
        mins = {cid: cls.min_reps_per_arm
                for cid, cls in protocol.WORKLOAD_CLASSES.items()}
        self.assertEqual(mins["ladder"], 4)
        self.assertEqual(mins["mixed"], 3)
        self.assertEqual(mins["correctness"], 1)
        self.assertEqual(mins["sparkdash"], 1)

    def test_screen_purposes_may_plan_fewer_reps(self):
        for purpose in protocol.SCREEN_PURPOSES:
            for reps in (1, 2):
                with self.subTest(purpose=purpose, reps=reps):
                    plans = protocol.plan_cells(
                        "ladder", ["A", "B"], ["cold"], ["8k"], reps, 7,
                        purpose=purpose)
                    measured = [p for p in plans if not p.is_warmup]
                    self.assertEqual(len(measured), 2 * reps)   # both arms
                    for arm in ("A", "B"):
                        self.assertEqual(sum(1 for p in measured
                                             if p.arm == arm), reps)
                    policy = protocol.reps_policy("ladder", purpose)
                    self.assertEqual(policy["min_reps_per_arm"],
                                     protocol.SCREEN_MIN_REPS)
                    self.assertTrue(policy["screen"])
                    # thin lanes rank candidates; they never back a promotion
                    self.assertFalse(policy["promotable"])

    def test_screen_reps_do_not_change_pairing_or_warmups(self):
        # Same seed ⇒ the thin plan is the head of the full plan: purpose
        # changes the minimum only, never warmups or the order schedule.
        thin = protocol.plan_cells("ladder", ["A", "B"], ["cold", "warm"],
                                   ["8k"], 2, 7, purpose="screen")
        full = protocol.plan_cells("ladder", ["A", "B"], ["cold", "warm"],
                                   ["8k"], 4, 7, purpose="baseline")

        def shape(plans):
            return [(p.arm, p.cache_state, p.context_bucket, p.rep_index,
                     p.is_warmup) for p in plans]

        def schedule(plans):
            # measured arm order per (cache state, bucket) group
            out: dict = {}
            for p in plans:
                if not p.is_warmup:
                    out.setdefault((p.cache_state, p.context_bucket), []).append(
                        (p.arm, p.rep_index))
            return out

        self.assertEqual([c for c in shape(thin) if c[4]],
                         [c for c in shape(full) if c[4]])
        thin_s, full_s = schedule(thin), schedule(full)
        self.assertEqual(sorted(thin_s), sorted(full_s))
        for key, slots in thin_s.items():
            self.assertEqual(slots, full_s[key][:len(slots)], key)

    def test_reps_inferential_follows_the_class_minimum(self):
        self.assertFalse(protocol.reps_inferential("ladder", 3))
        self.assertTrue(protocol.reps_inferential("ladder", 4))
        self.assertTrue(protocol.reps_inferential("mixed", 3))
        self.assertFalse(protocol.reps_inferential("mixed", 2))
        self.assertTrue(protocol.reps_inferential("correctness", 1))
        # unregistered class ids owe the standard ladder minimum, never less
        self.assertEqual(protocol.class_min_reps("legacy-thing"),
                         protocol.DEFAULT_MIN_REPS)
        self.assertFalse(protocol.reps_inferential("legacy-thing", 3))
        self.assertTrue(protocol.reps_inferential("legacy-thing", 4))
        self.assertFalse(protocol.reps_inferential("ladder", None))

    def test_zero_and_negative_reps_stay_rejected(self):
        for purpose in protocol.PURPOSES:
            for reps in (0, -3):
                with self.subTest(purpose=purpose, reps=reps):
                    with self.assertRaises(ValueError):
                        protocol.plan_cells("ladder", ["A", "B"], ["cold"],
                                            ["8k"], reps, 1, purpose=purpose)
                    with self.assertRaises(ValueError):
                        protocol.validate_reps("ladder", reps, purpose)

    def test_non_integer_reps_rejected(self):
        with self.assertRaises(ValueError):
            protocol.validate_reps("ladder", "lots", "screen")

    def test_unknown_purpose_fails_closed(self):
        # A misspelt purpose would pick a different minimum and mislabel the
        # pre-registration manifest, so it never silently resolves.
        with self.assertRaisesRegex(ValueError, "scrren"):
            protocol.plan_cells("ladder", ["A", "B"], ["cold"], ["8k"], 1,
                                1, purpose="scrren")
        self.assertEqual(protocol.normalize_purpose(None), "baseline")
        self.assertTrue(protocol.is_screen_purpose("exploratory"))
        self.assertFalse(protocol.is_screen_purpose("candidate"))


class TestGateCacheBoundary(unittest.TestCase):
    def test_cold_boundary(self):
        ok, _ = protocol.gate_cache_boundary({"cached_tokens": 0, "prompt_tokens": 100}, "cold")
        ok, r = protocol.gate_cache_boundary({"cached_tokens": 1, "prompt_tokens": 100}, "cold")
        self.assertFalse(ok)
        self.assertIn("cold", r)

    def test_warm_boundary_and_slack(self):
        ok, _ = protocol.gate_cache_boundary(
            _S(cached_tokens=99, prompt_tokens=100), "warm")
        self.assertTrue(ok)                       # >= prompt-1
        ok, _ = protocol.gate_cache_boundary(
            _S(cached_tokens=98, prompt_tokens=100), "warm")
        self.assertFalse(ok)
        ok, r = protocol.gate_cache_boundary(
            _S(cached_tokens=98, prompt_tokens=100), "warm", cache_state_slack=1)
        self.assertTrue(ok)
        self.assertIn("slack", r)                 # slack used => RECORDED
        ok, r = protocol.gate_cache_boundary(
            _S(cached_tokens=0, prompt_tokens=100), "warm",
            cache_state_slack=200)
        self.assertFalse(ok)
        self.assertIn("no prefix reuse", r)

    def test_warm_reuse_unreachable_within_slack_only(self):
        self.assertTrue(protocol.warm_reuse_unreachable(
            _S(cached_tokens=0, prompt_tokens=3309), cache_state_slack=3360))
        self.assertFalse(protocol.warm_reuse_unreachable(
            _S(cached_tokens=0, prompt_tokens=3362), cache_state_slack=3360))
        self.assertFalse(protocol.warm_reuse_unreachable(
            _S(cached_tokens=0, prompt_tokens=100)))          # no slack
        self.assertFalse(protocol.warm_reuse_unreachable(
            _S(cached_tokens=1, prompt_tokens=100), cache_state_slack=200))

    def test_partial_strict_between(self):
        ok, _ = protocol.gate_cache_boundary({"cached_tokens": 50, "prompt_tokens": 100}, "partial")
        self.assertTrue(ok)
        for bad in (0, 100, 101):
            ok, _ = protocol.gate_cache_boundary({"cached_tokens": bad, "prompt_tokens": 100}, "partial")
            self.assertFalse(ok, f"cached={bad} must fail partial")

    def test_unknown_state_and_missing_data_fail_closed(self):
        ok, _ = protocol.gate_cache_boundary({"cached_tokens": 0, "prompt_tokens": 100}, "unknown")
        self.assertFalse(ok)
        ok, _ = protocol.gate_cache_boundary({}, "cold")
        self.assertFalse(ok)


class TestGateEngagement(unittest.TestCase):
    def test_all_keys_present_and_matching(self):
        s = _S(engagement_json={"thinking": True, "tool_calls": 2})
        ok, _ = protocol.gate_engagement(s, {"thinking": True, "tool_calls": 2})
        self.assertTrue(ok)

    def test_missing_key_fails(self):
        s = _S(engagement_json={"thinking": True})
        ok, r = protocol.gate_engagement(s, {"thinking": True, "tool_calls": 2})
        self.assertFalse(ok)
        self.assertIn("tool_calls", r)

    def test_mismatch_fails_and_json_string_parsed(self):
        s = _S(engagement_json='{"thinking": false}')
        ok, _ = protocol.gate_engagement(s, {"thinking": True})
        self.assertFalse(ok)

    def test_no_engagement_fails(self):
        ok, _ = protocol.gate_engagement(_S(), {"thinking": True})
        self.assertFalse(ok)


class TestGateContention(unittest.TestCase):
    def test_peer_present_fails(self):
        r = ContentionReceipt(peer_processes=["mtplx-serve:999"], quiet=False)
        ok, msg = protocol.gate_contention(r, "ladder")
        self.assertFalse(ok)
        self.assertIn("999", msg)

    def test_quiet_passes(self):
        r = ContentionReceipt(peer_processes=[], quiet=True)
        self.assertTrue(protocol.gate_contention(r, "ladder")[0])

    def test_missing_receipt_fails(self):
        ok, _ = protocol.gate_contention(None, "ladder")
        self.assertFalse(ok)

    def test_class_without_gate_passes(self):
        ok, _ = protocol.gate_contention(None, {"id": "x", "gates": {"contention": False}})
        self.assertTrue(ok)


class TestGateCorrectness(unittest.TestCase):
    def test_reference_match(self):
        s = _S(output_sha256="ab" * 32)
        self.assertTrue(protocol.gate_correctness(s, reference_sha256="ab" * 32)[0])
        self.assertFalse(protocol.gate_correctness(s, reference_sha256="cd" * 32)[0])

    def test_agreement_ratio(self):
        ok, _ = protocol.gate_correctness(_S(), agreement={"value": 0.98, "min": 0.95})
        self.assertTrue(ok)
        ok, _ = protocol.gate_correctness(_S(), agreement={"value": 0.90, "min": 0.95})
        self.assertFalse(ok)

    def test_no_evidence_fails(self):
        ok, r = protocol.gate_correctness(_S())
        self.assertFalse(ok)
        self.assertIn("no correctness evidence", r)


class TestGateMemory(unittest.TestCase):
    def test_run_skip_and_unpriced(self):
        self.assertEqual(protocol.gate_memory(None, 40.0, 30.0), "run")
        self.assertEqual(protocol.gate_memory(None, 20.0, 30.0), "skip")
        self.assertEqual(protocol.gate_memory(None, None, 30.0), "skip")


class TestFinalize(unittest.TestCase):
    def _cells(self, *pairs):
        return [_S(is_warmup=w, verdict=v) for w, v in pairs]

    def test_valid(self):
        run = _S(verdict=None)
        cells = self._cells((True, "ok"), (False, "valid"), (False, "valid"))
        self.assertEqual(protocol.finalize(run, cells), "valid")

    def test_zero_measured_is_not_run(self):
        run = _S(verdict=None)
        self.assertEqual(protocol.finalize(run, self._cells((True, "valid"))), "not-run")
        self.assertEqual(protocol.finalize(run, []), "not-run")

    def test_invalid_iff_measured_invalid(self):
        run = _S(verdict=None)
        cells = self._cells((True, "invalid"), (False, "valid"), (False, "invalid"))
        self.assertEqual(protocol.finalize(run, cells), "invalid")

    def test_stop_receipt_surfaces(self):
        run = _S(verdict="stop")
        cells = self._cells((False, "valid"))
        self.assertEqual(protocol.finalize(run, cells), "stop")

class TestHouseProfiles(unittest.TestCase):
    class _NS:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def test_standard_is_house_default(self):
        from benchlib.core.profile import (
            STANDARD_LADDER, DEFAULT_OUTPUT_TARGET, PROFILES, resolve_profile)
        self.assertEqual(STANDARD_LADDER, ["4k", "16k", "32k", "64k"])
        self.assertEqual(DEFAULT_OUTPUT_TARGET, 512)
        plan = resolve_profile(self._NS())
        self.assertEqual(plan.name, "standard")
        self.assertEqual(plan.buckets, STANDARD_LADDER)
        self.assertEqual(plan.output_target, 512)
        self.assertFalse(plan.overridden)
        self.assertIn("128k", PROFILES["extended"].buckets)

    def test_extended_profile_adds_128k(self):
        from benchlib.core.profile import resolve_profile
        plan = resolve_profile(self._NS(profile="extended"))
        self.assertEqual(plan.name, "extended")
        self.assertEqual(plan.buckets, ["4k", "16k", "32k", "64k", "128k"])

    def test_explicit_contexts_is_override(self):
        from benchlib.core.profile import resolve_profile
        plan = resolve_profile(self._NS(contexts="512,32k"))
        self.assertEqual(plan.name, "override")
        self.assertEqual(plan.buckets, ["512", "32k"])
        self.assertTrue(plan.overridden)

    def test_unknown_profile_fails_closed(self):
        from benchlib.core.profile import resolve_profile
        with self.assertRaises(ValueError):
            resolve_profile(self._NS(profile="quick"))

    def test_compaction_keeps_class_buckets(self):
        from benchlib.core.profile import resolve_profile
        cls = protocol.WORKLOAD_CLASSES["compaction"]
        self.assertTrue(cls.profile_fixed_buckets)
        plan = resolve_profile(self._NS(profile="extended"), cls)
        self.assertEqual(plan.buckets, ["47k"])
        self.assertEqual(plan.output_target, 512)


if __name__ == "__main__":
    unittest.main()
