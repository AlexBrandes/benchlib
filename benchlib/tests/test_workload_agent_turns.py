"""Offline tests for the agent-turns workload (integrator-owned).

Covers: transcript_jsonl fail-closed requirement, dry-run plan (nothing
written), full run into a real tmp BenchStore (verdict, cold salted
messages, incremental warm cells with suffix slack receipts), and the
manifest/receipt artifacts. All corpus artifacts live under a BENCHLIB_RUNTIME
tmp root; no network, no ports, no backends.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchlib.core.store import open_store
from benchlib.tests.test_workload_ladder import FakeTarget, _mk_args
from benchlib.workloads import agent_turns


def _mk_jsonl(tmp: Path) -> str:
    """A small but real-shaped session JSONL (user/assistant/tool events)."""
    lines = []
    for i in range(6):
        lines.append(json.dumps({
            "type": "user/message",
            "data": {"content": [{"text": f"Fix bug {i}: the widget "
                                  "overflows on narrow viewports."}]},
        }))
        lines.append(json.dumps({
            "type": "assistant/message",
            "data": {"message": {"content": [
                {"type": "tool-call", "toolName": "read_file",
                 "args": {"path": f"src/w{i}.py"}},
            ]}},
        }))
        lines.append(json.dumps({
            "type": "tool/result",
            "data": {"message": {"content": [{"content": [
                {"text": f"def handler_{i}(req): return ok"}]}]}},
        }))
        lines.append(json.dumps({
            "type": "assistant/message",
            "data": {"message": {"content": [{"text": f"Patched w{i}."}]}},
        }))
    p = tmp / "session.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def _register_coding(tmp: Path):
    """Build a default coding-tier corpus into the env runtime root
    (manifest + fixture files), mirroring the production layout."""
    from benchlib.corpus.builder import build_corpus, CorpusEntry
    fixtures = []
    for i in range(2):
        p = tmp / f"coding-{i}.txt"
        p.write_text(("Tool trace %i: parse, patch, verify, repeat. " % i)
                     * 40, encoding="utf-8")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        fixtures.append((CorpusEntry(fixture_id=f"coding-{i}", sha256=sha,
                                     token_count=1024,
                                     tokenizer_class="heuristic",
                                     source_path=str(p), source_sha256=sha,
                                     tier="coding", bucket_json="1024"),
                        p.read_bytes()))
    build_corpus("default", fixtures, tier="coding", version=1,
                 runtime_dir=tmp)


class Base(unittest.TestCase):
    """Shared env/store/corpus setup for agent-turns tests."""

    def setUp(self):
        self.td = TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.tmp = Path(self.td.name)
        self.rt = self.tmp / "runtime"
        self.rt.mkdir()
        self.env = mock.patch.dict(os.environ,
                                   {"BENCHLIB_RUNTIME": str(self.rt)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.jsonl = _mk_jsonl(self.tmp)
        _register_coding(self.rt)

    def mk_store(self):
        return open_store(self.tmp / "bench.sqlite")

    def mk_args(self, **over):
        over.setdefault("transcript_jsonl", self.jsonl)
        return _mk_args(corpus_id="default", contexts=["512"], **over)


class TestAgentTurnsDryRun(Base):

    def test_requires_transcript_jsonl(self):
        args = _mk_args(corpus_id="default", contexts=["512"],
                        transcript_jsonl=None, dry_run=True)
        with self.assertRaises(ValueError) as ctx:
            agent_turns.run("agent-turns", FakeTarget(), None, args)
        self.assertIn("transcript_jsonl", str(ctx.exception))

    def test_missing_jsonl_fails_closed(self):
        store = self.mk_store()
        args = self.mk_args(transcript_jsonl=str(self.tmp / "nope.jsonl"))
        with self.assertRaises(ValueError) as ctx:
            agent_turns.run("agent-turns", FakeTarget(), store, args)
        self.assertIn("not found", str(ctx.exception))

    def test_dry_run_plan_and_corpus_id(self):
        with unittest.mock.patch("sys.stdout") as sink:
            run = agent_turns.run("agent-turns", FakeTarget(), None,
                                     self.mk_args(dry_run=True))
        blob = "".join(c[0][0] for c in sink.write.call_args_list)
        doc = json.loads(blob)
        self.assertTrue(run.run_id.startswith("agent-turns."))
        self.assertEqual(doc["dry_run"], True)
        self.assertEqual(doc["workload"], "agent-turns")
        self.assertTrue(doc["transcript_corpus"].startswith("transcript-"))
        self.assertEqual(doc["contexts"], ["512"])
        self.assertEqual(sorted({c["cache_state"]
                                 for c in doc["cells"]}),
                         ["cold", "warm"])
        self.assertEqual(doc["incremental_tokens"], 111)
        # corpus artifacts landed in the env-scoped runtime root only
        self.assertTrue((self.rt / "corpus").exists())
        self.assertFalse((self.tmp / "bench.sqlite").exists())


class TestAgentTurnsFullRun(Base):

    def _run_full(self):
        store = self.mk_store()
        out = self.tmp / "out"
        args = self.mk_args(out_dir=str(out), store=store)
        fake = FakeTarget()
        run = agent_turns.run("agent-turns", fake, store, args)
        return run, fake, store, out

    def test_valid_run_into_store(self):
        run, fake, store, out = self._run_full()
        rows = store.query_runs()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["run_id"], run.run_id)
        self.assertEqual(row["verdict"], "valid")
        self.assertEqual(row["workload_json"]["workload_class"],
                         "agent-turns")
        self.assertEqual(row["workload_json"]["corpus_id"],
                         run.workload.corpus_id)
        cells = store.query_cells(run.run_id)
        self.assertTrue(cells)
        for c in cells:
            self.assertEqual(c["verdict"], "valid")
        self.assertGreaterEqual(fake.counts["clear"], 1)

    def test_cold_messages_salt_and_boundary(self):
        run, fake, store, _ = self._run_full()
        cells = store.query_cells(run.run_id)
        cold = [c for c in cells if c["cache_state"] == "cold"]
        self.assertTrue(cold)
        cj = cold[0]["cell_json"]
        msgs = cj["messages"]
        self.assertTrue(isinstance(msgs, list) and msgs)
        self.assertIn("[benchlib-nonce:", msgs[0]["content"])
        self.assertTrue(cj["receipts"]["clear"]["cleared"])

    def test_warm_incremental_receipts(self):
        run, fake, store, _ = self._run_full()
        cells = store.query_cells(run.run_id)
        warm = [c for c in cells if c["cache_state"] == "warm"]
        self.assertTrue(warm)
        w = warm[0]
        cj = w["cell_json"]
        self.assertEqual(cj["gates"]["cache_state"], "warm")
        self.assertGreaterEqual(cj["gates"]["slack"], 1)
        self.assertTrue(cj["receipts"]["seed"]["seeded"])
        msgs = cj["messages"]
        last = msgs[-1]
        self.assertEqual(last["role"], "user")
        self.assertTrue(last["content"].startswith("[tool result]"))
        self.assertEqual(cj["incremental_tokens"], 111)

    def test_receipt_records_incremental_tokens(self):
        run, _, store, out = self._run_full()
        receipt = json.loads((out / run.run_id / "receipt.json").read_text())
        self.assertEqual(receipt.get("incremental_tokens"), 111)
        self.assertIn("summary", receipt)
        self.assertTrue((out / run.run_id / "manifest.json").exists())
        self.assertTrue(run.manifest_sha256)

    def test_missing_corpus_manifest_fails_closed(self):
        (self.rt / "corpus" / "default" / "manifest.json").unlink()
        store = self.mk_store()
        args = self.mk_args(out_dir=str(self.tmp / "o2"), store=store)
        with self.assertRaises(ValueError) as ctx:
            agent_turns.run("agent-turns", FakeTarget(), store, args)
        self.assertIn("default", str(ctx.exception))

    def test_suffix_requires_coding_tier(self):
        from benchlib.corpus.builder import build_corpus, CorpusEntry
        p = self.rt / "docqa-src.txt"
        p.write_text("docqa body " * 200, encoding="utf-8")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        build_corpus("default",
                     [(CorpusEntry(fixture_id="docqa-1", sha256=sha,
                                   token_count=1024,
                                   tokenizer_class="heuristic",
                                   source_path=str(p), source_sha256=sha,
                                   tier="docqa", bucket_json="1024"),
                      p.read_bytes())],
                     tier="docqa", version=1, runtime_dir=self.rt)
        store = self.mk_store()
        args = self.mk_args(out_dir=str(self.tmp / "o3"), store=store)
        with self.assertRaises(ValueError) as ctx:
            agent_turns.run("agent-turns", FakeTarget(), store, args)
        self.assertIn("coding", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
