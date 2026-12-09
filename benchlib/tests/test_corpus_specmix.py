"""Offline tests for benchlib.corpus.specmix (content-kind request corpus)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchlib.corpus import specmix
from benchlib.corpus.builder import load_manifest


def _msg(role, content, **extra):
    return {"type": "message", "message": {"role": role, "content": content,
                                           **extra}}


PROVIDER = "local-gateway"


def _assistant(content, provider=PROVIDER):
    return _msg("assistant", content, provider=provider, model="m")


FILE_BODY = "def handler(event):\n    return event['body']\n" * 200


def write_session(path: Path, *, secret=False):
    """A small agent session: task, a read, a code edit with reasoning, a
    grep, and a final prose answer — every assistant turn gateway-served."""
    read_path = "/Users/jdoe/.ssh/id_rsa" if secret else "/Users/jdoe/repo/app.py"
    events = [
        {"type": "session", "id": "s"},
        _msg("user", [{"type": "text", "text":
                       "Fix the handler in app.py so it returns JSON."}]),
        _assistant([{"type": "thinking", "thinking": "x" * 10},
                    {"type": "toolCall", "id": "c1", "name": "read",
                     "arguments": {"path": read_path}}]),
        _msg("toolResult", [{"type": "text", "text": FILE_BODY}],
             toolCallId="c1", toolName="read"),
        _assistant([{"type": "toolCall", "id": "c0", "name": "read",
                     "arguments": {"path": "/Users/jdoe/repo/util.py"}}]),
        _msg("toolResult", [{"type": "text", "text": FILE_BODY}],
             toolCallId="c0", toolName="read"),
        _assistant([{"type": "thinking", "thinking":
                     "The handler returns raw text; wrap it in json.dumps. " * 20},
                    {"type": "toolCall", "id": "c2", "name": "edit",
                     "arguments": {"path": "app.py",
                                   "input": "- return x\n+ return json.dumps(x)"}}]),
        _msg("toolResult", [{"type": "text", "text": "ok"}],
             toolCallId="c2", toolName="edit"),
        _assistant([{"type": "toolCall", "id": "c3", "name": "grep",
                     "arguments": {"pattern": "handler", "path": "."}}]),
        _msg("toolResult", [{"type": "text", "text": "app.py:1:def handler"}],
             toolCallId="c3", toolName="grep"),
        _assistant([{"type": "text", "text":
                     "The handler now serializes its result with json.dumps; "
                     "callers receive a JSON string. " * 6}]),
        _assistant([{"type": "text", "text": "not gateway " * 50}],
                   provider="openai-codex"),
    ]
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


class SanitizeTest(unittest.TestCase):
    def test_redacts_secrets_and_identity_keeps_ordinary_content(self):
        cases = {
            "key=sk-proj-AbC123dEf456GhI789jKl012MnO345pQr": "<REDACTED_KEY>",
            "Authorization: Bearer abcdef0123456789abcdef": "<REDACTED",
            "x-gateway-exclusive-token: 3f2a9c1e-77ab-4c1d-9e2f-0a1b2c3d4e5f":
                "<REDACTED>",
            "mail jane.doe@acme-corp.example": "user@example.com",
            "ssh deploy@172.16.4.20": "user@10.0.",
            "cat /Users/jdoe/notes.md": "/home/user/notes.md",
            "cat /home/jdoe/.ssh/config": "/home/user/.ssh/config",
            "standalone Zx9Qp2Lm7Vt4Rb8Nc1Hd6Kf3Jg5Ws0YeQ1w": "<REDACTED_TOKEN>",
        }
        for raw, expected in cases.items():
            self.assertIn(expected, specmix.sanitize(raw), raw)
        for keep in ("https://developer.apple.com/documentation/foundation",
                     "precopy_mamba_align_fused_kernel",
                     "Qwen3.8-27B-W4A16-AutoRound-fast",
                     "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                     "127.0.0.1:8080"):
            self.assertIn(keep, specmix.sanitize(keep), keep)


class ToolArgumentsSanitizeTest(unittest.TestCase):
    def test_redaction_keeps_tool_call_arguments_valid_json(self):
        # A token inside an escaped command line: plain-text redaction ate the
        # escaped quote and broke the JSON (specmix-reasoning-32k-02, 27B HTTP
        # 400 "Expecting ',' delimiter").
        cmd = ('curl -H "x-gateway-exclusive-token: $TOKEN" '
               '-d "{\\"model\\":\\"m\\"}"')
        args = json.dumps({"path": "/Users/jdoe/x.sh", "content": cmd})
        msg = {"role": "assistant", "content": "",
               "tool_calls": [{"id": "c1", "type": "function",
                               "function": {"name": "write",
                                            "arguments": args}}]}
        out = specmix._sanitize_obj(msg)
        parsed = json.loads(out["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(parsed["path"], "/home/user/x.sh")
        self.assertIn("x-gateway-exclusive-token", parsed["content"])

    def test_payload_repairs_stored_invalid_arguments(self):
        from benchlib import workloads
        bad = r'{"content": "a\\" b", "path": "/x"}'
        with self.assertRaises(ValueError):
            json.loads(bad)
        req = {"messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "write", "arguments": bad}},
                            {"id": "c2", "type": "function",
                             "function": {"name": "read",
                                          "arguments": '{"path": "/y"}'}}]}]}
        fixture = mock.Mock(fixture_id="f")
        with mock.patch.object(specmix, "request_of", return_value=req):
            payload = workloads.specmix_payload(fixture, "s")
        calls = payload["messages"][2]["tool_calls"]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"input": bad})
        self.assertEqual(calls[1]["function"]["arguments"], '{"path": "/y"}')
        self.assertEqual(payload["repaired_tool_args"], 1)
        # the stored request is not mutated
        self.assertEqual(req["messages"][1]["tool_calls"][0]["function"]
                         ["arguments"], bad)

    def test_nonce_leads_system_message_and_first_tool(self):
        # Qwen4 renders a reasoning-effort system turn carrying the tools
        # before the request's system message: a system-only nonce left ~620
        # shared tokens ahead of it, so cold cells hit one 512-token block.
        from benchlib import workloads
        tools = [{"type": "function", "function": {"name": "read", "description": "Read."}},
                 {"type": "function", "function": {"name": "bash", "description": "Run."}}]
        req = {"messages": [{"role": "system", "content": "Agent."},
                            {"role": "user", "content": "go"}], "tools": tools}
        fixture = mock.Mock(fixture_id="f")
        with mock.patch.object(specmix, "request_of", return_value=req):
            a = workloads.specmix_payload(fixture, "run:cell1:cold")
            b = workloads.specmix_payload(fixture, "run:cell2:cold")
        for p in (a, b):
            self.assertTrue(p["messages"][0]["content"].startswith("[benchlib-nonce:"))
            self.assertTrue(p["messages"][0]["content"].endswith("Agent."))
            d0 = p["request_options"]["tools"][0]["function"]["description"]
            self.assertTrue(d0.startswith("[benchlib-nonce:") and d0.endswith("Read."))
            self.assertEqual(p["request_options"]["tools"][1], tools[1])
        # digest first: the two salts differ right after the marker
        da = a["request_options"]["tools"][0]["function"]["description"]
        db = b["request_options"]["tools"][0]["function"]["description"]
        self.assertNotEqual(da[:len("[benchlib-nonce:") + 12], db[:len("[benchlib-nonce:") + 12])
        self.assertEqual(tools[0]["function"]["description"], "Read.")   # not mutated


class ClassifyOutputTest(unittest.TestCase):
    def test_kind_is_the_largest_generated_share(self):
        kind, _ = specmix.classify_output("", "think " * 100, [])
        self.assertEqual(kind, "reasoning")
        kind, chars = specmix.classify_output(
            "", "", [{"name": "edit", "arguments": '{"input":"' + "x" * 300 + '"}'}])
        self.assertEqual((kind, chars["code"] > 0), ("code", True))
        kind, _ = specmix.classify_output(
            "ok", "", [{"name": "read", "arguments": '{"path":"a.py"}'}])
        self.assertEqual(kind, "structured")
        self.assertEqual(specmix.classify_output("Done.", "", [])[0], "prose")
        self.assertEqual(specmix.classify_output("", "", [])[0], "empty")


class SessionParsingTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name) / "sessions"
        (self.root / "proj").mkdir(parents=True)
        write_session(self.root / "proj" / "a.jsonl")

    def test_gateway_turns_and_their_kinds(self):
        kinds = [t.kinds for t in
                 specmix.iter_turns(self.root / "proj" / "a.jsonl", PROVIDER)]
        # read turns: thinking too short to count, structured calls
        self.assertEqual(kinds, [("structured",), ("structured",),
                                 ("reasoning", "code"), ("structured",),
                                 ("prose",)])  # non-gateway turn skipped

    def test_without_provider_every_assistant_turn_counts(self):
        kinds = [t.kinds for t in specmix.iter_turns(self.root / "proj" / "a.jsonl")]
        self.assertEqual(len(kinds), 6)               # the other provider's turn too
        self.assertEqual(list(specmix.iter_sessions(self.root, "no-such-provider")), [])
        self.assertEqual(len(list(specmix.iter_sessions(self.root))), 1)

    def test_fit_keeps_task_trims_oldest_and_validates_tool_pairs(self):
        # Turn.history is shared with the generator: fit inside the loop.
        for turn in specmix.iter_turns(self.root / "proj" / "a.jsonl", PROVIDER):
            if turn.kinds == ("prose",):
                break
        req = specmix.fit_to_bucket(turn.history, turn.sizes, "prose", 4096)
        self.assertIsNotNone(req)
        msgs = req["messages"]
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Fix the handler", msgs[1]["content"])
        self.assertNotEqual(msgs[2]["role"], "tool")
        self.assertTrue(specmix._valid_tool_sequence(msgs))
        self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
        self.assertLessEqual(specmix.estimate_tokens(req), 4096)
        # a bucket the history cannot fill to MIN_BUCKET_FILL is refused
        self.assertIsNone(specmix.fit_to_bucket(
            turn.history, turn.sizes, "prose", 65536))

    def test_build_writes_sanitized_corpus_and_drops_secret_turns(self):
        write_session(self.root / "proj" / "b.jsonl", secret=True)
        runtime = Path(self.td.name) / "runtime"
        with mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": str(runtime)}):
            manifest, stats = specmix.build(self.root, provider=PROVIDER, buckets=("4k",),
                                            per_bucket=4)
            self.assertGreater(stats["dropped_secret"], 0)
            tiers = {e.tier for e in manifest.entries}
            self.assertEqual(tiers, {"specmix-code", "specmix-structured",
                                     "specmix-prose", "specmix-reasoning"})
            for entry in load_manifest(specmix.CORPUS_ID).entries:
                body = (runtime / "corpus" / specmix.CORPUS_ID / "fixtures"
                        / f"{entry.sha256}.txt").read_text()
                self.assertNotIn("/Users/jdoe", body)
                self.assertNotIn("id_rsa", body)
                req = json.loads(body)
                self.assertEqual(req["tools"], specmix.STANDARD_TOOLS)
                self.assertEqual(json.loads(entry.bucket_json)["bucket"], "4k")


if __name__ == "__main__":
    unittest.main()


class ContentKindLadderTest(unittest.TestCase):
    """ladder with specmix content kinds sends chat requests per kind."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        tmp = Path(self.td.name)
        (tmp / "s" / "p").mkdir(parents=True)
        write_session(tmp / "s" / "p" / "a.jsonl")
        self.env = mock.patch.dict(os.environ,
                                   {"BENCHLIB_RUNTIME": str(tmp / "rt")})
        self.env.start()
        self.addCleanup(self.env.stop)
        specmix.build(tmp / "s", buckets=("4k",), per_bucket=2, provider=PROVIDER)
        self.tmp = tmp

    def test_cells_per_kind_carry_messages_tools_and_thinking(self):
        from benchlib.core.store import open_store
        from benchlib.tests.test_workload_ladder import FakeTarget
        from benchlib.workloads import ladder

        sent = []

        class Recording(FakeTarget):
            def send(self, cell, plan):
                sent.append(dict(cell))
                return super().send(cell, plan)

        store = open_store(self.tmp / "bench.sqlite")
        self.addCleanup(store.close)
        args = ladder.Options(
            contexts=["4k"], cache_states=["cold"], reps=4,
            content_kinds=["reasoning", "code"], out_dir=str(self.tmp / "o"))
        run = ladder.run("ladder", Recording(), store, args)
        measured = [c for c in sent if c.get("kind") != "seed"]
        kinds = {c["content_kind"] for c in measured}
        self.assertEqual(kinds, {"reasoning", "code"})
        for cell in measured:
            self.assertTrue(cell["cell_id"].endswith("." + cell["content_kind"]))
            self.assertEqual(cell["messages"][0]["role"], "system")
            self.assertIn("[benchlib-nonce:", cell["messages"][0]["content"])
            opts = cell["request_options"]
            # the first tool's description carries the nonce (templates may
            # render tools before the system message); otherwise unchanged
            first = opts["tools"][0]["function"]
            want = specmix.STANDARD_TOOLS[0]["function"]
            self.assertTrue(first["description"].startswith("[benchlib-nonce:"))
            self.assertTrue(first["description"].endswith(want["description"]))
            self.assertEqual({k: v for k, v in first.items() if k != "description"},
                             {k: v for k, v in want.items() if k != "description"})
            self.assertEqual(opts["tools"][1:], specmix.STANDARD_TOOLS[1:])
            self.assertEqual(opts["chat_template_kwargs"]["enable_thinking"],
                             cell["content_kind"] == "reasoning")
        # reps rotate through each (bucket, kind) pool
        for kind in ("reasoning", "code"):
            pool = {e.fixture_id for e in load_manifest(specmix.CORPUS_ID).entries
                    if e.tier == f"specmix-{kind}"}
            used = [c["fixture_id"] for c in measured
                    if c["content_kind"] == kind]
            self.assertEqual(set(used), pool)
            self.assertEqual(used[:len(pool)], sorted(pool))
        self.assertEqual(run.verdict, "valid")


class RequestOptionsTest(unittest.TestCase):
    def test_options_forwarded_and_tool_calls_hashed(self):
        from benchlib.adapters.http import TransportResponse
        from benchlib.adapters.openai import OpenAIChatTarget
        from benchlib.tests.fakes import FakeTransport

        def handler(method, url, headers, body):
            return TransportResponse(200, {}, json.dumps({
                "choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "c", "type": "function", "function": {
                        "name": "edit",
                        "arguments": '{"path":"a.py","input":"+x"}'}}]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 9}}))
        transport = FakeTransport({("POST", "/v1/chat/completions"): handler})
        target = OpenAIChatTarget(url="http://engine.test:8000",
                                  transport=transport, model="m")
        cell = {"cell_id": "c1", "output_target": 64,
                "messages": [{"role": "user", "content": "hi"}],
                "request_options": {"tools": specmix.STANDARD_TOOLS,
                                    "chat_template_kwargs":
                                        {"enable_thinking": False},
                                    "temperature": 1.5, "model": "evil"}}
        sample = target.send(cell, {"sample_idx": 0})
        body = json.loads(transport.calls[0]["body"])
        self.assertEqual(body["tools"], specmix.STANDARD_TOOLS)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["model"], "m")          # not overridable
        self.assertEqual(body["temperature"], 0)      # not overridable
        self.assertEqual(sample.client_json["output_kind"], "code")
        import hashlib
        self.assertNotEqual(sample.output_sha256,
                            hashlib.sha256(b"").hexdigest())
