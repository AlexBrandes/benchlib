"""Tests for benchlib.corpus.transcript (agent-shaped renderer)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchlib.corpus import transcript
from benchlib.corpus.builder import content_sha256


def user_ev(text):
    return json.dumps({"type": "user/message",
                       "data": {"content": [{"text": text}]}})


def asst_ev(reasoning, text, tool=None, args=None):
    parts = []
    if reasoning:
        parts.append({"reasoning": reasoning})
    if text:
        parts.append({"text": text})
    if tool:
        parts.append({"type": "tool-call", "toolName": tool, "args": args or {}})
    return json.dumps({"type": "assistant/message",
                       "data": {"message": {"content": parts}}})


def tool_ev(text):
    return json.dumps({"type": "tool/result",
                       "data": {"message": {"content":
                                            [{"content": [{"text": text}]}]}}})


def make_jsonl(lines):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False,
                                      encoding="utf-8")
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    return Path(tmp.name)


class TranscriptTest(unittest.TestCase):
    def setUp(self):
        fill = lambda tag: (f"{tag} " + "lorem-free real content. " * 25).strip()
        lines = [user_ev("How do I make the enemy hit-scan feel snappy?")]
        for k in range(30):
            lines.append(asst_ev(f"reasoning step {k}", fill(f"assistant body {k}"),
                                 tool="edit_file", args={"path": f"src/f{k}.ts"}))
            lines.append(tool_ev(fill(f"tool output {k}")))
            lines.append(asst_ev(None, fill(f"follow-up {k}")))
        lines.append(user_ev("Also the reload anim stutters. Fix it?"))
        self.path = make_jsonl(lines)
        self.addCleanup(lambda: self.path.unlink(missing_ok=True))

    def test_blocks_parse_all_event_shapes(self):
        lines = [user_ev("hello there"),
                 "NOT JSON — skipped",
                 asst_ev("thinking…", "answer text", tool="grep", args={"q": "x"}),
                 tool_ev("3 matches found"),
                 '{"type":"user/message","data":{"content":[{"text":"   "}]}}']
        p = make_jsonl(lines)
        self.addCleanup(lambda: p.unlink(missing_ok=True))
        blocks = transcript.transcript_blocks(p)
        self.assertEqual([r for r, _ in blocks], ["user", "assistant", "tool"])
        # whitespace-only user block dropped; malformed line skipped
        self.assertIn("[tool call] grep(", blocks[1][1])
        self.assertIn("thinking…", blocks[1][1])
        self.assertEqual(blocks[2][1], "3 matches found")

    def test_render_sized_to_target(self):
        blocks = transcript.transcript_blocks(self.path)
        target = 3000
        msgs, nxt = transcript.render_messages(blocks, target)
        budget = target * transcript.CHARS_PER_TOKEN
        content_chars = sum(len(m["content"]) for m in msgs)
        self.assertGreaterEqual(content_chars, budget,
                                "renderer must reach the context target")
        self.assertLess(content_chars, budget + 2000,
                        "renderer must not wildly overshoot the target")
        self.assertGreater(nxt, 0)

    def test_render_agent_shaped_alternation_and_closing_ask(self):
        blocks = transcript.transcript_blocks(self.path)
        msgs, _ = transcript.render_messages(blocks, 2000)
        self.assertEqual(msgs[0]["role"], "system")
        body = msgs[1:-1]
        for i, m in enumerate(body):
            self.assertEqual(m["role"], "user" if i % 2 == 0 else "assistant")
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertEqual(msgs[-1]["content"], transcript.DEFAULT_CLOSING_ASK)
        # tool results fold into the following user message
        self.assertTrue(any("tool output" in m["content"]
                            for m in body if m["role"] == "user"))

    def test_render_start_continuation_short_transcript_degrades(self):
        blocks = transcript.transcript_blocks(self.path)
        msgs1, nxt = transcript.render_messages(blocks, 500)
        msgs2, nxt2 = transcript.render_messages(blocks, 500, start=nxt)
        self.assertGreater(nxt2, nxt)
        # target far beyond the transcript: renders what exists, no crash
        msgs_small, nxt_end = transcript.render_messages(
            [("user", "hi"), ("assistant", "short reply")], 50_000)
        self.assertEqual(nxt_end, 2)
        self.assertEqual(msgs_small[-1]["role"], "user")

    def test_build_fixtures_deterministic_content_addressed(self):
        f1 = transcript.build_fixtures(self.path, targets=(2048, 4096))
        f2 = transcript.build_fixtures(self.path, targets=(2048, 4096))
        self.assertEqual([(e.fixture_id, e.sha256) for e, _ in f1],
                         [(e.fixture_id, e.sha256) for e, _ in f2])
        self.assertEqual([e.fixture_id for e, _ in f1],
                         ["transcript-2048", "transcript-4096"])
        for entry, data in f1:
            self.assertEqual(entry.sha256, content_sha256(data))
            msgs = json.loads(data.decode("utf-8"))
            self.assertEqual(msgs[-1]["content"], transcript.DEFAULT_CLOSING_ASK)
            bucket = json.loads(entry.bucket_json)
            self.assertEqual(bucket["kind"], "transcript")
            self.assertEqual(bucket["messages"], len(msgs))
            self.assertEqual(entry.source_path, str(self.path))
            self.assertEqual(entry.source_sha256,
                             content_sha256(self.path.read_bytes()))
        # rungs consume the transcript in order, no overlap
        self.assertLess(json.loads(f1[0][0].bucket_json)["blocks_consumed"],
                        json.loads(f1[1][0].bucket_json)["blocks_consumed"])


if __name__ == "__main__":
    unittest.main()
