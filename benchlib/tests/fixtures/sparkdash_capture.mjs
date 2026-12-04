// Capture sparkDash's exact protocol (requests + pure functions) into a JSON
// fixture for benchlib's sparkdash parity test. Runs sparkDash's own code
// against a local fake OpenAI server that records every request body.
import http from "http";
import crypto from "crypto";
const SD = process.argv[2];
const OUT = process.argv[3];
const P = await import(`${SD}/server/collectors/PrefillBench.js`);
const D = await import(`${SD}/server/collectors/DecodeBench.js`);
const L = await import(`${SD}/src/shared/llmPrompts.js`);

const bodies = [];
const server = http.createServer((req, res) => {
  let buf = "";
  req.on("data", (c) => (buf += c));
  req.on("end", () => {
    bodies.push(JSON.parse(buf));
    res.writeHead(200, { "content-type": "text/event-stream" });
    const chunk = (o) => res.write(`data: ${JSON.stringify(o)}\n\n`);
    chunk({ choices: [{ index: 0, delta: { content: "a" } }] });
    chunk({ choices: [{ index: 0, delta: { content: "b" } }] });
    chunk({ choices: [], usage: { prompt_tokens: 100, completion_tokens: 2, total_tokens: 102 } });
    res.end("data: [DONE]\n\n");
  });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const baseUrl = `http://127.0.0.1:${server.address().port}`;

const sha = (s) => crypto.createHash("sha256").update(s).digest("hex");
const out = { sparkdash_commit: process.argv[4], prompts: {}, prefill_prompt: {}, repeats: {}, rate: [], decode_bodies: {}, prefill_body: null };
for (const t of L.DECODE_BENCH_TYPES) {
  out.prompts[t] = {};
  for (const n of [1, 2, 4, 8, 40]) out.prompts[t][n] = L.pickDecodeBenchPrompts(n, t);
}
out.code_warmup_prompt = L.DECODE_CODE_WARMUP_PROMPT;
for (const n of [16, 512, 4096, 8192, 131072]) {
  const s = P.buildPrefillPrompt(n, "SALT");
  out.prefill_prompt[n] = { sha256: sha(s), chars: s.length, head: s.slice(0, 300), tail: s.slice(-120) };
}
for (const n of [1024, 4096, 32768, 32769, 65536, 131072, 131073, 262144]) out.repeats[n] = P.repeatsForSize(n);
const cases = [
  [{ promptTokens: 4096, ttftMs: 1600, cachedTokens: 0, serverPromptMs: null, serverPromptN: null }, 100],
  [{ promptTokens: 4096, ttftMs: 1600, cachedTokens: 96, serverPromptMs: null, serverPromptN: null }, 1000],
  [{ promptTokens: 4096, ttftMs: 300, cachedTokens: 0, serverPromptMs: null, serverPromptN: null }, 120],
  [{ promptTokens: 4096, ttftMs: 0, cachedTokens: 0, serverPromptMs: null, serverPromptN: null }, 50],
  [{ promptTokens: 4096, ttftMs: 900, cachedTokens: 4096, serverPromptMs: null, serverPromptN: null }, 50],
  [{ promptTokens: 4096, ttftMs: 900, cachedTokens: 0, serverPromptMs: 800, serverPromptN: 4000 }, 50],
];
for (const [s, o] of cases) out.rate.push({ sample: s, overhead_ms: o, result: P.rateFromSample(s, o) });

for (const t of L.DECODE_BENCH_TYPES) {
  for (const c of [1, 4]) {
    bodies.length = 0;
    await D.runConcurrencyWave({ baseUrl, modelId: "MODEL", concurrency: c, maxTokens: 400, promptType: t,
                                 abortSignal: new AbortController().signal, sampleHardware: null });
    out.decode_bodies[`${t}/${c}`] = bodies.slice().sort((a, b) => JSON.stringify(a) < JSON.stringify(b) ? -1 : 1);
  }
}
bodies.length = 0;
await P.runPrefillMeasured({ baseUrl, modelId: "MODEL", targetTokens: 1024, abortSignal: new AbortController().signal }, 0, null);
out.prefill_body = bodies[0];
out.prefill_body.messages[0].content = out.prefill_body.messages[0].content.replace(/\[prefill-bench [0-9a-f-]+\]/, "[prefill-bench SALT]");
server.close();
const fs = await import("fs");
fs.writeFileSync(OUT, JSON.stringify(out, null, 1) + "\n");
console.log("ok", Object.keys(out.decode_bodies).length, "decode bodies");
process.exit(0);
