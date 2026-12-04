# benchlib

`benchlib` is a benchmarking and evaluation harness for OpenAI-compatible LLM inference servers (vLLM, SGLang, llama.cpp, MLX servers, and similar engines).

Most LLM load generators print a throughput number and throw away the context around it. `benchlib` treats every benchmark run as an auditable experiment: before sending the first request, it records the workload plan, corpus SHA-256s, and decision rule; during execution, it checks KV-cache boundaries, server-side timings, hardware contention, and feature engagement on every cell; afterward, it writes append-only receipts alongside a local SQLite database so you can inspect runs and run paired statistical comparisons later.

### Highlights

- **Pre-registered runs:** Every run writes an immutable `manifest.json`—workload class and version, corpus hashes, arms, cells, repetition policy, and decision margin—before traffic starts.
- **Automatic provenance:** Host hardware, engine version, resolved model identity, launch arguments, and timing source are captured alongside every run.
- **Fail-closed cell gates:** Each cell is verified for cache state, contention, timing source, feature engagement, and correctness. Failing cells stay in the store with their failure reason and are excluded from summaries and comparisons.
- **Strict cold vs. cached prefill separation:** Cold cells salt prompts (and rotate vLLM's `cache_salt`) and assert `cached_tokens == 0`. Warm-prefix cells seed the prefix first and assert a real KV-cache hit.
- **Server-authoritative timings:** Uses engine counters or per-request server metrics wherever exposed. Runs backed only by client wall-clock timing are flagged exploratory.
- **Paired comparison gating:** `benchlib compare --gate` pairs matching cells across two runs and evaluates a 10,000-resample bootstrap confidence interval alongside tail-latency, quality, and resource checks.
- **Exact `sparkDash` parity (`sparkdash`):** Ships a verified port of [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (commit `3e6d4ef`) checked against fixtures captured directly from sparkDash's own code, so published tables line up row-for-row with community numbers.

See [METHODOLOGY.md](METHODOLOGY.md) for the exact protocol, formulas, and gates enforced on every run.

---

## Installation

Requires **Python 3.11+**. The core package uses only the standard library.

```sh
git clone https://github.com/AlexBrandes/benchlib && cd benchlib
python3.11 -m venv .venv && . .venv/bin/activate

# Core benchmarking harness (stdlib only)
pip install -e .

# Optional: adds IFEval, RULER, and tokenizer-backed quality scorers
pip install -e '.[evals]'
```

Installing provides the `benchlib` CLI (`python -m benchlib.cli` is equivalent). Runs, receipts, corpora, and `benchlib.sqlite` are stored under `~/.local/share/benchlib` by default; set `BENCHLIB_RUNTIME` to use another directory.

---

## Quick start

### 1. Run a publicly comparable speed benchmark (`sparkdash`)

Start your inference server (for example, `vllm serve Qwen/Qwen3-8B --port 8000`) and write a small JSON file describing how you launched it. `benchlib` hashes and records this file with each run so the resulting tables stay self-describing:

```json
{
  "command": "vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 32768",
  "image": "vllm/vllm-openai@sha256:<image-digest>",
  "gpus": "1x NVIDIA H100 80GB",
  "model_sha256": "<sha256 of model.safetensors.index.json>"
}
```

Run `sparkdash`, render the Markdown tables, and verify provenance with `doctor`:

```sh
benchlib run --target openai --url http://127.0.0.1:8000 \
    --server-settings server.json --class sparkdash

benchlib report --last
benchlib doctor --last
```

`sparkdash` runs the sparkDash decode matrix (concurrency 1, 2, 4, and 8 across four prompt types), cold prefill from 4k to 128k tokens, and a decode-at-depth sweep. Example `benchlib report` excerpt (from a DeepSeek-V4.1-Flash run on 3x CMP 170HX):

```text
**Decode, code** (sparkDash protocol, 400 tokens, end-of-sequence ignored)

| Concurrent requests | Aggregate | Per request | Time to first token |
| ---: | ---: | ---: | ---: |
| 1 | 194.8 tok/s | 194.8 tok/s | 133 ms |
| 2 | 346.2 tok/s | 177.9 tok/s | 160 ms |
| 4 | 436.2 tok/s | 121.8 tok/s | 286 ms |
| 8 | 436.5 tok/s | 117.1 tok/s | 2.08 s |

**Prefill** (sparkDash protocol, one request)

| Prompt | Tokens | Prefill speed | Time to first token |
| ---: | ---: | ---: | ---: |
| 4k | 4,116 | 3,104 tok/s | 1.45 s |
| 32k | 32,788 | 3,996 tok/s | 8.33 s |
| 128k | 131,094 | 2,687 tok/s | 48.90 s |
```

`benchlib doctor --last` exits `0` when every provenance and cell check passes. Without `--server-settings`, `doctor` flags the missing launch settings and config/model hashes; on servers without vLLM counters, it also notes that timings came from the client clock.

### 2. Compare a baseline against a candidate change

Seed the built-in deterministic prompt corpus once, run both server configurations under the same profile, and gate the comparison:

```sh
benchlib corpus seed

benchlib run --target openai --url http://127.0.0.1:8000 \
    --server-settings baseline.json \
    --class ladder --profile standard --purpose baseline

# Apply your engine/config change and restart, then:
benchlib run --target openai --url http://127.0.0.1:8000 \
    --server-settings candidate.json \
    --class ladder --profile standard --purpose candidate

benchlib compare --gate <baseline-run-id> <candidate-run-id>
```

Under `--profile standard`, `ladder` measures 4k, 16k, 32k, and 64k contexts across cold and warm-prefix phases with four paired repetitions per arm. `compare --gate` reports the mean delta, 95% bootstrap confidence interval, per-kind breakdown (when present), and verdict (`promote`, `tied/inconclusive`, or `insufficient reps`).

---

## CLI commands

Every subcommand supports `--help`.

| Command | Description |
|---|---|
| `benchlib run` | Plan and execute a benchmark run |
| `benchlib report <run-id> \| --last` | Render Markdown or JSON result tables (`--baseline <id>` adds `%` deltas) |
| `benchlib compare [--gate] <a> <b>` | Compute paired cell deltas and (with `--gate`) evaluate the decision margin |
| `benchlib query` | Query the SQLite store via `--preset runs\|cells\|samples\|settings\|cold_vs_warm` or read-only `--sql "SELECT ..."` |
| `benchlib doctor --run-id <id> \| --last` | Audit provenance completeness and comparability findings for a run |
| `benchlib caveat <run-id> --reason ...` | Override protocol-invalid cells to valid while keeping the original failure reasons in an audit table |
| `benchlib corpus <seed\|fetch\|vision\|ruler\|specmix>` | Build local corpora and download hash-pinned eval datasets |
| `benchlib fidelity ...` | Build reference packs, compare candidate models against original weights, and render fidelity reports |
| `benchlib trial plan` | Calculate confirmatory sample sizes from a `quality-trial` pilot receipt |

Plugins can register additional subcommands (for example, `import` for ingesting legacy files).

**Human vs. machine output:** On an interactive terminal, `run`, `compare`, `doctor`, `query`, and `caveat` print concise human-readable summaries or aligned tables. Pass `--json`—or pipe stdout into a script or agent—to get deterministic JSON (`query` emits one JSON object per line).

---

## Python API

The same workflows are available directly from Python without shelling out to the CLI:

```python
import benchlib

target = benchlib.open_target("openai", url="http://127.0.0.1:8000")
target.acquire()
try:
    run = benchlib.run_workload(
        "ladder",
        target,
        contexts=["4k", "32k"],
        purpose="baseline",
    )
finally:
    target.close()

print(run.run_id, run.verdict)

store = benchlib.open_store()
try:
    comparison = benchlib.compare_runs(store, baseline_id, candidate_id, gate=True)
    findings = benchlib.audit_run(store, run.run_id)
finally:
    store.close()
```

`run_workload` accepts any `benchlib.RunOptions` field as a keyword argument (or a `RunOptions` instance) and enforces the same pre-flight checks as `benchlib run`. `compare_runs` raises `benchlib.CompareError` on incomparable runs, and `audit_run` raises `benchlib.RunNotFound` if the run ID does not exist.

---

## Targets

Targets are adapters that handle transport, cache isolation, and timing extraction for a given inference server. All HTTP targets accept `--url`.

### General targets

| `--target` | Server | Timing source |
|---|---|---|
| `openai` | Any OpenAI-compatible server (vLLM, SGLang, TensorRT-LLM, hosted APIs) | `--timing-mode auto` (default) uses vLLM Prometheus `/metrics` when available, falling back to `client-mono` (exploratory). Pass `--timing-mode vllm-request` when running vLLM with `--enable-per-request-metrics`. |
| `llamacpp` | [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` | Client wall clock (`client-mono`); intended for correctness/semantic checks |

### Engine-specific targets

These adapters talk directly to engines that expose native server-side timing fields or structured logs:

| `--target` | Server | Timing source |
|---|---|---|
| `omlx` | [oMLX](https://github.com/jundot/omlx) | `usage` timing extension |
| `mlxserve` | [mlx-serve](https://github.com/ddalcu/mlx-serve) | Response `timings` object |
| `mtplx` | [MTPLX](https://github.com/youssofal/MTPLX) | Response `mtplx_stats` block |
| `ds4` | [ds4](https://github.com/antirez/ds4) `ds4-server` | Server log lines |

### `--target openai` options

- **`--url` (or `BENCHLIB_URL`):** Base URL of the server. If `BENCHLIB_API_KEY` is set, it is sent as `Authorization: Bearer ...` and redacted from all receipts, logs, and errors.
- **`--server-settings FILE` (or `BENCHLIB_SERVER_SETTINGS`):** JSON file recording your launch configuration. `benchlib` parses `command` for comparability-critical flags (context length, batch size, KV cache dtype, speculative decoding) and records `image`, `gpus`, `model_sha256`, `model_revision`, `model_path`, and `quantization`. Any speculative-decoding arm requested by a run that isn't enabled in `command` is marked invalid.
- **`--contention local|attested`:** Controls how `benchlib` checks that no competing model server shares the hardware. `local` (default for loopback URLs) samples local processes while exempting the server under test (including Docker containers publishing its port). For remote hosts, pass `--contention attested` to record your attestation that the hardware was dedicated.
- **Concurrent runs on vLLM:** Global Prometheus counters (`vllm-metrics`) cannot attribute timings across overlapping requests. For `concurrency` or `--concurrency > 1`, start vLLM with `--enable-per-request-metrics` and pass `--timing-mode vllm-request` (or `--timing-mode client-mono` for exploratory runs). `benchlib` validates this up front and refuses incompatible runs before sending traffic.

---

## Workloads, evals, and profiles

Serving performance and correctness workloads live in `benchlib/workloads/` (sharing the cell runner in `workloads/runner.py`); quality benchmarks and paired trials live in `benchlib/evals/`.

| `--class` | What it measures |
|---|---|
| `sparkdash` | sparkDash decode, cold prefill, and decode-at-depth tables; streams directly and works with any OpenAI-compatible server |
| `ladder` | Document-QA context ladder with cold and warm-prefix phases and ABBA-paired repetitions |
| `concurrency` | Concurrency × context grid that probes lane-by-lane and stops at the first declared stop (saturation, SLO breach, or errors) |
| `mixed` | Inter-token latency and stalls seen by active decoding streams while a long cold prompt prefills |
| `agent-turns` | Cold agent transcript followed by small incremental turns over the cached prefix (`--transcript-jsonl`) |
| `compaction` | Large context re-prefill where the leading portion remains in KV cache |
| `spec-decode` | Speculative-decoding speed broken out per content kind (requires an engine that reports draft engagement) |
| `correctness` | Short-prompt `prompt_logprobs` consistency, greedy agreement against a reference run, long-prompt survival, and residue sweeps (`--target openai` on vLLM) |
| `quality-gate` | Plug-in quality scorers: needle retrieval, context window, GSM8K, HumanEval / HumanEval+, GPQA Diamond, MMLU, IFEval, RULER, and fidelity |
| `quality-trial` | Paired non-inferiority trial comparing two served models on a single frozen task schedule |
| `vision` | Hash-pinned image, multi-image, and video probes for multimodal servers |

**Named profiles** keep context buckets and decode lengths consistent across runs:
- `--profile standard` (default): `4k`, `16k`, `32k`, `64k` contexts; `512` output tokens.
- `--profile extended`: adds `128k`; `512` output tokens.
- `--profile screen`: `4k` and `32k`, cold only, across all content kinds; forces `--purpose screen` (rank-only, cannot promote).

---

## Corpora and eval datasets

Fixtures are content-addressed by SHA-256. Run records store corpus IDs and digests—never raw prompt bodies.

| Corpus | Build / fetch command | Contents |
|---|---|---|
| `default` | `benchlib corpus seed` | Deterministic document-QA prose ladder and vendored MTPLX coding/AIME prompt suites |
| `evals` | `benchlib corpus fetch` | Hash-pinned downloads for GSM8K, HumanEval, HumanEval+, GPQA Diamond, MMLU, and IFEval |
| `ruler` | `benchlib corpus ruler essays`, then `benchlib corpus ruler build --tokenizer tokenizer.json --contexts 32k --out-dir <runtime>/corpus/ruler/default` | Tokenizer-specific synthetic RULER tasks frozen from pinned sources |
| `vision` | `benchlib corpus vision build` | Bundled synthetic images and short H.264 test videos |
| `specmix` | `benchlib corpus specmix build --sessions DIR` | Sanitized coding-agent fixtures cut from your own session JSONLs (omp/pi schema, documented in `benchlib/corpus/specmix.py`); stays strictly local |

---

## Records and host identity

Every run writes an append-only directory under `<runtime>/runs/<run-id>/` containing `manifest.json` and `receipt.json`, indexed in `<runtime>/benchlib.sqlite` (`runs`, `cells`, `samples`, `fixtures`, and `engines`).

Because performance numbers are only comparable on identical hardware, every run records a `host_id`. By default, `benchlib` fingerprints the local machine (OS, GPUs, RAM) under a stable hostname-derived ID. To assign a readable name, create `<runtime>/hosts.json`:

```json
{
  "rig-a": {
    "platform": "linux",
    "gpu": "2x RTX 4090",
    "memory_gb": 128
  }
}
```

Then pass `--host rig-a` or export `BENCHLIB_HOST_ID=rig-a`.

---

## Plugins

Environment-specific integrations—reverse proxies, cluster schedulers, exclusive GPU leases, private registries, custom aliases, or extra CLI commands—belong in plugins rather than the core package. `benchlib` discovers plugins from `benchlib.site`, the `BENCHLIB_PLUGINS` environment variable, and installed `benchlib.plugins` entry points.

See [docs/plugins.md](docs/plugins.md) for the `Target` protocol, full hook reference, and a starter example.

---

## Development

```sh
python -m unittest discover -s benchlib/tests -t .
```

The entire test suite runs offline using fake HTTP transports and a local loopback mock vLLM server.

---

## License

MIT — see [LICENSE](LICENSE). The sparkDash protocol port and vendored evaluation harnesses/datasets retain their upstream Apache-2.0 or MIT licenses; see [NOTICE](NOTICE) for details.
