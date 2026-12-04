# benchlib Methodology

This document defines the measurement protocol enforced by `benchlib`. Source comments cite sections here as `METHODOLOGY §N`.

---

## 1. Overview

LLM serving benchmarks break silently in familiar ways: a warm prefix cache can make a cold-prefill test look 10x faster, a competing GPU process can swing decode latency by 50%, a speculative-decoding flag can fail to engage while still returning HTTP 200, and summing per-stream token rates overstates aggregate throughput under concurrency.

`benchlib` binds every measurement to three pieces of recorded evidence:

1. **What was planned** (immutable pre-run manifest, corpus hashes, arms, and decision rule).
2. **What the server actually did** (resolved identity, cache hit counts, feature-engagement receipts, and contention checks).
3. **Where each timing came from** (authoritative server metrics vs. client wall clock).

Every gate in §2 runs per cell. A cell that fails any gate is marked `invalid` and excluded from summaries and comparisons, while staying in the SQLite store with its failure reason for inspection.

---

## 2. Run protocol

1. **Pre-registration.** Before sending the first request, `benchlib` writes an immutable `manifest.json` containing the run purpose (`baseline`, `candidate`, `quality`, `resource`, `screen`, or `exploratory`), workload class and version, corpus IDs and SHA-256 digests, arms, planned cells, randomization seed, repetition policy, SLOs, and decision margin. Manifests are never edited after start; changing a parameter requires a new run.
2. **Identity.** Each run records the requested and resolved model ID, engine name and version, launch settings (`settings_receipt()`), host identity, and timing source. Runs whose identity cannot be verified are marked invalid; `benchlib doctor` reports any missing provenance fields.
3. **Explicit cache states.** Every measured cell declares its expected KV-cache state and checks it against server-reported token counts:
   - `cold`: Uses salted prompts (and on vLLM, a freshly rotated `cache_salt`) and asserts `cached_tokens == 0`.
   - `warm-prefix`: Sends a seed request first, then requires repeats to report `cached_tokens >= prompt_tokens - 1` minus the target's declared block-alignment slack (typically one KV cache block, or two when a speculative drafter drops a replay unit).
   - `partial`: `0 < cached_tokens < prompt_tokens`.

   Cold and warm cells are never averaged together. Warm-up requests are stored separately (`is_warmup = 1`) and excluded from aggregates.
4. **Pairing and repetition minimums.** Multi-arm runs execute in ABBA (order-balanced) rounds to cancel thermal or background drift. Each workload class defines a minimum repetition count per arm (`ladder`: 4, `mixed`: 3, `correctness` and `sparkdash`: 1). Only runs explicitly declared as `--purpose screen` or `--purpose exploratory` may run below the class minimum (§6); any other purpose requesting fewer reps is rejected before planning.
5. **Contention and memory safety.** If another model-serving process is detected during a repetition window, that repetition fails its contention gate. For memory-budgeted targets, cells whose estimated footprint would push the host into swap are skipped before dispatch and recorded as `not-run` with a skip receipt.
6. **Timing provenance and rate math.** Server-reported timings take precedence over client wall time, and every sample records its `timing_source`. Client timestamps are used only for request makespan and aggregate window calculations:
   - Aggregate throughput is `total_tokens / union_wall_time` across overlapping request windows—never the sum of per-request rates.
   - Prefill time is excluded from decode denominators.
   - Runs backed solely by `client-mono` are labeled exploratory.
   - Paired comparisons require both arms to share the same timing source.
7. **Feature engagement.** Optional serving features (speculative decoding, KV layouts, thinking modes) count as active only when confirmed by server counters or logs, never by assumption from launch flags. Missing engagement evidence fails the cell.
8. **Launch-settings cross-check.** Requested speculative-decoding arms are checked against parsed server launch arguments. Requesting an arm the server did not launch marks the cell invalid (`settings-<arm>-not-in-launch-config`). When launch settings cannot be captured, the run records `settings-missing` and `doctor` flags it.
9. **Correctness alongside speed.** Speed optimizations are paired with deterministic output checks at `temperature=0`, long-context needle retrieval, and quality scorers that enforce per-model thinking budgets so reasoning traces do not truncate final answers.
10. **Statistics and decision margins.** Per-cell and per-row summaries report median, p95, p99, and minimum. Paired comparisons report mean percent delta, paired standard error, an exact binomial sign test, and a 10,000-resample fixed-seed bootstrap confidence interval. Under the default margin, a candidate passes when the bootstrap CI lower bound is above `0%` with no tail-latency, quality, or resource regression (no arbitrary minimum effect-size floor). When paired reps fall below the class minimum, `compare --gate` reports raw deltas only and withholds CIs, p-values, and decisions.
11. **Host isolation.** Every run records `host_id`, and results from different hosts are never blended. Two runs are comparable only when host, model weights, tokenizer, engine version, workload class and version, corpus, cache state, and sampling parameters match.

---

## 3. Escalation stop rules and receipts

Concurrency sweeps (`concurrency`) step geometrically (`1, 2, 4, 8, ...`) and terminate at the first declared stop condition:

- SLO breach
- Quality-gate failure
- Request errors
- **Saturation:** less than 5% aggregate throughput gain combined with 10% or worse tail latency
- Queue non-drain or safety limit

To avoid spending compute past saturation, `concurrency` declares the full grid in its manifest up front, then probes each new concurrency lane with a single un-warmed repetition per arm. Full repetitions run only for the highest passing lane. Planned lanes beyond the stop are recorded as `not-run` with escalation receipts documenting both the stopping level and the highest passing level. Results are never extrapolated past a stop.

Workload classes also define run-level stop rules that end a run early and record why: a foreign model process in a repetition window, a cache-boundary violation, a mid-run engine restart, or timing degradation to `client-mono`.

---

## 4. Storage and privacy

Each run writes an append-only directory under `<runtime>/runs/<run-id>/` and indexes its records in `benchlib.sqlite` using schema-versioned receipts.

- **No prompt bodies in records:** Fixtures are referenced solely by `corpus_id` and `sha256`; salt nonces are stored as hashes.
- **Secret redaction:** API keys and tokens are never serialized to manifests, receipts, or SQLite rows, and HTTP error bodies are redacted before logging.
- **Local-only session corpora (`specmix`):** Fixtures extracted from coding-agent sessions pass through `specmix.sanitize` (stripping private keys, JWTs, API keys, bearer tokens, email addresses, IP addresses, and home paths). Turns referencing sensitive paths (`.ssh/`, `.aws/`, `.netrc`, `env` files, etc.) are dropped entirely, and output is written only to the local runtime directory.

---

## 5. Measurement pitfalls

These are the recurring error sources the protocol is built to catch. Exact magnitudes depend on hardware and engine versions, but the failure modes generalize across serving stacks:

- **GPU contention:** Competing workloads on the same GPU can swing timings by up to ~1.5x between runs. Interleaving repetitions, reporting min-of-N alongside medians, and gating each window on quiet hardware prevent contention noise from masking real changes.
- **Cold-start compilation:** The first request after an engine restart absorbs one-off JIT/graph-capture cost. Dedicated warm-up cells keep this out of measured statistics.
- **Variable completion lengths:** Mixing short and long outputs distorts per-token latency because fixed per-request overhead amortizes differently. Workloads fix output length, and `compare` refuses to pair cells with mismatched `output_target`.
- **Silent flag fallbacks:** Engines often accept CLI flags or environment variables that silently disable themselves at runtime (such as speculative decoding disabled above a context threshold). Reading server counters catches silent fallbacks.
- **Content-dependent speculative acceptance:** Draft acceptance rates vary widely across reasoning traces, code edits, JSON tool calls, and prose. Measuring speculative decoding on a single prompt type can misstate gains several-fold; measure per content kind (`--content-kinds`).
- **Restart-to-restart greedy drift:** Even at `temperature=0`, floating-point reduction order across engine restarts can cause a small share of short probes to diverge (typically 6–14% on observed GPU stacks). Because a different token trajectory changes what a speculative drafter must predict, individual content-kind buckets can shift ±10–20% without a real speed change; evaluate using the overall paired delta.

---

## 6. Screening and confirmation

`benchlib` uses `--purpose` to separate fast screening runs from confirmatory runs.

### 6.1 Purposes and repetition rules

| Purpose | Intended use | Repetitions | Can back a `compare --gate` decision |
|---|---|---|---|
| `screen`, `exploratory` | Fast ranking of candidate changes | Allowed down to 1 | No |
| `baseline`, `candidate` | Paired confirmation of a specific change | At least `min_reps_per_arm` | Yes |
| `quality`, `resource` | Quality scorers, memory/capacity checks | At least `min_reps_per_arm` | For their respective metric |

Passing `--profile screen` (4k and 32k cold prompts across all content kinds) automatically locks `--purpose` to `screen`. Custom plugin targets can also force a purpose (for example, restricting a lab target to screening runs).

### 6.2 Enforcement rules

1. Planning fewer repetitions than the workload class minimum is rejected at CLI parse time unless `--purpose` is `screen` or `exploratory` (§2 rule 4).
2. `benchlib compare` refuses to pair runs whose workload class, class version, or `--prompt-namespace` differ.
3. `benchlib compare --metric` accepts `decode_tps`, `cold_prefill_tps`, `cached_prefill_tps`, or `ttft_ms`. Prefill metrics automatically filter to their matching cache state (`cold` or `warm`).
4. If valid paired repetitions fall below the class minimum (whether planned thin or reduced by invalid cells), `compare --gate` reports descriptive deltas only and withholds CIs, p-values, and decisions (§2 rule 10).
5. If either side of a comparison has purpose `screen` or `exploratory`, `compare --gate` outputs `screen-only (rank)` and never emits `promote`.

### 6.3 Typical workflow commands

```sh
# Fast screen to rank an idea
benchlib run --target openai --url $URL --class ladder --profile screen

# Confirmatory pair
benchlib run --target openai --url $URL --class ladder --purpose baseline
benchlib run --target openai --url $URL --class ladder --purpose candidate
benchlib compare --gate <baseline-run-id> <candidate-run-id> [--metric cold_prefill_tps]
```

When comparing two separate runs across a server restart, pass the same `--prompt-namespace <id>` to both runs so prompt bytes (and tokenization boundaries) match identically while retaining independent cache isolation.

### 6.4 Correctness gates (`correctness`)

`benchlib run --class correctness` requires direct engine access (`--target openai` on vLLM) and fails the run if any check fails:

- **Short-prompt prefix consistency:** Probes lengths 2–16, 24, 32, and 64 tokens (prefixes of a single token sequence), checking that generation succeeds, `prompt_logprobs` are finite, and logprobs at matching offsets agree with the 64-token probe. Catches short-prefill and CUDA-graph capture corruption.
- **Greedy agreement (`--reference-run`):** Compares greedy outputs on a fixed set of code, JSON, and prose probes, evaluating answer and reasoning channels independently and failing empty responses. By default, a phase fails if more than 50% of probes diverge within the first 16 characters—an empirically chosen cutoff where healthy configs diverged on 6–31% of probes and corrupted kernels diverged on 81–100%.
- **Speculative acceptance floor:** First-position draft acceptance must remain at least 80% of the reference run. A collapse to zero acceptance fails correctness.
- **Long-prompt survival and residue sweeps:** `--long-prompt N` tests generation at length `N`; `--residue-sweep N` sweeps `N` consecutive prompt lengths to catch block-alignment bugs that only appear at specific length residues.
- **Requantized weights (`--weights-change`):** Because different weight quantizations legitimately pick different tokens of comparable quality, early divergence is reported without gating, and the gate instead verifies that mean negative log-likelihood on a fixed paragraph stays within `1.05x` of the reference run.

---

## 7. Published speed tables (`sparkdash`)

Use `sparkdash` whenever you plan to publish numbers or compare against external results. Other workload classes use `benchlib`'s own corpora and gates for internal A/B comparisons and are not directly comparable to outside tables.

`sparkdash` is a verbatim port of sparkDash's decode and prefill benchmarks (`benchlib/workloads/sparkdash_protocol.py`, pinned to commit `3e6d4ef`). Automated tests (`benchlib/tests/test_workload_sparkdash.py`) verify every prompt, request body, warm-up, repeat count, and rate formula against fixtures captured directly from sparkDash (`tests/fixtures/sparkdash_capture.mjs`).

- **Decode:** Greedy (`temperature=0`), thinking disabled, output forced to 400 tokens, across four prompt types (`structured`, `prose`, `code`, `json`) at concurrency 1, 2, 4, and 8 (one wave per level). Reports aggregate tok/s, per-request tok/s, and TTFT.
- **Prefill:** Salted cold prompts from 4k to 128k tokens (3, 2, or 1 repeats depending on length), reporting the median-rate sample's token count, prefill tok/s (adjusted for calibrated request overhead), and TTFT.
- **Decode at depth** *(benchlib addition, labeled separately)*: Single-stream decode of the prose prompt appended after salted filler at each prefill size.
- **Endpoint and provenance:** Connects directly to the engine's OpenAI endpoint with no proxy in between. Every rendered table carries a provenance line (`benchlib report`) detailing hardware, image/engine, KV dtype, context window, and speculative decoding configuration.

Protocol constants are intentionally frozen. Changing them requires re-capturing fixtures from a newer sparkDash commit and bumping the workload class version.

---

## 8. Model fidelity (`benchlib fidelity`)

The fidelity workflow (`benchlib fidelity`) measures how closely an optimized or quantized serving stack matches the model's original published weights. Rather than enforcing hard pass/fail cutoffs, it reports paired metrics with confidence intervals and self-consistency noise floors:

- **Original-weight reference pack:** Built once per model from the unmodified published checkpoint.
- **Serving-path evaluation:** Candidates are always scored live through the inference server under test, never offline against raw weights.
- **Three measurement layers:**
  1. *Distribution:* Teacher-forced KL divergence, top-token agreement, and perplexity ratio on a frozen held-out prompt set.
  2. *Behavior:* Greedy trajectory agreement and per-item task flips.
  3. *Task recovery:* Quality-gate task scorers paired item-by-item.
- **Clustered statistics and noise floors:** Bootstrap CIs resample at the unit of dependence (sequences for token metrics, items for tasks), with McNemar's exact test for discordant task items. Each layer is read against reference-vs.-reference floors (a repeat run and a concurrency-shifted run).
- **Calibration hygiene:** `benchlib fidelity init --calibration <file>` checks for and rejects any overlap between evaluation prompts and quantization calibration data.
- **Cryptographic pinning:** Prompts, reference logprobs, and task datasets are pinned by SHA-256, and vendored scorers cite their upstream commits.
