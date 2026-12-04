"""``quality-gate --scorer fidelity``: fidelity distribution and trajectory layers.

Everything is token-level against a **reference pack** (``benchlib.fidelity.pack``)
named by ``BENCHLIB_FIDELITY_PACK``. A pack holds the frozen prompt set, the
reference model's own greedy continuations as token ids (``sequences``), and the
reference's top-K ``prompt_logprobs`` on those sequences (``reference``). Three
arms:

* ``generate`` (reference model only): render each prompt with the served chat
  template (``/tokenize``, tools and the prompt's thinking switch included),
  generate greedily on ``/v1/completions`` from those token ids, and keep the
  generated ids (``return_tokens_as_token_ids``). Wikitext-2 is tokenized here
  too. Output: ``sequences.jsonl.gz`` in the run directory, promoted into the
  pack by ``python3.11 -m benchlib.fidelity pack add-sequences``.
* ``logprobs``: teacher-forced scoring. Each pack sequence is sent as token ids
  with ``prompt_logprobs = K`` and ``max_tokens = 1``; the scored positions
  are the generated tokens of chat sequences and the second half of each
  512-token Wikitext chunk (llama.cpp's rule), or positions from 256 on for
  the long chunks. Raw top-K maps go to ``logprobs.jsonl.gz``; when the pack has
  a reference, per-position metrics against it go to ``fidelity_rows.jsonl.gz``
  and the receipt's results carry the llama.cpp-style summary, per-kind and
  per-position breakdowns and sequence-clustered CIs.
* ``trajectory`` (Unsloth's check): greedy 32-token continuations of every chat
  prompt compared with the reference's first 32 generated tokens: the share of
  exact matches and the mean common-prefix length. Each continuation (token ids
  and text) is kept in ``trajectory.jsonl.gz`` so two runs can be compared
  prompt by prompt (``python3.11 -m benchlib.fidelity compare-trajectory``).

Every request carries a fresh ``cache_salt`` so nothing is served from another
request's prefix cache (cached and recomputed prefixes differ numerically).
Requests are token ids, so the reference and candidates see byte-identical
inputs without depending on either server's tokenizer or template beyond the
reference's ``generate`` step. ``BENCHLIB_FIDELITY_TOPK`` (default 20, vLLM's
default ``--max-logprobs``) sets K; it is recorded, and arms compared with each
other must use the same K.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path

from benchlib.fidelity import metrics as M
from benchlib.fidelity import pack as P
from benchlib.evals.runner import _cell, _fan_out

MODES = ("generate", "logprobs", "trajectory")
ENV_PACK = "BENCHLIB_FIDELITY_PACK"
ENV_TOPK = "BENCHLIB_FIDELITY_TOPK"
TRAJECTORY_TOKENS = 32
TIMEOUT_S = 1800.0


def _salt() -> str:
    """A fresh vLLM ``cache_salt`` per request: no fidelity request may reuse KV
    computed by another request. With prefix caching on, the GLM reference's
    repeat of its 8,192-token chunks hit the previous run's cache and moved by
    KLD 0.0098 while uncached sequences were bit-stable (2026-11-13)."""
    return secrets.token_hex(16)


def _post(target, path, body):
    t0 = time.perf_counter()
    try:
        status, out = target.raw_post(path, body, timeout=TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 — recorded per item
        return None, f"{type(exc).__name__}: {exc}", 0.0
    ms = (time.perf_counter() - t0) * 1000.0
    if status != 200 or not isinstance(out, dict):
        return None, f"HTTP {status}: {str(out)[:300]}", ms
    return out, None, ms


def _ids_from_logprobs(choice) -> list:
    toks = ((choice.get("logprobs") or {}).get("tokens")) or []
    out = []
    for t in toks:
        if not str(t).startswith("token_id:"):
            raise ValueError(f"expected token_id:N tokens, got {t!r}")
        out.append(int(str(t).split(":", 1)[1]))
    return out


class _Progress:
    def __init__(self, label, total):
        self.label, self.total, self.done = label, total, 0
        self.lock = threading.Lock()

    def tick(self, cid, err=None):
        with self.lock:
            self.done += 1
            if err or self.done % 10 == 0 or self.done == self.total:
                print(f"[fidelity {self.label}] {self.done}/{self.total} {cid}"
                      + (f" error={err[:100]}" if err else ""),
                      file=sys.stderr, flush=True)


def _gz_writer(path):
    fp = gzip.open(path, "wt", encoding="utf-8")
    lock = threading.Lock()

    def write(rec):
        with lock:
            fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return fp, write


def _generate(run, target, model, pack, workers, cells, samples):
    prompts = pack.prompts()
    out_path = Path(run.dir_path) / "sequences.jsonl.gz"
    fp, write = _gz_writer(out_path)
    prog = _Progress("generate", len(prompts) + 1)

    def one(p):
        cid = f"fidelity.generate.{p['id']}"
        tok_body = {"model": model, "messages": p["messages"],
                    "add_generation_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": bool(p["thinking"])}}
        if p.get("tools"):
            tok_body["tools"] = p["tools"]
        tok, err, _ = _post(target, "/tokenize", tok_body)
        gen, ms, finish = [], 0.0, None
        if not err:
            prompt_ids = [int(t) for t in tok["tokens"]]
            out, err, ms = _post(target, "/v1/completions", {
                "model": model, "prompt": prompt_ids, "max_tokens": p["max_tokens"],
                "temperature": 0.0, "seed": 0, "logprobs": 1,
                "return_tokens_as_token_ids": True, "skip_special_tokens": False,
                "cache_salt": _salt()})
            if not err:
                choice = out["choices"][0]
                finish = choice.get("finish_reason")
                try:
                    gen = _ids_from_logprobs(choice)
                except ValueError as exc:
                    err = str(exc)
                if not err:
                    write({"id": p["id"], "kind": p["kind"], "source": p["source"],
                           "ids": prompt_ids + gen, "score_from": len(prompt_ids),
                           "score_to": len(prompt_ids) + len(gen),
                           "finish_reason": finish, "chat": True})
        prog.tick(cid, err)
        cells.append(_cell(run.run_id, cid, "generate", [err] if err else [],
                           {"item": p["id"], "scorer": {
                               "ok": not err, "kind": p["kind"],
                               "generated": len(gen), "finish_reason": finish,
                               "ms": round(ms, 1)}}))
        return err
    errs = _fan_out(one, prompts, workers)
    # Wikitext-2: tokenized once by the reference's tokenizer, chunked like llama.cpp.
    tok, err, _ = _post(target, "/tokenize", {"model": model, "prompt": P.wikitext(),
                                              "add_special_tokens": False})
    wiki = 0
    if not err:
        ids = [int(t) for t in tok["tokens"]]
        smoke = pack.manifest.get("smoke") or {}
        for rec in P.wiki_sequences(ids, smoke.get("wiki_chunks"), smoke.get("long_chunks")):
            write(rec)
            wiki += 1
    prog.tick("fidelity.generate.wikitext", err)
    cells.append(_cell(run.run_id, "fidelity.generate.wikitext", "generate",
                       [err] if err else [],
                       {"item": "wikitext", "scorer": {"ok": not err,
                                                       "sequences": wiki}}))
    fp.close()
    n_err = sum(1 for e in errs if e) + (1 if err else 0)
    return {"generate": {"prompts": len(prompts), "wikitext_sequences": wiki,
                         "errors": n_err, "passed": len(prompts) - n_err + (0 if err else 1),
                         "total": len(prompts) + 1,
                         "file": out_path.name,
                         "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}}


def _logprobs(run, target, model, pack, workers, cells, samples, top_k):
    seqs = pack.sequences()
    ref = pack.reference_index()
    raw_path = Path(run.dir_path) / "logprobs.jsonl.gz"
    rows_path = Path(run.dir_path) / "fidelity_rows.jsonl.gz"
    raw_fp, write_raw = _gz_writer(raw_path)
    rows_fp, write_rows = (_gz_writer(rows_path) if ref else (None, None))
    prog = _Progress("logprobs", len(seqs))
    scored = []
    lock = threading.Lock()

    def one(s):
        cid = f"fidelity.logprobs.{s['id']}"
        out, err, ms = _post(target, "/v1/completions", {
            "model": model, "prompt": s["ids"], "max_tokens": 1,
            "temperature": 0.0, "prompt_logprobs": top_k, "cache_salt": _salt()})
        payload = {"ok": not err, "kind": s["kind"]}
        if not err:
            plp = out["choices"][0].get("prompt_logprobs")
            if not isinstance(plp, list) or len(plp) != len(s["ids"]):
                err = f"prompt_logprobs length {len(plp or [])} != {len(s['ids'])}"
        if not err:
            pos = list(range(s["score_from"], s["score_to"]))
            maps = [M._norm(plp[i]) for i in pos]
            write_raw({"id": s["id"], "top_k": top_k,
                       "pos": [[[t, round(lp, 6)] for t, lp in m.items()] for m in maps]})
            if ref:
                rref = ref.get(s["id"])
                if rref is None or len(rref) != len(pos):
                    err = "sequence missing from the pack's reference"
                else:
                    rows = []
                    for i, (p, m, r) in enumerate(zip(pos, maps, rref)):
                        row = M.position(r, m, s["ids"][p], top_k)
                        row["pos"] = p - (s["score_from"] if s.get("chat") else 0)
                        rows.append(row)
                    write_rows({"id": s["id"], "kind": s["kind"], "rows": rows})
                    with lock:
                        scored.append({"id": s["id"], "kind": s["kind"], "rows": rows})
                    n = len(rows)
                    payload.update({"tokens": n,
                                    "kld_mean": sum(r["kl"] for r in rows) / n if n else None,
                                    "same_top": (sum(r["same_top"] for r in rows) / n
                                                 if n else None)})
        payload["ok"] = not err
        prog.tick(cid, err)
        cells.append(_cell(run.run_id, cid, "logprobs", [err] if err else [],
                           {"item": s["id"], "scorer": {**payload, "ms": round(ms, 1)}}))
        return err
    errs = _fan_out(one, seqs, workers)
    raw_fp.close()
    if rows_fp:
        rows_fp.close()
    result = {"sequences": len(seqs), "errors": sum(1 for e in errs if e),
              "passed": sum(1 for e in errs if not e), "total": len(seqs),
              "top_k": top_k, "against_reference": bool(ref),
              "raw_file": raw_path.name,
              "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest()}
    if ref and scored:
        scored.sort(key=lambda s: s["id"])
        chat = [s for s in scored if not s["kind"].startswith("wikitext")]
        result["overall"] = M.summarize(scored)
        result["overall"]["ci95"] = M.bootstrap(scored)
        result["chat"] = M.summarize(chat)
        result["chat"]["ci95"] = M.bootstrap(chat)
        for name in ("wikitext", "wikitext-long"):
            part = [s for s in scored if s["kind"] == name]
            if part:
                result[name] = M.summarize(part)
                result[name]["ci95"] = M.bootstrap(part)
        result["by_kind"] = {k: {kk: v[kk] for kk in ("tokens", "kld_mean", "same_top",
                                                     "ppl_ratio", "kld_pct")}
                             for k, v in M.by_group(scored, lambda s: s["kind"]).items()}
        result["by_position_long"] = M.by_position(
            [s for s in scored if s["kind"] == "wikitext-long"])
        result["rows_file"] = rows_path.name
    return {"logprobs": result}


def _trajectory(run, target, model, pack, workers, cells, samples):
    seqs = [s for s in pack.sequences() if s.get("chat")]
    prog = _Progress("trajectory", len(seqs))
    out_rows = []
    lock = threading.Lock()
    # Every prompt's continuation (token ids and text), so two runs can be
    # compared prompt by prompt (``benchlib.fidelity compare-trajectory``).
    traj_path = Path(run.dir_path) / "trajectory.jsonl.gz"
    traj_fp, write_traj = _gz_writer(traj_path)

    def one(s):
        cid = f"fidelity.trajectory.{s['id']}"
        ref_gen = s["ids"][s["score_from"]:s["score_to"]][:TRAJECTORY_TOKENS]
        out, err, ms = _post(target, "/v1/completions", {
            "model": model, "prompt": s["ids"][:s["score_from"]],
            "max_tokens": TRAJECTORY_TOKENS, "temperature": 0.0, "seed": 0,
            "logprobs": 1, "return_tokens_as_token_ids": True, "cache_salt": _salt(),
            "skip_special_tokens": False})
        payload = {"kind": s["kind"]}
        gen, text, finish = None, None, None
        if not err:
            try:
                choice = out["choices"][0]
                text, finish = choice.get("text"), choice.get("finish_reason")
                gen = _ids_from_logprobs(choice)[:TRAJECTORY_TOKENS]
            except ValueError as exc:
                err = str(exc)
        write_traj({"id": s["id"], "kind": s["kind"], "ids": gen, "text": text,
                    "finish_reason": finish, "error": err})
        if not err:
            prefix = 0
            for a, b in zip(gen, ref_gen):
                if a != b:
                    break
                prefix += 1
            # A reference that stopped early (EOS within 32 tokens) must be
            # matched including the stop; one cut by its own length limit is
            # compared over the tokens it has.
            stopped = (s.get("finish_reason") == "stop"
                       and len(ref_gen) < TRAJECTORY_TOKENS)
            exact = (gen == ref_gen if stopped
                     else gen[:len(ref_gen)] == ref_gen)
            payload.update({"exact": exact, "common_prefix": prefix,
                            "compared": len(ref_gen)})
            with lock:
                out_rows.append(payload)
        payload["ok"] = bool(not err and payload.get("exact"))
        prog.tick(cid, err)
        cells.append(_cell(run.run_id, cid, "trajectory", [err] if err else [],
                           {"item": s["id"], "scorer": {**payload, "ms": round(ms, 1)}}))
        return err
    errs = _fan_out(one, seqs, workers)
    traj_fp.close()
    n = len(out_rows)
    by_kind = {}
    for r in out_rows:
        k = by_kind.setdefault(r["kind"], [0, 0, 0])
        k[0] += 1
        k[1] += r["exact"]
        k[2] += r["common_prefix"]
    return {"trajectory": {
        "prompts": len(seqs), "errors": sum(1 for e in errs if e),
        "passed": sum(1 for r in out_rows if r["exact"]), "total": len(seqs),
        "tokens": TRAJECTORY_TOKENS,
        "exact_rate": sum(r["exact"] for r in out_rows) / n if n else None,
        "mean_common_prefix": sum(r["common_prefix"] for r in out_rows) / n if n else None,
        "by_kind": {k: {"prompts": v[0], "exact_rate": v[1] / v[0],
                        "mean_common_prefix": v[2] / v[0]}
                    for k, v in sorted(by_kind.items())},
        "continuations_file": traj_path.name,
        "continuations_sha256": hashlib.sha256(traj_path.read_bytes()).hexdigest()}}


def run_scorer(run, target, model, modes, workers, cells, samples, *,
               policy=None, prior=None, journal=None, options=None):
    if prior:
        raise ValueError("--fill-from is not supported by the fidelity scorer; rerun")
    if not run.dir_path:
        raise ValueError("the fidelity scorer needs a run directory (--out-dir)")
    pack_dir = os.environ.get(ENV_PACK)
    if not pack_dir:
        raise ValueError(f"set {ENV_PACK} to a fidelity reference pack directory")
    pack = P.Pack(pack_dir)
    top_k = int(os.environ.get(ENV_TOPK) or P.DEFAULT_TOP_K)
    Path(run.dir_path).mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in modes:
        if mode == "generate":
            results.update(_generate(run, target, model, pack, workers, cells, samples))
        elif mode == "logprobs":
            results.update(_logprobs(run, target, model, pack, workers, cells,
                                     samples, top_k))
        elif mode == "trajectory":
            results.update(_trajectory(run, target, model, pack, workers, cells, samples))
    return results, {
        "source": "benchlib fidelity (llama.cpp KLD statistics, Unsloth "
                  "32-token greedy trajectories, Miller clustered CIs)",
        "pack": pack.identity(), "top_k": top_k,
        "trajectory_tokens": TRAJECTORY_TOKENS,
        "wiki_chunk": P.WIKI_CHUNK, "long_tokens": P.LONG_TOKENS}
