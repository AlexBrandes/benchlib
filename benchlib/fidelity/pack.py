"""Reference packs: what a model's original weights produced, frozen once.

A pack directory (default ``<runtime>/fidelity/packs/<pack_id>/``)::

    manifest.json         pack id, protocol, model, reference provenance, hashes
    prompts.jsonl         the frozen prompt set (benchlib.fidelity.prompts)
    sequences.jsonl.gz    token ids per sequence (reference greedy continuations
                          of every prompt, plus Wikitext-2 chunks) and the
                          scored span [score_from, score_to)
    reference.jsonl.gz    the reference's top-K prompt_logprobs at every scored
                          position (from a ``fidelity`` ``logprobs`` run)
    floor/                noise-floor runs: the reference scored against itself

Build order: ``init`` (prompts) -> reference ``generate`` run ->
``add-sequences`` -> reference ``logprobs`` run -> ``add-reference`` -> a second
reference ``logprobs`` run (different batch/concurrency) scored against the pack
is the distribution noise floor. Every step records the source run id and file
hash in the manifest; nothing in a pack is edited after ``add-reference``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import time
from pathlib import Path

from benchlib.corpus.builder import default_runtime_dir
from benchlib.fidelity import prompts as PR
from benchlib.corpus import evals as E

#: Recorded in every reference pack and checked on load; changing it would
#: orphan existing packs.
PROTOCOL = "fidelity-v1"
DEFAULT_TOP_K = 20
WIKI_CHUNK = PR.WIKI_CHUNK
LONG_TOKENS = PR.LONG_TOKENS
LONG_SCORE_FROM = 256
wikitext = PR.wikitext


def default_dir(pack_id: str) -> Path:
    return Path(default_runtime_dir()) / "fidelity" / "packs" / pack_id


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wiki_sequences(ids: list, max_chunks: int | None = None,
                   max_long: int | None = None) -> list:
    """llama.cpp chunking (consecutive ``WIKI_CHUNK`` windows, second half
    scored) plus ``PR.LONG_CHUNKS`` consecutive long windows from the start.
    The limits exist for smoke packs only; a real pack uses every chunk."""
    out = []
    n_chunks = len(ids) // WIKI_CHUNK
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    for c in range(n_chunks):
        out.append({"id": f"wikitext-{c:04d}", "kind": "wikitext", "source": "wikitext2",
                    "ids": ids[c * WIKI_CHUNK:(c + 1) * WIKI_CHUNK],
                    "score_from": WIKI_CHUNK // 2, "score_to": WIKI_CHUNK, "chat": False})
    n_long = min(PR.LONG_CHUNKS, len(ids) // LONG_TOKENS)
    if max_long is not None:
        n_long = min(n_long, max_long)
    for c in range(n_long):
        out.append({"id": f"wikitext-long-{c:02d}", "kind": "wikitext-long",
                    "source": "wikitext2",
                    "ids": ids[c * LONG_TOKENS:(c + 1) * LONG_TOKENS],
                    "score_from": LONG_SCORE_FROM, "score_to": LONG_TOKENS,
                    "chat": False})
    return out


class Pack:
    def __init__(self, path):
        self.dir = Path(path)
        self.manifest_path = self.dir / "manifest.json"
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"{self.dir}: not a fidelity pack (no manifest.json)")
        self.manifest = json.loads(self.manifest_path.read_text())
        self._seqs = None

    # -- reading ------------------------------------------------------------
    def prompts(self) -> list:
        path = self.dir / "prompts.jsonl"
        self._check("prompts", path)
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]

    def sequences(self) -> list:
        if self._seqs is None:
            path = self.dir / "sequences.jsonl.gz"
            if not path.exists():
                raise FileNotFoundError(f"{path}: run a reference generate and add-sequences")
            self._check("sequences", path)
            with gzip.open(path, "rt", encoding="utf-8") as f:
                self._seqs = [json.loads(l) for l in f if l.strip()]
        return self._seqs

    def reference_index(self) -> dict | None:
        """{sequence id: [ {token: logprob} per scored position ]} or None."""
        path = self.dir / "reference.jsonl.gz"
        if not path.exists():
            return None
        self._check("reference", path)
        out = {}
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                out[rec["id"]] = [{int(t): float(lp) for t, lp in pos} for pos in rec["pos"]]
        return out

    def identity(self) -> dict:
        m = self.manifest
        return {"pack_id": m["pack_id"], "protocol": m["protocol"],
                "model": m.get("model"), "files": m.get("files", {}),
                "reference_runs": m.get("reference_runs", {})}

    def _check(self, key, path):
        want = (self.manifest.get("files") or {}).get(key)
        if want and _sha(path) != want:
            raise ValueError(f"{path}: sha256 differs from the pack manifest")

    # -- building -----------------------------------------------------------
    def _save(self):
        self.manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1) + "\n")

    def add_sequences(self, run_dir, run_id: str):
        if (self.dir / "reference.jsonl.gz").exists():
            raise ValueError("pack already has a reference; sequences are frozen")
        src = Path(run_dir) / "sequences.jsonl.gz"
        with gzip.open(src, "rt", encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        order = {p["id"]: i for i, p in enumerate(self.prompts())}
        missing = sorted(set(order) - {r["id"] for r in recs})
        if missing:
            raise ValueError(f"{len(missing)} prompts have no sequence (e.g. {missing[:3]}); "
                             "rerun generate for them before freezing the pack")
        recs.sort(key=lambda r: (order.get(r["id"], len(order)), r["id"]))
        dst = self.dir / "sequences.jsonl.gz"
        with gzip.open(dst, "wt", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        self.manifest.setdefault("files", {})["sequences"] = _sha(dst)
        self.manifest.setdefault("reference_runs", {})["generate"] = run_id
        self.manifest["sequence_counts"] = {
            k: sum(1 for r in recs if r["kind"] == k) for k in sorted({r["kind"] for r in recs})}
        self.manifest["scored_tokens"] = sum(r["score_to"] - r["score_from"] for r in recs)
        self._save()

    def add_reference(self, run_dir, run_id: str, top_k: int):
        if (self.dir / "reference.jsonl.gz").exists():
            raise ValueError("pack already has a reference")
        src = Path(run_dir) / "logprobs.jsonl.gz"
        ids = {s["id"] for s in self.sequences()}
        with gzip.open(src, "rt", encoding="utf-8") as f:
            got = {json.loads(l)["id"] for l in f if l.strip()}
        if got != ids:
            raise ValueError(f"reference run covers {len(got)} of {len(ids)} sequences")
        dst = self.dir / "reference.jsonl.gz"
        shutil.copyfile(src, dst)
        self.manifest.setdefault("files", {})["reference"] = _sha(dst)
        self.manifest["reference_runs"]["logprobs"] = run_id
        self.manifest["top_k"] = top_k
        self._save()

    def reset_reference(self, reason: str):
        """Archive a reference that no candidate has used yet (e.g. a protocol
        fix before first use); the archive and the reason stay in the pack."""
        src = self.dir / "reference.jsonl.gz"
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        dst = self.dir / "superseded" / f"reference-{stamp}.jsonl.gz"
        dst.parent.mkdir(exist_ok=True)
        src.rename(dst)
        self.manifest.setdefault("superseded", []).append({
            "file": str(dst.relative_to(self.dir)), "sha256": self.manifest["files"].pop("reference"),
            "run_id": self.manifest["reference_runs"].pop("logprobs"),
            "floors": self.manifest.pop("floors", None), "reason": reason, "at": stamp})
        self._save()

    def add_floor(self, run_id: str, label: str, summary: dict):
        self.manifest.setdefault("floors", {})[label] = {"run_id": run_id, **summary}
        self._save()


def init(pack_dir, *, pack_id: str, model: dict, calibration_checks: list,
         smoke: dict | None = None) -> Pack:
    """Create a pack with the frozen prompt set. ``model``: the original
    weights' identity (``hf_repo``, ``revision``, ``dtype``)."""
    d = Path(pack_dir)
    if (d / "manifest.json").exists():
        raise FileExistsError(f"{d}: pack exists")
    d.mkdir(parents=True, exist_ok=True)
    prompts = PR.build_prompts()
    if smoke:  # a pipeline smoke pack: the first N prompts of each kind
        per = int(smoke["per_kind"])
        prompts = [p for p in prompts if int(p["id"].rsplit("-", 1)[1]) < per]
    PR.write_prompts(d / "prompts.jsonl", prompts)
    manifest = {
        "pack_id": pack_id, "protocol": PROTOCOL, "model": model,
        "prompt_set": PR.PROMPT_SET_ID, "prompt_count": len(prompts),
        "prompt_kinds": {k: v[0] for k, v in PR.KINDS.items()},
        "datasets": E.dataset_receipt(*sorted(k for k in E.FILES if k.startswith("fidelity-"))),
        "calibration_overlap_checks": calibration_checks,
        "smoke": smoke,
        "files": {"prompts": _sha(d / "prompts.jsonl")},
        "reference_runs": {},
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return Pack(d)
