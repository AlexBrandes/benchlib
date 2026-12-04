"""benchlib provenance — manifest envelope build, hash helpers, completeness.

``manifest.json`` is the immutable pre-registration envelope.

- ``build_manifest(run, ...)`` turns a Run (+ pre-registered plan details)
  into a canonical manifest dict bound to a content hash. The manifest is
  written ONCE before any request is sent; ``manifest_sha256`` on the Run
  binds it.
- ``validate_provenance(run_dict) -> (completeness, missing_fields)`` computes
  ``provenance_completeness``: "complete" (every required field present),
  "partial" (some present), "unknown" (none of the required fields present).
- sha256 helpers for bytes/text/file/JSON-canonical content.

Redaction rule (design §6): prompt text, lease tokens, and API keys are NEVER
serialized here — the manifest only carries identities and hashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .model import CACHE_STATES, Run

MANIFEST_SCHEMA_ID = "benchlib.manifest.v2"

# --------------------------------------------------------------------------
# sha256 helpers
# --------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, no ASCII escape."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


# --------------------------------------------------------------------------
# Manifest envelope
# --------------------------------------------------------------------------

def manifest_hash(manifest: dict) -> str:
    """Content hash of a manifest envelope (excludes the 'sha256' key itself)."""
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    return sha256_json(body)


def build_manifest(
    run: Run,
    *,
    arms: list[str] | None = None,
    cells: list[dict] | None = None,
    order_seed: int | None = None,
    reps: int | None = None,
    slos: dict | None = None,
    reps_policy: dict | None = None,
) -> dict:
    """Build the immutable pre-registration manifest envelope for a Run.

    The envelope binds run identity + workload + decision margin + the
    pre-registered plan (arms, cells, order seed, reps, SLOs) and carries its
    own content hash under ``sha256``. Callers must write it to
    ``<run-dir>/manifest.json`` BEFORE sending requests and set
    ``Run.manifest_sha256 = manifest["sha256"]``.

    ``reps_policy`` (benchlib.core.protocol.reps_policy) records WHY the
    planned ``reps`` were allowed — the declared purpose, the minimum it
    owed, the class's inferential minimum, and whether the plan reaches it —
    so a low-rep screen stays readable as a screen later. Runs with no
    planned repetition policy (imported legacy records) omit the key.
    """
    order_seed = order_seed if order_seed is not None else (
        run.workload.seed if run.workload is not None else None)
    manifest: dict[str, Any] = {
        "schema_id": MANIFEST_SCHEMA_ID,
        "run_id": run.run_id,
        "created_utc": run.created_utc,
        "purpose": run.purpose,
        "host": run.host.to_json() if run.host is not None else None,
        "model": run.model.to_json() if run.model is not None else None,
        "engine": run.engine.to_json() if run.engine is not None else None,
        "gateway": run.gateway.to_json() if run.gateway is not None else None,
        "workload": run.workload.to_json() if run.workload is not None else None,
        "decision_margin": (
            run.decision_margin.to_json() if run.decision_margin is not None else None),
        "arms": arms,
        "cells": cells,
        "order_seed": order_seed,
        "reps": reps,
        "slos": slos,
        "notes": list(run.notes) if run.notes else [],
    }
    if reps_policy is not None:
        # additive: manifests written before this field keep their own hashes
        manifest["reps_policy"] = reps_policy
    manifest["sha256"] = manifest_hash(manifest)
    return manifest


def write_manifest(manifest: dict, dir_path: str | Path) -> Path:
    """Write manifest.json into a run dir; refuses to overwrite (immutable)."""
    d = Path(dir_path)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "manifest.json"
    if path.exists():
        raise FileExistsError(
            f"{path} already exists — manifests are immutable pre-registration "
            "records; never rewrite them")
    if manifest.get("sha256") != manifest_hash(manifest):
        raise ValueError("manifest sha256 does not match its content")
    path.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return path


def verify_manifest(path: str | Path) -> bool:
    """True iff the manifest file's embedded sha256 matches its content."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    return manifest.get("sha256") == manifest_hash(manifest)


# --------------------------------------------------------------------------
# Provenance completeness
# --------------------------------------------------------------------------

# Dotted paths required for a run to count as fully provenanced. Gateway.*
# fields are NOT required (direct-engine runs legitimately have no gateway);
# an absent gateway object simply contributes no missing leaves beyond
# nothing. Importers never invent values: missing fields stay NULL and show
# up in `missing_fields`.
REQUIRED_PROVENANCE: tuple[str, ...] = (
    "run_id",
    "created_utc",
    "purpose",
    "manifest_sha256",
    "host.host_id",
    "host.platform",
    "host.gpu",
    "host.memory_gb",
    "host.os_build",
    "model.requested_id",
    "model.resolved_id",
    "model.sha256",
    "engine.name",
    "engine.revision",
    "engine.config_sha256",
    "engine.timing_source",
    "workload.workload_class",
    "workload.workload_version",
    "workload.corpus_id",
    "workload.corpus_sha256",
    "workload.cache_state",
)


def _present(run: dict, dotted: str) -> bool:
    cur: Any = run
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    if cur is None:
        return False
    if isinstance(cur, str) and cur.strip() == "":
        return False
    return True


def _manifest_cache_states_present(run: dict) -> bool:
    """Resolve a multi-state workload only from its bound, immutable plan."""
    if not run.get("dir_path") or not run.get("manifest_sha256"):
        return False
    try:
        manifest = json.loads(
            (Path(run["dir_path"]) / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False
        if (manifest.get("sha256") != run["manifest_sha256"]
                or manifest_hash(manifest) != run["manifest_sha256"]
                or manifest.get("run_id") != run.get("run_id")
                or manifest.get("workload") != run.get("workload")):
            return False
        cells = manifest.get("cells")
        return isinstance(cells, list) and bool(cells) and all(
            isinstance(cell, dict)
            and isinstance(cell.get("cache_state"), str)
            and cell["cache_state"] in CACHE_STATES
            and cell["cache_state"] != "unknown"
            for cell in cells)
    except (OSError, ValueError, TypeError):
        return False


def validate_provenance(run_dict: dict) -> tuple[str, list[str]]:
    """Compute provenance_completeness for a run record dict.

    Returns ``(completeness, missing_fields)`` where completeness is
    "complete" (no required field missing), "partial" (at least one present,
    at least one missing), or "unknown" (no required field present at all).
    Accepts either a ``Run.to_json()`` dict or a store row (``*_json`` columns
    are understood as aliases for their object paths).
    A missing run-level cache state may be resolved from every cell in the
    hash-verified manifest at dir_path; historical records are never rewritten.
    """
    run = _normalize_run_dict(run_dict)
    missing = [p for p in REQUIRED_PROVENANCE if not _present(run, p)]
    if ("workload.cache_state" in missing
            and _manifest_cache_states_present(run)):
        missing.remove("workload.cache_state")
    present = len(REQUIRED_PROVENANCE) - len(missing)
    if not missing:
        completeness = "complete"
    elif present == 0:
        completeness = "unknown"
    else:
        completeness = "partial"
    return completeness, missing


def _normalize_run_dict(run_dict: dict) -> dict:
    """Map store-row aliases (host_json/model_json/...) onto object paths."""
    aliases = {
        "host_json": "host",
        "model_json": "model",
        "engine_json": "engine",
        "gateway_json": "gateway",
        "workload_json": "workload",
        "decision_margin_json": "decision_margin",
    }
    out = dict(run_dict)
    for col, obj in aliases.items():
        if col in out and obj not in out:
            value = out[col]
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except (ValueError, TypeError):
                    value = None
            if value == {}:
                value = None  # empty placeholder from importers = absent
            out[obj] = value
    return out
