"""benchlib core data model — single source of truth for record dataclasses.

Stdlib-only.
Every dataclass has to_json()/from_json() round-trips. Nested dataclasses are
serialized as nested JSON objects. ``to_json`` output keys match the dataclass
field names verbatim (including ``*_json`` fields, which hold plain dicts);
``Run``/``Cell``/``Sample`` additionally carry a ``schema_id`` key. ``from_json``
ignores unknown keys (forward-tolerant) and fills missing fields with None.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Literal "enums" (contract: plain string literals, validated at construction)
# ---------------------------------------------------------------------------

CacheState = Literal["cold", "partial", "warm", "unknown"]
Purpose = Literal["baseline", "candidate", "quality", "resource", "exploratory", "screen"]
Verdict = Literal["valid", "invalid", "not-run", "stop"]

CACHE_STATES: frozenset[str] = frozenset(("cold", "partial", "warm", "unknown"))
PURPOSES: frozenset[str] = frozenset(
    ("baseline", "candidate", "quality", "resource", "exploratory", "screen")
)
VERDICTS: frozenset[str] = frozenset(("valid", "invalid", "not-run", "stop"))

# ---------------------------------------------------------------------------
# Schema ids
# ---------------------------------------------------------------------------

SCHEMA_ID_RUN = "benchlib.run.v2"
SCHEMA_ID_CELL = "benchlib.cell.v2"
SCHEMA_ID_SAMPLE = "benchlib.sample.v2"

SCHEMA_VERSION = 3


def _validate_literal(value: Any, allowed: frozenset[str], name: str) -> None:
    if value is None:
        return  # NULL is allowed for importers (never invent values)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(
            f"invalid {name} {value!r}; expected one of {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# JSON codec helpers
# ---------------------------------------------------------------------------

def _encode(value: Any) -> Any:
    """Encode a field value to a JSON-safe object."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Nested identity dataclasses have no custom to_json; plain asdict is
        # not used because it recurses blindly — nested objects DO have
        # to_json where defined (see _CustomJSON classes); for identity
        # dataclasses the field order/name mapping is exact.
        out: dict[str, Any] = {}
        for f in dataclasses.fields(value):  # type: ignore[arg-type]
            out[f.name] = _encode(getattr(value, f.name))
        return out
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    raise TypeError(f"cannot encode {type(value).__name__} to JSON")


def _decode_fields(obj: Any, cls: type, data: dict[str, Any]) -> Any:
    """Build ``cls`` from ``data``: unknown keys ignored, missing keys -> None."""
    known = {f.name: f for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        if name in data:
            kwargs[name] = data[name]
        elif _has_default(f):
            continue
        else:
            kwargs[name] = None
    return cls(**kwargs)


def _has_default(f: dataclasses.Field) -> bool:
    return (
        f.default is not dataclasses.MISSING
        or f.default_factory is not dataclasses.MISSING  # type: ignore[misc]
    )


# ---------------------------------------------------------------------------
# Identity dataclasses
# ---------------------------------------------------------------------------

@dataclass
class HostIdentity:
    host_id: str | None = None
    platform: str | None = None  # "mac" | "linux"
    gpu: str | None = None
    memory_gb: int | None = None
    os_build: str | None = None
    power_mode: str | None = None
    extra: dict | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "HostIdentity":
        return _decode_fields(None, cls, data)


@dataclass
class ModelIdentity:
    requested_id: str | None = None
    resolved_id: str | None = None
    path: str | None = None
    sha256: str | None = None
    revision: str | None = None
    dtype: str | None = None
    quantization: str | None = None
    tokenizer_class: str | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "ModelIdentity":
        return _decode_fields(None, cls, data)


@dataclass
class EngineIdentity:
    name: str | None = None
    revision: str | None = None
    dirty: bool | None = None
    config_sha256: str | None = None
    timing_source: str | None = None
    flags: dict | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "EngineIdentity":
        return _decode_fields(None, cls, data)


@dataclass
class GatewayIdentity:
    url: str | None = None
    config_sha256: str | None = None
    lease_owner: str | None = None
    lease_acquired_utc: str | None = None
    lease_drain_ms: int | None = None
    route_id: str | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "GatewayIdentity":
        return _decode_fields(None, cls, data)


@dataclass
class WorkloadIdentity:
    workload_class: str | None = None
    workload_version: str | None = None
    corpus_id: str | None = None
    corpus_sha256: str | None = None
    fixture_ids: list | None = None
    context_bucket: str | None = None
    output_target: int | None = None
    cache_state: str | None = None
    concurrency: int | None = None
    temperature: float | None = None
    seed: int | None = None
    prompt_namespace: str | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "WorkloadIdentity":
        return _decode_fields(None, cls, data)


@dataclass
class DecisionMargin:
    primary_metric: str | None = None
    direction: str | None = None
    required_delta_pct: float | None = None
    ci_lower_pct: float | None = None
    tail_reg_pct: float | None = None
    quality_reg_pp: float | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "DecisionMargin":
        return _decode_fields(None, cls, data)


# ---------------------------------------------------------------------------
# Record dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Run:
    run_id: str | None = None
    schema_version: int = SCHEMA_VERSION
    created_utc: str | None = None
    purpose: str | None = None
    host: HostIdentity | None = None
    model: ModelIdentity | None = None
    engine: EngineIdentity | None = None
    gateway: GatewayIdentity | None = None
    workload: WorkloadIdentity | None = None
    decision_margin: DecisionMargin | None = None
    manifest_sha256: str | None = None
    verdict: str | None = None
    provenance_completeness: str | None = None  # "complete" | "partial" | "unknown"
    receipt_path: str | None = None
    dir_path: str | None = None
    settings: dict | None = None  # automatic engine/launch-config snapshot
    settings_source: str | None = None  # "gateway-config:<dep>" | "process-args:ps" | ...
    notes: list = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_literal(self.purpose, PURPOSES, "purpose")
        _validate_literal(self.verdict, VERDICTS, "verdict")

    def to_json(self) -> dict:
        out = _encode(self)
        out["schema_id"] = SCHEMA_ID_RUN
        return out

    @classmethod
    def from_json(cls, data: dict) -> "Run":
        obj = _decode_fields(None, cls, data)
        for name, sub in (
            ("host", HostIdentity),
            ("model", ModelIdentity),
            ("engine", EngineIdentity),
            ("gateway", GatewayIdentity),
            ("workload", WorkloadIdentity),
            ("decision_margin", DecisionMargin),
        ):
            value = getattr(obj, name)
            if isinstance(value, dict):
                setattr(obj, name, sub.from_json(value))
        return obj


@dataclass
class Cell:
    run_id: str | None = None
    cell_id: str | None = None
    arm: str | None = None
    cache_state: str | None = None
    context_bucket: str | None = None
    output_target: int | None = None
    concurrency: int | None = None
    order_seed: int | None = None
    rep_index: int | None = None
    is_warmup: bool = False
    verdict: str | None = None
    invalid_reason: str | None = None
    cell_json: dict | None = None

    def __post_init__(self) -> None:
        _validate_literal(self.cache_state, CACHE_STATES, "cache_state")
        _validate_literal(self.verdict, VERDICTS, "verdict")

    def to_json(self) -> dict:
        out = _encode(self)
        out["schema_id"] = SCHEMA_ID_CELL
        return out

    @classmethod
    def from_json(cls, data: dict) -> "Cell":
        return _decode_fields(None, cls, data)


@dataclass
class Sample:
    run_id: str | None = None
    cell_id: str | None = None
    sample_idx: int | None = None
    request_key: str | None = None
    started_utc: str | None = None
    status: str | None = None
    timing_source: str | None = None
    queue_ms: float | None = None
    ttft_ms: float | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    total_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    new_prefill_tokens: int | None = None
    cold_prefill_tps: float | None = None
    cached_prefill_tps: float | None = None
    decode_tps: float | None = None
    engagement_json: dict | None = None
    correctness_json: dict | None = None
    output_sha256: str | None = None
    client_json: dict | None = None

    def to_json(self) -> dict:
        out = _encode(self)
        out["schema_id"] = SCHEMA_ID_SAMPLE
        return out

    @classmethod
    def from_json(cls, data: dict) -> "Sample":
        return _decode_fields(None, cls, data)


@dataclass
class Fixture:
    corpus_id: str | None = None
    fixture_id: str | None = None
    sha256: str | None = None
    token_count: int | None = None
    tokenizer_class: str | None = None
    source_path: str | None = None
    source_sha256: str | None = None
    tier: str | None = None
    bucket_json: dict | None = None

    def to_json(self) -> dict:
        return _encode(self)

    @classmethod
    def from_json(cls, data: dict) -> "Fixture":
        return _decode_fields(None, cls, data)
