"""benchlib.core.options — the options a workload run reads.

``RunOptions`` carries every option ``benchlib run`` can set. Workloads read it
through ``benchlib.workloads.runner.opt``, which treats ``None`` as unset, so a
field left at ``None`` means "use the workload's default". Keys that are not
fields (plugin or caller-specific options) go to ``extra`` and stay readable
as attributes.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

__all__ = ["RunOptions"]


@dataclass
class RunOptions:
    # common
    purpose: str | None = None
    profile: str | None = None
    model: str | None = None
    contexts: list[str] | None = None
    cache_states: list[str] | None = None
    concurrency: list[str] | None = None
    reps: int | None = None
    arm: list[str] | None = None
    seed: int | None = None
    temperature: float | None = None
    output_target: int | None = None
    corpus_id: str | None = None
    decision_margin: dict | None = None
    # ladder / spec-decode / agent-turns
    content_kinds: list[str] | None = None
    prompt_namespace: str | None = None
    transcript_jsonl: str | None = None
    # sparkdash
    sizes: list[str] | None = None
    phases: list[str] | None = None
    decode_types: list[str] | None = None
    # correctness
    reference_run: str | None = None
    residue_sweep: int | None = None
    long_prompt: int | None = None
    leak_check: bool = False
    weights_change: bool = False
    report_only: str | None = None
    # mixed
    background_tokens: int | None = None
    top_p: float | None = None
    structured_outputs: bool = False
    # vision
    vision_modalities: str | None = None
    # quality gate
    scorer: str | None = None
    thinking_policy: dict | None = None
    repeats: int | None = None
    limit: int | None = None
    fill_from: str | None = None
    # quality trial
    arms: str | None = None
    models: str | None = None
    suite: str | None = None
    split: str | None = None
    per_kind: int | None = None
    arm_order: str | None = None
    envelope_seconds: float | None = None
    # storage
    db: str | None = None
    out_dir: str | None = None
    dry_run: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        # Called only for names that are not fields.
        extra = self.__dict__.get("extra") or {}
        if name in extra:
            return extra[name]
        raise AttributeError(name)

    @classmethod
    def from_dict(cls, values: dict) -> "RunOptions":
        known = {f.name for f in fields(cls)} - {"extra"}
        opts = cls(**{k: v for k, v in values.items() if k in known})
        opts.extra.update({k: v for k, v in values.items() if k not in known})
        return opts
