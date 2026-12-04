"""benchlib.adapters.chat — OpenAI chat-completions request and reply helpers.

Pure functions shared by the adapters that speak ``/v1/chat/completions``:
building a request body from a cell, reading token usage, extracting the reply
(answer, reasoning trace, tool calls), hashing what the model generated, and
judging a thinking-budget policy against what the reply shows.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from benchlib.adapters.http import _attr
from benchlib.core.profile import DEFAULT_OUTPUT_TARGET

__all__ = ["REQUEST_OPTION_KEYS", "Reply", "chat_request_body", "usage_counts",
           "parse_reply", "thinking_engagement"]

#: Request keys a workload fixture may set on a chat request. Nothing here may
#: change the model, sampling or output length of a cell.
REQUEST_OPTION_KEYS = ("tools", "tool_choice", "chat_template_kwargs", "cache_salt")


def chat_request_body(cell, sample_plan, model: str | None) -> dict:
    """The chat request for one sample of a cell (``sample_plan`` overrides)."""
    prompt = _attr(sample_plan, "prompt", _attr(cell, "prompt"))
    messages = _attr(sample_plan, "messages", _attr(cell, "messages"))
    if prompt is not None and messages is None:
        messages = [{"role": "user", "content": prompt}]
    if not messages:
        raise ValueError("send: sample_plan/cell must carry prompt or messages")
    model = _attr(sample_plan, "model", model)
    if not model:
        raise ValueError("send: model required (target.model or sample_plan.model)")
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": _attr(sample_plan, "max_tokens",
                            _attr(cell, "output_target", DEFAULT_OUTPUT_TARGET)),
        "temperature": _attr(sample_plan, "temperature", _attr(cell, "temperature", 0)) or 0,
    }
    seed = _attr(sample_plan, "seed", _attr(cell, "seed"))
    if seed is not None:
        body["seed"] = seed
    # Fixture-carried request options (e.g. specmix tool schemas and the
    # chat-template thinking switch), whitelisted.
    options = _attr(cell, "request_options")
    if isinstance(options, dict):
        body.update({k: options[k] for k in REQUEST_OPTION_KEYS if k in options})
    # A thinking-budget policy (quality-gate) sends the chat-template switch and
    # sizes max_tokens so the reasoning trace never truncates the answer.
    policy = _attr(cell, "thinking_policy")
    if isinstance(policy, dict) and "thinking" in policy:
        thinking = bool(policy["thinking"])
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
        reserve = int(policy.get("answer_reserve_tokens") or 0)
        budget = int(policy.get("thinking_budget") or 0)
        body["max_tokens"] = max(int(body["max_tokens"] or 0),
                                 reserve + (budget if thinking else 0))
    return body


def usage_counts(usage: dict | None) -> dict:
    """prompt / completion / cached / new-prefill token counts from ``usage``."""
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", usage.get("cached_tokens"))
    prompt = usage.get("prompt_tokens")
    new_prefill = (max(0, prompt - cached)
                   if prompt is not None and cached is not None else None)
    return {"prompt_tokens": prompt, "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": cached, "new_prefill_tokens": new_prefill}


@dataclass
class Reply:
    """What the model generated in one chat completion."""
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)

    def output_bytes(self) -> bytes:
        """The bytes the output hash covers: the answer alone, or answer,
        reasoning trace and tool calls together when there are any."""
        if self.reasoning or self.tool_calls:
            return json.dumps({"content": self.content, "reasoning": self.reasoning,
                               "tool_calls": self.tool_calls},
                              sort_keys=True, ensure_ascii=False).encode("utf-8")
        return self.content.encode("utf-8")

    def output_sha256(self) -> str:
        return hashlib.sha256(self.output_bytes()).hexdigest()


def parse_reply(payload: dict) -> Reply:
    try:
        message = payload["choices"][0]["message"] or {}
    except (KeyError, IndexError, TypeError):
        message = {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    tool_calls = [{"name": ((c or {}).get("function") or {}).get("name"),
                   "arguments": ((c or {}).get("function") or {}).get("arguments")}
                  for c in (message.get("tool_calls") or [])]
    return Reply(content=content if isinstance(content, str) else str(content),
                 reasoning=reasoning if isinstance(reasoning, str) else str(reasoning),
                 tool_calls=tool_calls)


def thinking_engagement(policy: dict, reasoning: str) -> dict:
    """Engagement fields for a thinking-budget policy.

    The policy class is claimed only when the reply proves the requested mode
    (a reasoning trace iff thinking was requested). A model that always writes
    a trace (``reasoning_always``) proves thinking-off by nothing observable,
    so only thinking-on requests are checked for it.
    """
    if policy.get("reasoning_always") and not policy["thinking"]:
        engaged = True
    else:
        engaged = bool(reasoning) == bool(policy["thinking"])
    return {"thinking_observed": bool(reasoning),
            "model_class": (policy.get("class") if engaged
                            else f"mismatch:thinking={'on' if reasoning else 'off'}")}
