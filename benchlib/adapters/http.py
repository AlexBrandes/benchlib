"""benchlib.adapters.http — HTTP plumbing shared by every target adapter.

An injectable transport (anything with ``request(method, url, headers, body,
timeout) -> TransportResponse``; ``UrllibTransport`` is the stdlib default, tests
pass fakes), secret redaction for error messages and receipts, and the common
error type.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

__all__ = ["REDACTED", "redact", "TransportResponse", "UrllibTransport",
           "TargetError", "url_without_secrets"]

REDACTED = "[redacted]"

_TOKEN_JSON_RE = re.compile(r'("token"\s*:\s*")[^"]*(")')


def redact(text, *secrets) -> str:
    """Scrub lease/API-key secrets from arbitrary text.

    Generic JSON-``token`` fields are always masked; any provided secret
    string is additionally replaced verbatim. Applied to every error
    message the adapter can raise so a token can never escape via logs.
    """
    out = str(text)
    out = _TOKEN_JSON_RE.sub(r"\1" + REDACTED + r"\2", out)
    for secret in secrets:
        if secret:
            out = out.replace(str(secret), REDACTED)
    return out


def _attr(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


# ---------------------------------------------------------------------------
# transport (injectable HTTP layer)
# ---------------------------------------------------------------------------

@dataclass
class TransportResponse:
    """Minimal HTTP response the adapter consumes; fakeable in tests."""
    status: int
    headers: dict = field(default_factory=dict)
    body: bytes = b""

    def __post_init__(self) -> None:
        self.headers = {str(k).lower(): v for k, v in (self.headers or {}).items()}
        if isinstance(self.body, str):
            self.body = self.body.encode("utf-8")

    def json(self):
        return json.loads(self.body.decode("utf-8") or "null")

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class UrllibTransport:
    """Default stdlib transport. ``request`` matches the injectable duck type."""

    def request(self, method: str, url: str, headers: dict | None = None,
                body: bytes | None = None, timeout: float | None = None) -> TransportResponse:
        req = urllib.request.Request(url, data=body,
                                     headers=dict(headers or {}), method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return TransportResponse(resp.status, dict(resp.headers.items()),
                                         resp.read())
        except urllib.error.HTTPError as err:  # non-2xx is a response, not an error
            return TransportResponse(err.code, dict(err.headers.items()), err.read())


class TargetError(RuntimeError):
    """A target request or control call failed (messages pass through redact())."""

    def __init__(self, message: str, status: int | None = None, body: str = ""):
        self.status = status
        self.body = body
        super().__init__(message)


def url_without_secrets(url: str) -> str:
    """Strip userinfo so a URL-embedded key can never serialize."""
    try:
        parts = urllib.parse.urlsplit(url)
        if parts.username or parts.password:
            netloc = parts.hostname or ""
            if parts.port:
                netloc += f":{parts.port}"
            return urllib.parse.urlunsplit(
                (parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        pass
    return url
