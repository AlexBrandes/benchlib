"""Offline HTTP fakes shared by adapter and workload tests."""
from __future__ import annotations

import hashlib
from pathlib import Path

from benchlib.adapters.http import TransportResponse

__all__ = ["FakeTransport", "build_docqa_corpus"]


class FakeTransport:
    """Duck-typed transport: routes (METHOD, url-suffix) -> handler(method,
    url, headers, body). Unmatched routes answer 404."""

    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.calls = []  # dicts: method,url,headers,body

    def request(self, method, url, headers=None, body=None, timeout=None):
        self.calls.append({"method": method, "url": url,
                           "headers": dict(headers or {}), "body": body})
        for (m, suffix), handler in self.routes.items():
            if m == method and url.endswith(suffix):
                return handler(method, url, headers or {}, body or b"")
        return TransportResponse(404, {}, b'{"error":"no such route"}')

    def calls_for(self, method, suffix):
        return [c for c in self.calls
                if c["method"] == method and c["url"].endswith(suffix)]


def build_docqa_corpus(tmp: Path):
    """default docqa-tier corpus inside the env runtime root."""
    from benchlib.corpus.builder import build_corpus, CorpusEntry
    fixtures = []
    for tokens in (512, 2048):
        p = tmp / f"docqa-{tokens}.txt"
        p.write_text(("Docqa prose: answer the question about the doc. ")
                     * 60, encoding="utf-8")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        fixtures.append((CorpusEntry(fixture_id=f"docqa-{tokens}",
                                     sha256=sha, token_count=tokens,
                                     tokenizer_class="heuristic",
                                     source_path=str(p), source_sha256=sha,
                                     tier="docqa", bucket_json=str(tokens)),
                        p.read_bytes()))
    build_corpus("default", fixtures, tier="docqa", version=1,
                 runtime_dir=tmp)
