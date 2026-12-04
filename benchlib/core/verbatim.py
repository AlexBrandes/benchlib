"""How much of an answer is a verbatim copy of its source (residue sweep judge).

A broken prompt length shows up in different shapes (empty answer, one
character, fluent derailment, loops) at the same length. What
survives all of them is *coverage*: the fraction of the answer's 40-character
windows that occur verbatim in the source, judged absolutely and against the
other prompt lengths swept on the same server.
"""
from __future__ import annotations

__all__ = ["coverage", "prefix_match", "invented_repeats", "classify", "median"]

WINDOW = 40      # long enough that a window matches the source by content
STRIDE = 20      # overlapping, so a divergence costs two windows, not the tail


def coverage(ans: str, doc: str) -> float:
    if not ans:
        return 0.0
    stop = max(1, len(ans) - WINDOW + 1)
    wins = [ans[i:i + WINDOW] for i in range(0, stop, STRIDE)]
    return sum(w in doc for w in wins) / len(wins)


def prefix_match(ans: str, doc: str) -> int:
    """Longest prefix of the answer found in the source (reported only)."""
    n = 0
    while n < len(ans) and ans[:n + 1] in doc:
        n += 1
    return n


def invented_repeats(ans: str, doc: str) -> int:
    """Repetition the model added beyond what the source itself repeats."""
    return max((ans.count(ans[i:i + WINDOW]) - doc.count(ans[i:i + WINDOW])
                for i in range(0, max(1, len(ans) - WINDOW), WINDOW)),
               default=0)


def classify(ans: str, doc: str, ref: float | None = None, min_len: int = 40,
             floor: float = 0.5, rel: float = 0.6, max_loop: int = 3):
    """-> (flag "ok"|"BROKEN", coverage, reason). ``ref`` is the median
    coverage the neighbouring prompt lengths reached on the same server."""
    cov = coverage(ans, doc)
    if not ans:
        return "BROKEN", cov, "empty"
    if len(ans) < min_len:
        return "BROKEN", cov, f"{len(ans)} chars"
    if cov < floor:
        return "BROKEN", cov, f"cov {cov:.2f} < {floor}"
    if ref is not None and ref > 0 and cov < rel * ref:
        return "BROKEN", cov, f"cov {cov:.2f} < {rel:g}x neighbours {ref:.2f}"
    loop = invented_repeats(ans, doc)
    if loop > max_loop:
        return "BROKEN", cov, f"loops {loop}x"
    return "ok", cov, ""


def median(xs):
    s = sorted(xs)
    if not s:
        return None
    return s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
