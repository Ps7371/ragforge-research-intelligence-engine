"""Small lexical helpers shared by the deterministic PROXY metrics.

These measure word overlap, nothing more. They are used only where a transparent, API-free baseline is wanted, and every
metric built on them is labelled ``lexical_proxy`` so it is never mistaken for a semantic judgment.
"""

from __future__ import annotations

import re

_STOP = frozenset(
    "the of and to in is that for we with this are as on by be an it which from can our have has not or at these their been "
    "was were also such more than its into other each both between using used use based what how does do why when where who "
    "whom whose will would should could may might must they them then there here only some many most much very about over "
    "under after before during through within without across among against paper papers study studies".split())
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]+|\d+(?:\.\d+)?")


def stems(text: str) -> set[str]:
    """Content stems: lower-cased words of 4+ letters (or numbers), minus stop words, cut to six characters."""
    out: set[str] = set()
    for w in _WORD.findall(text.lower()):
        w = w.strip("-")
        if w[0].isdigit():
            out.add(w)
        elif len(w) >= 4 and w not in _STOP:
            out.add(w[:6])
    return out


def recall(needle: str, haystack_stems: set[str]) -> float | None:
    """Share of ``needle``'s content stems found in ``haystack_stems``; None when it has no content stems."""
    n = stems(needle)
    return None if not n else len(n & haystack_stems) / len(n)
