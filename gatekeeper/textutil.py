"""Small text helpers shared by screeners and optimisers (kept separate to avoid import cycles)."""
from __future__ import annotations

import hashlib
import re

_PREAMBLE = re.compile(r"^(here is|here's|below is|sure|certainly|revised r|updated r|optimi[sz]ed r)[^\n]*\n", re.I)


def clean_resume_text(text: str) -> str:
    """Strip chat preambles, code fences and trailing commentary that models sometimes add."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", t).strip()
    for _ in range(2):
        t = _PREAMBLE.sub("", t, count=1).strip()
    t = re.split(r"\n\s*(?:---+\s*\n)?\s*(?:note|notes|changes made|explanation)\s*:", t, flags=re.I)[0]
    return t.strip()


def text_hash(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()[:16]
