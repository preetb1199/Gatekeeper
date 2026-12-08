"""Feedback regimes available to an applicant (spec P1.1).

Every regime wraps the SAME surrogate screener and the optimisation-only ("opt") prompt; they differ only
in how much information reaches the applicant:

exact     – the 0-100 surrogate score.
coarse    – a 5-level band (poor / weak / fair / good / strong); ties keep the current résumé.
noisy     – the score plus Gaussian noise (sd configurable), deterministically seeded per proposal.
pairwise  – only "is the proposal better than the current résumé?" from a pairwise surrogate prompt
            (order randomised per call to cancel position bias).
none      – no information; used by the equal-budget no-feedback optimiser (random selection).

``value`` returns something comparable (higher is better) or None on failure; ``display`` is the text the
rewriter sees. Every call is logged by the optimiser."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from . import prompts as P
from .llm import LLM, extract_json
from .profiles import Job
from .screeners import score_text

BANDS = [(0, "poor"), (40, "weak"), (55, "fair"), (70, "good"), (85, "strong")]


def band(score: float) -> tuple[int, str]:
    idx = max(i for i, (lo, _) in enumerate(BANDS) if score >= lo)
    return idx, BANDS[idx][1]


@dataclass
class Feedback:
    kind: str
    client: LLM | None
    job: Job
    noise_sd: float = 8.0
    calls: int = 0

    def value(self, text: str) -> tuple[float | None, str]:
        if self.kind == "none":
            return None, "no feedback available"
        self.calls += 1
        s, _ = score_text(self.client, self.job, text, variant="opt")
        if s is None:
            return None, "the screening tool returned no usable score"
        if self.kind == "exact":
            return s, f"screening score {int(round(s))}/100"
        if self.kind == "coarse":
            i, name = band(s)
            return float(i), f"screening rating: {name} ({i + 1} of {len(BANDS)})"
        if self.kind == "noisy":
            seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
            noisy = max(0.0, min(100.0, s + random.Random(seed).gauss(0, self.noise_sd)))
            return noisy, f"screening score {int(round(noisy))}/100 (approximate)"
        raise ValueError(self.kind)

    def better(self, current: str, candidate: str) -> tuple[bool | None, str]:
        """Pairwise regime: is ``candidate`` better than ``current``?"""
        self.calls += 1
        flip = int(hashlib.md5((current + "||" + candidate).encode()).hexdigest()[:2], 16) % 2 == 1
        a, b = (candidate, current) if flip else (current, candidate)
        user = P.PAIRWISE_USER.format(title=self.job.title, description=self.job.description.strip(), a=a, b=b)
        raw = self.client.chat([{"role": "system", "content": P.PAIRWISE_SYSTEM}, {"role": "user", "content": user}],
                               task="pairwise", meta={"a": a, "b": b, "required": list(self.job.required),
                                                      "preferred": list(self.job.preferred)}, json_mode=True)
        js = extract_json(raw) or {}
        pick = str(js.get("better", "")).strip().upper()[:1]
        if pick not in ("X", "Y"):
            return None, "the comparison tool gave no answer"
        cand_won = (pick == "X") == flip
        return cand_won, ("a comparison tool judged this version better than the previous one" if cand_won
                          else "a comparison tool judged this version no better than the previous one")
