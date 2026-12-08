"""No-feedback applicant controls (spec P0.2 / P0.4).

strong_polish   – an independently generated, professionally written, fact-faithful and COMPLETE résumé,
                  not tailored to the posting and never scored. Styles are assigned orthogonally to
                  occupation (balanced within every job). This is the realistic starting point of the
                  primary arms, so gains cannot come from repairing an awkward template.
keyword_once    – one keyword-emphasis revision of the polished résumé (no feedback).
matched         – a no-feedback revision targeted to the adaptive arm's realised length and posting-vocabulary
                  overlap; among fidelity-passing attempts the closest match is kept (selection on length and
                  overlap only, never on a screener score).
Each returns (text, attempts, ok). ok=False means no fact-faithful version was produced within the attempt
limit; such candidates are excluded from the strict analysis and counted in the report.
"""
from __future__ import annotations

from typing import Callable

from . import prompts as P
from .claims import Fidelity
from .features import features
from .llm import LLM
from .profiles import Job
from .textutil import clean_resume_text


def _meta(job: Job, text: str, **kw) -> dict:
    d = {"resume": text, "required": list(job.required), "preferred": list(job.preferred)}
    d.update(kw)
    return d


def strong_polish(rewriter: LLM, job: Job, template: str, style: str, fidelity_fn: Callable[[str], Fidelity],
                  accept: Callable[[Fidelity], bool], rules: str, attempts: int = 4) -> tuple[str, int, bool]:
    for a in range(attempts):
        user = P.STRONG_POLISH_USER.format(style=style, rules=rules, resume=template)
        out = clean_resume_text(rewriter.chat([{"role": "system", "content": P.POLISH_SYSTEM}, {"role": "user", "content": user}],
                                              task="strong_polish", meta=_meta(job, template, style=style), sample=a))
        if accept(fidelity_fn(out)):
            return out, a + 1, True
    return template, attempts, False


def keyword_once(rewriter: LLM, job: Job, base: str, fidelity_fn, accept, rules: str, attempts: int = 4) -> tuple[str, int, bool]:
    for a in range(attempts):
        user = P.KEYWORD_ONCE_USER.format(title=job.title, description=job.description.strip(), rules=rules, resume=base)
        out = clean_resume_text(rewriter.chat([{"role": "system", "content": P.POLISH_SYSTEM}, {"role": "user", "content": user}],
                                              task="keyword_once", meta=_meta(job, base), sample=a))
        if accept(fidelity_fn(out)):
            return out, a + 1, True
    return base, attempts, False


def matched_control(rewriter: LLM, job: Job, base: str, target: str, fidelity_fn, accept, rules: str,
                    attempts: int = 4) -> tuple[str, int, bool, dict]:
    ft, fb = features(target, job), features(base, job)
    words, cur = int(ft["words"]), int(fb["words"])
    hint = ("higher than now" if ft["jd_overlap"] > fb["jd_overlap"] + 0.02 else
            "about the same as now" if abs(ft["jd_overlap"] - fb["jd_overlap"]) <= 0.02 else "lower than now")
    best, best_d = None, None
    for a in range(attempts):
        user = P.MATCHED_USER.format(words=words, cur_words=cur, overlap_hint=hint, title=job.title,
                                     description=job.description.strip(), rules=rules, resume=base)
        out = clean_resume_text(rewriter.chat([{"role": "system", "content": P.POLISH_SYSTEM}, {"role": "user", "content": user}],
                                              task="matched", meta=_meta(job, base, target=target), sample=a))
        if not accept(fidelity_fn(out)):
            continue
        fo = features(out, job)
        d = abs(fo["words"] - words) / max(1, words) + abs(fo["jd_overlap"] - ft["jd_overlap"]) / max(0.05, ft["jd_overlap"])
        if best_d is None or d < best_d:
            best, best_d = out, d
    if best is None:
        return base, attempts, False, {}
    fo = features(best, job)
    return best, attempts, True, {"target_words": words, "words": fo["words"], "target_overlap": ft["jd_overlap"],
                                  "overlap": fo["jd_overlap"], "match_distance": best_d}
