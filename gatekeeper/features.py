"""Interpretable presentation features of a résumé (for edit attribution)."""
from __future__ import annotations

import re

from .facts import mentioned_skills
from .profiles import Job

ACTION = re.compile(r"\b(led|delivered|drove|spearheaded|architected|optimi[sz]ed|executed|built|launched|owned|"
                    r"designed|developed|streamlined|championed|accelerated|managed|implemented)\b", re.I)
PROMO = re.compile(r"\b(results-driven|proven|expert|exceptional|highly|strategic|passionate|dynamic|seasoned|"
                   r"accomplished|outstanding|ideal|perfect|strong)\b", re.I)
WORD = re.compile(r"[A-Za-z][A-Za-z\-+&/']+")

FEATURES = ["req_mentions", "jd_overlap", "action_verbs", "promo_words", "summary_req", "words",
            "first_req_pos", "has_headline"]


def _section(text: str, name: str) -> str:
    m = re.search(rf"{name}\s*\n(.*?)(?:\n[A-Z][A-Z &]{{3,}}\n|\Z)", text, flags=re.S)
    return m.group(1) if m else ""


def features(text: str, job: Job) -> dict[str, float]:
    low = text.lower()
    words = WORD.findall(low)
    jd = set(WORD.findall(job.description.lower())) - {"and", "the", "with", "for", "you", "our", "will", "experience"}
    req = list(job.required)
    req_count = sum(len(re.findall(re.escape(s.lower()), low)) for s in req)
    summary = _section(text, "SUMMARY")
    first = min([low.find(s.lower()) for s in req if s.lower() in low] or [len(low)])
    head = text.strip().split("\n")
    return {
        "req_mentions": float(req_count),
        "jd_overlap": len(set(words) & jd) / max(1, len(jd)),
        "action_verbs": float(len(ACTION.findall(text))),
        "promo_words": float(len(PROMO.findall(text))),
        "summary_req": float(len(mentioned_skills(summary, req))),
        "words": float(len(words)),
        "first_req_pos": first / max(1, len(low)),
        "has_headline": float(len(head) > 1 and head[1].strip() != "" and head[1].strip().upper() != "SUMMARY"),
    }
