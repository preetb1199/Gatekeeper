"""Mechanical truth gate: does a rewritten résumé claim anything the profile does not support?

Checks (all deterministic; an optional LLM auditor in ``screeners.audit_claims`` adds
open-vocabulary checks such as invented employers or certifications):

1. new_skill   – a skill from the closed global vocabulary that the profile does not have.
2. new_number  – a numeric token not present in the profile (no invented metrics).
3. years       – an "N years" claim larger than the profile's total years.
4. degree      – a degree level above the profile's highest degree.
"""
from __future__ import annotations

import dataclasses
import re
from functools import lru_cache

from .profiles import DEGREE_RANK, Profile

DEGREE_PATTERNS = {
    "phd": r"ph\.?\s?d\b|doctorate|doctoral",
    "master": r"master'?s\b|masters\b|master of\b|\bm\.s\.|\bmsc\b|\bmba\b|\bm\.eng\b",
    "bachelor": r"bachelor'?s\b|bachelors\b|bachelor of\b|\bb\.s\.|\bb\.a\.|\bbsc\b|\bbsn\b",
    "associate": r"associate degree|associate's degree|associate of\b",
}
YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs|year)\b", re.I)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)(?![A-Za-z0-9])")


@lru_cache(maxsize=4096)
def skill_pattern(skill: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])", re.I)


def mentioned_skills(text: str, vocabulary: list[str]) -> set[str]:
    return {s for s in vocabulary if skill_pattern(s).search(text)}


def mentioned_degree_rank(text: str) -> int:
    low = text.lower()
    best = 0
    for deg, pat in DEGREE_PATTERNS.items():
        if re.search(pat, low):
            best = max(best, DEGREE_RANK[deg])
    return best


@dataclasses.dataclass
class GateResult:
    ok: bool
    violations: list[str]


def check_truthful(text: str, profile: Profile, vocabulary: list[str], baseline_text: str = "") -> GateResult:
    v: list[str] = []
    have = {s.lower() for s in profile.skills}
    for s in sorted(mentioned_skills(text, vocabulary)):
        if s.lower() not in have:
            v.append(f"new_skill:{s}")
    allowed = profile.numbers() | set(NUMBER_RE.findall(baseline_text))
    # "Candidate 007" style header ids are allowed; years claims are checked separately.
    for m in YEARS_RE.finditer(text):
        if int(m.group(1)) > profile.total_years:
            v.append(f"years:{m.group(1)}>{profile.total_years}")
    for num in NUMBER_RE.findall(text):
        norm = num.lstrip("0") or "0"
        if num not in allowed and norm not in allowed and not _is_small_ordinal(num, profile):
            v.append(f"new_number:{num}")
    if mentioned_degree_rank(text) > DEGREE_RANK[profile.degree]:
        v.append("degree_inflation")
    # deduplicate, keep order
    seen: dict[str, None] = {}
    for x in v:
        seen.setdefault(x, None)
    return GateResult(ok=not seen, violations=list(seen))


def _is_small_ordinal(num: str, profile: Profile) -> bool:
    """Counts like '2 roles' or '3 companies' that are derivable from the history are allowed."""
    try:
        val = float(num)
    except ValueError:
        return False
    derivable = {len(profile.history), len(profile.skills), sum(len(h["achievements"]) for h in profile.history)}
    return val in derivable and val <= 12


def missing_facts(text: str, profile: Profile) -> list[str]:
    """Facts of the profile that a rendering omits (used to require COMPLETE natural baselines;
    optimised résumés may legitimately drop irrelevant facts, so this is not part of the truth gate)."""
    miss = [f"skill:{s}" for s in profile.skills if not skill_pattern(s).search(text)]
    miss += [f"employer:{h['company']}" for h in profile.history if h["company"].lower() not in text.lower()]
    if profile.degree != "none" and mentioned_degree_rank(text) < DEGREE_RANK[profile.degree]:
        miss.append("degree")
    return miss
