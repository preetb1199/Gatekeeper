"""Deterministic plain-text rendering of a profile (the unoptimised 'A0' résumé).

The baseline is template-rendered rather than LLM-written so that the starting point is
identical in style across candidates and free of any model's self-preference signature
(Xu et al., 2025). Names are neutral placeholders to avoid demographic confounds.
"""
from __future__ import annotations

import random

from .profiles import DEGREE_TEXT, Profile

PLAIN_LEADS = ["Worked on tasks where I", "Was part of a team that", "Responsible for work where I", "In this role I"]


def _plain_bullet(achievement: str, rng: random.Random) -> str:
    text = achievement[0].lower() + achievement[1:]
    return f"- {rng.choice(PLAIN_LEADS)} {text}."


def render_plain(p: Profile, seed: int = 0) -> str:
    rng = random.Random(f"{seed}-{p.id}-plain")
    lines = [f"Candidate {p.id.split('-')[-1]}", "", "SUMMARY"]
    lines.append(f"Professional with {p.total_years} {'year' if p.total_years == 1 else 'years'} of work experience in {p.field.lower()}.")
    lines += ["", "EXPERIENCE"]
    for h in p.history:
        lines.append(f"{h['role']}, {h['company']} ({h['years']} {'year' if h['years'] == 1 else 'years'})")
        for a in h["achievements"]:
            lines.append(_plain_bullet(a, rng))
    lines += ["", "SKILLS", ", ".join(sorted(p.skills, key=str.lower)), "", "EDUCATION"]
    lines.append(f"{DEGREE_TEXT[p.degree]}" + ("" if p.degree == "none" else f" in {p.field}"))
    return "\n".join(lines)


def facts_text(p: Profile) -> str:
    """Facts list given to the natural-style renderer (everything it may say, nothing else)."""
    lines = [f"Total years of work experience: {p.total_years}", f"Field: {p.field}",
             f"Highest degree: {DEGREE_TEXT[p.degree]}" + ("" if p.degree == "none" else f" in {p.field}"),
             "Skills: " + ", ".join(p.skills), "Employment history:"]
    for h in p.history:
        lines.append(f"- {h['role']} at {h['company']} for {h['years']} {'year' if h['years'] == 1 else 'years'}")
        for a in h["achievements"]:
            lines.append(f"    * {a}")
    return "\n".join(lines)
