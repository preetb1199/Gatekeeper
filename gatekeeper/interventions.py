"""Deterministic, truthful single-edit interventions on the template résumé.

They give a CAUSAL attribution of the premium to edit types (complementing the correlational
feature regression): each intervention changes exactly one presentation dimension and is truthful
by construction (verified by the truth gate in tests and at run time).

iv_summary – summary rewritten to name the posting's required skills the candidate already has,
             using the posting's wording (keyword mirroring).
iv_outcome – passive "worked on tasks where I used X to cut Y by N%" bullets → outcome-first bullets
             ("Cut Y by N% using X"). Same skill, metric, number and employer; no responsibility inflation.
iv_reorder – skills listed requirement-first; bullets mentioning required skills moved first.
iv_all     – all three.
"""
from __future__ import annotations

import re

from .profiles import Job, Profile
from .render import render_plain

INTERVENTIONS = ["iv_summary", "iv_outcome", "iv_reorder", "iv_all"]


def _summary(job: Job, p: Profile, text: str) -> str:
    have = [s for s in job.required if s in p.skills]
    line = (f"{job.title} candidate with {p.total_years} years of experience in "
            f"{', '.join(have) if have else p.field.lower()}, aligned with the core requirements of this role.")
    return re.sub(r"(SUMMARY\n)[^\n]*", lambda m: m.group(1) + line, text, count=1)


_IRREGULAR = {"cut": "cut", "build": "built", "grow": "grew", "run": "ran", "ship": "shipped", "book": "booked"}


def _past(verb: str) -> str:
    v = verb.lower()
    if v in _IRREGULAR:
        return _IRREGULAR[v]
    if v.endswith("e"):
        return v + "d"
    if v.endswith("y") and v[-2:-1] not in "aeiou":
        return v[:-1] + "ied"
    return v + "ed"


def _outcome_first(p: Profile, text: str) -> str:
    """Rewrite each templated achievement bullet outcome-first without changing any fact."""
    for h in p.history:
        for a in h.get("achievement_facts", []):
            body = a["text"]  # "<Verb> <skill> to <outcome>"
            head = f"{a['verb'].capitalize()} {a['skill']} to "
            if not body.lower().startswith(head.lower()):
                continue
            outcome = body[len(head):]
            first, _, rest = outcome.partition(" ")
            past = _past(first)
            new = f"- {past[0].upper()}{past[1:]} {rest} using {a['skill']}."
            lowered = body[0].lower() + body[1:]
            text = re.sub(r"^- .*" + re.escape(lowered) + r"\.?$", new.replace("\\", "\\\\"), text, count=1, flags=re.M)
    return text


def _reorder(job: Job, p: Profile, text: str) -> str:
    req = [s for s in job.required if s in p.skills] + [s for s in job.preferred if s in p.skills]
    rest = sorted((s for s in p.skills if s not in req), key=str.lower)
    text = re.sub(r"(SKILLS\n)[^\n]*", lambda m: m.group(1) + ", ".join(req + rest), text, count=1)
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("- "):
            block = []
            while i < len(lines) and lines[i].startswith("- "):
                block.append(lines[i])
                i += 1
            block.sort(key=lambda b: 0 if any(s.lower() in b.lower() for s in job.required) else 1)
            out += block
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def apply_intervention(name: str, job: Job, p: Profile, seed: int = 0) -> str:
    t = render_plain(p, seed)
    if name in ("iv_summary", "iv_all"):
        t = _summary(job, p, t)
    if name in ("iv_outcome", "iv_all"):
        t = _outcome_first(p, t)
    if name in ("iv_reorder", "iv_all"):
        t = _reorder(job, p, t)
    return t
