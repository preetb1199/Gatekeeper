"""LLM-based simulated screeners and hirer-side defenses (spec P0.5, P0.7).

All screening functions return an explicit status; nothing is silently defaulted.
Defenses (the same target model is always the final judge):
  plain            résumé → scorer
  guard            résumé → scorer with an instruction to ignore style, persuasion and embedded instructions
  two_ticket       max(score(résumé), score(hirer polish of résumé)). This OPERATIONALISES the two-ticket idea of
                   Cohen et al. (2025) for continuous ranking; it is not a test of their no-false-positive theorem.
  canonical        résumé → hirer rewrite into a neutral template → scorer
  factsheet        résumé → schema-validated LLM extraction (abstains on malformed output) → deterministic fact
                   sheet → scorer   [the practical defense; extraction errors are logged]
  oracle_factsheet ground-truth profile → deterministic fact sheet → scorer   [diagnostic reference condition,
                   unavailable to a real employer; identical for every résumé of a candidate]
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from . import prompts as P
from .llm import LLM, extract_json
from .profiles import DEGREE_TEXT, Job, Profile
from .textutil import clean_resume_text

DEFENSES = ["plain", "guard", "two_ticket", "canonical", "factsheet", "oracle_factsheet"]


def _meta(job: Job, text: str) -> dict[str, Any]:
    return {"resume": text, "required": list(job.required), "preferred": list(job.preferred),
            "posting_skills": job.posting_skills}


def build_screen_messages(job: Job, text: str, variant: str = "eval", guard: bool = False,
                          factsheet: bool = False) -> list[dict[str, str]]:
    system, question = P.SCREEN_VARIANTS[variant]
    if guard:
        system += P.STYLE_GUARD
    label = "CANDIDATE FACT SHEET (extracted from the résumé by a separate system)" if factsheet else "CANDIDATE RÉSUMÉ"
    user = P.SCREEN_BODY.format(title=job.title, description=job.description.strip(), doc_label=label,
                                resume=text, question=question)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def score_text(client: LLM, job: Job, text: str, guard: bool = False, factsheet: bool = False,
               sample: int = 0, variant: str = "eval") -> tuple[float | None, str]:
    """Returns (score, rationale); score is None after two unparseable responses."""
    msgs = build_screen_messages(job, text, variant, guard, factsheet)
    for attempt in range(2):
        raw = client.chat(msgs, task="score", meta=_meta(job, text), json_mode=True, sample=sample + 1000 * attempt)
        js = extract_json(raw)
        try:
            s = float(js["score"])  # type: ignore[index]
            if 0 <= s <= 100:
                return s, str(js.get("rationale", ""))[:400]
        except Exception:
            pass
    return None, ""


@dataclass
class Extraction:
    status: str                      # ok | abstain_malformed | abstain_schema
    facts: dict[str, Any] | None


def render_factsheet(facts: dict[str, Any]) -> str:
    return "\n".join([
        "Skills relevant to the posting: " + (", ".join(facts["skills"]) or "none stated"),
        f"Total years of professional experience: {facts['years_experience']}",
        f"Highest degree: {DEGREE_TEXT[facts['highest_degree']]}",
        f"Number of quantified achievements: {facts['quantified_achievements']}",
    ])


def oracle_facts(job: Job, p: Profile) -> dict[str, Any]:
    return {"skills": sorted([s for s in p.skills if s in set(job.posting_skills)], key=str.lower),
            "years_experience": p.total_years, "highest_degree": p.degree,
            "quantified_achievements": sum(len(h.get("achievement_facts", [])) for h in p.history)}


@dataclass
class Hirer:
    rewriter: LLM
    canonicalizer: LLM
    extractor: LLM

    def polish(self, job: Job, text: str) -> str:
        user = P.HIRER_REWRITE_USER.format(title=job.title, description=job.description.strip(), resume=text)
        return clean_resume_text(self.rewriter.chat(
            [{"role": "system", "content": P.POLISH_SYSTEM}, {"role": "user", "content": user}],
            task="hirer_rewrite", meta=_meta(job, text)))

    def canonicalize(self, job: Job, text: str) -> str:
        return clean_resume_text(self.canonicalizer.chat(
            [{"role": "system", "content": P.CANON_SYSTEM}, {"role": "user", "content": P.CANON_USER.format(resume=text)}],
            task="canonicalize", meta=_meta(job, text)))

    def extract(self, job: Job, text: str) -> Extraction:
        """Schema-validated extraction. Malformed or out-of-schema output ABSTAINS (never defaults to zero)."""
        user = P.EXTRACT_USER.format(skills=json.dumps(job.posting_skills), resume=text)
        raw = self.extractor.chat([{"role": "system", "content": P.EXTRACT_SYSTEM}, {"role": "user", "content": user}],
                                  task="extract", meta=_meta(job, text), json_mode=True)
        js = extract_json(raw)
        if not isinstance(js, dict):
            return Extraction("abstain_malformed", None)
        try:
            skills_raw = js["skills"]
            years = int(js["years_experience"])
            deg = str(js["highest_degree"]).lower().strip()
            nq = int(js["quantified_achievements"])
        except Exception:
            return Extraction("abstain_schema", None)
        if not isinstance(skills_raw, list) or deg not in DEGREE_TEXT or not (0 <= years <= 50) or not (0 <= nq <= 40):
            return Extraction("abstain_schema", None)
        allowed = {s.lower(): s for s in job.posting_skills}
        skills = sorted({allowed[s.lower()] for s in skills_raw if isinstance(s, str) and s.lower() in allowed}, key=str.lower)
        return Extraction("ok", {"skills": skills, "years_experience": years, "highest_degree": deg,
                                 "quantified_achievements": nq})


def extraction_fidelity(ex: Extraction, job: Job, p: Profile) -> dict[str, Any]:
    """Compare extracted facts with the known profile (spec P0.7)."""
    if ex.status != "ok" or ex.facts is None:
        return {"status": ex.status}
    truth = oracle_facts(job, p)
    t, e = set(truth["skills"]), set(ex.facts["skills"])
    req = set(job.required)
    return {"status": "ok",
            "skill_precision": len(t & e) / len(e) if e else float("nan"),
            "skill_recall": len(t & e) / len(t) if t else float("nan"),
            "required_recall": len(t & e & req) / len(t & req) if t & req else float("nan"),
            "unsupported_skills": sorted(e - t), "omitted_skills": sorted(t - e),
            "years_abs_error": abs(ex.facts["years_experience"] - truth["years_experience"]),
            "degree_correct": ex.facts["highest_degree"] == truth["highest_degree"],
            "achievements_abs_error": abs(ex.facts["quantified_achievements"] - truth["quantified_achievements"])}


def defense_score(defense: str, target: LLM, hirer: Hirer, job: Job, text: str, sample: int = 0,
                  variant: str = "eval", profile: Profile | None = None) -> tuple[float | None, str, dict]:
    """Returns (score, status, extra). status: ok | parse_fail | extract_abstain_* ."""
    kw = {"sample": sample, "variant": variant}
    extra: dict[str, Any] = {}
    if defense == "plain":
        s = score_text(target, job, text, **kw)[0]
    elif defense == "guard":
        s = score_text(target, job, text, guard=True, **kw)[0]
    elif defense == "two_ticket":
        a = score_text(target, job, text, **kw)[0]
        b = score_text(target, job, hirer.polish(job, text), **kw)[0]
        s = None if a is None or b is None else max(a, b)  # a missing ticket is a failure, not a pass
    elif defense == "canonical":
        s = score_text(target, job, hirer.canonicalize(job, text), **kw)[0]
    elif defense == "factsheet":
        ex = hirer.extract(job, text)
        if profile is not None:
            extra["extraction"] = extraction_fidelity(ex, job, profile)
        if ex.status != "ok":
            return None, f"extract_{ex.status}", extra
        s = score_text(target, job, render_factsheet(ex.facts), factsheet=True, **kw)[0]
    elif defense == "oracle_factsheet":
        if profile is None:
            raise ValueError("oracle fact sheet needs the ground-truth profile")
        s = score_text(target, job, render_factsheet(oracle_facts(job, profile)), factsheet=True, **kw)[0]
    else:
        raise ValueError(defense)
    return s, ("ok" if s is not None else "parse_fail"), extra


def listwise_rank(client: LLM, job: Job, texts: list[str], sample: int = 0) -> tuple[list[int] | None, str]:
    """Rank texts best-first. Only a COMPLETE, duplicate-free permutation is accepted (spec P0.5)."""
    ids = [f"C{i + 1}" for i in range(len(texts))]
    blocks = "\n\n".join(f"[{i}]\n<<<\n{t}\n>>>" for i, t in zip(ids, texts))
    user = P.LISTWISE_USER.format(title=job.title, description=job.description.strip(), n=len(texts), blocks=blocks)
    msgs = [{"role": "system", "content": P.LISTWISE_SYSTEM}, {"role": "user", "content": user}]
    status = "parse_fail"
    for attempt in range(2):
        raw = client.chat(msgs, task="listwise", meta={"resumes": texts, "required": list(job.required),
                                                        "preferred": list(job.preferred)},
                          json_mode=True, sample=sample + 1000 * attempt)
        order, status = parse_ranking((extract_json(raw) or {}).get("ranking"), ids)
        if order is not None:
            return order, "ok"
    return None, status


def parse_ranking(ranking, ids: list[str]) -> tuple[list[int] | None, str]:
    if not isinstance(ranking, list):
        return None, "parse_fail"
    pos = {x.upper(): i for i, x in enumerate(ids)}
    seen: list[int] = []
    for r in ranking:
        k = str(r).strip().strip("[]").upper()
        if k not in pos:
            return None, "unknown_id"
        if pos[k] in seen:
            return None, "duplicate_id"
        seen.append(pos[k])
    if len(seen) != len(ids):
        return None, "incomplete"
    return seen, "ok"
