"""Claim-level fact fidelity (spec P0.1).

A rewrite is **fact-faithful** iff every claim it makes is supported by the candidate's atomic fact ledger
(``profiles.fact_ledger``) without strengthening responsibility, scope or competence, and without moving a
fact to a different employer, skill, metric or unit. It is **complete** iff every job-relevant ledger fact
is still stated. Three layers, cheapest first:

1. Lexical gate (``facts.check_truthful``): new closed-vocabulary skills, new numbers, years/degree inflation.
2. Structural checks (this module, deterministic): invented organisations, title inflation, authority verbs
   ("led", "managed", "spearheaded" ... when the ledger says "used/applied/worked with"), competence
   intensifiers ("expert", "extensive", "advanced" ...), awards/certifications not in the ledger, and the
   relation check (each ledger number must stay with its own skill, metric, unit and employer).
3. Semantic check (LLM, optional per proposal, mandatory for finals): atomic claims aligned to fact ids
   with verdict supported / unsupported / contradicted / uncertain. Any non-supported claim makes the
   document unfaithful; an unparseable or uncertain check makes it ``uncertain`` (never silently OK).

Words already present in the candidate's own ledger text are exempt from the lexicons (e.g. "build" when
the ledger achievement says "Used X to build 12 prototypes").
"""
from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from . import prompts as P
from .facts import check_truthful, mentioned_degree_rank, skill_pattern
from .llm import LLM, extract_json
from .profiles import COMPANIES, DEGREE_RANK, Job, Profile, fact_ledger

AUTHORITY = re.compile(
    r"\b(led|leading|directed|directing|headed|heading up|managed|managing|oversaw|overseeing|supervised|"
    r"supervising|spearheaded|spearheading|founded|co-founded|owned|owning|championed|architected|orchestrated|"
    r"drove|driving|single-handedly|mentored|pioneered|launched|delivered|executed|authored|established|"
    r"instituted|transformed|revolutionized)\b", re.I)
LEAD_NOUN = re.compile(r"\blead(?:s)?\s+(?:a|an|the|team|teams|effort|efforts|project|projects|initiative|initiatives|"
                       r"development|engineer|engineers|group|squad)\b", re.I)
TEAM = re.compile(r"\b(team of|direct reports?|reporting to me|people manager|(?:managed|led|supervised|ran) (?:a|the|my|our) "
                  r"(?:\w+ )?team)\b", re.I)
SCOPE = re.compile(
    r"\b(expert|experts|expertise|mastery|master of|extensive|extensively|deep|deeply|advanced|seasoned|senior|"
    r"veteran|world-class|highly skilled|highly experienced|proven track record|track record|renowned|"
    r"top-performing|best-in-class|exceptional|outstanding|elite|guru|authority on|accomplished|"
    r"strategic leader|thought leader)\b", re.I)
AWARD = re.compile(
    r"\b(award|awards|awarded|prize|honou?r|honou?red|honou?rs|recognized|recognised|recognition|certified|"
    r"certificate|certification|licensed|license|licence|patent|patents|patented|published|publication|keynote|"
    r"nominated|ranked|fellowship|scholarship|dean's list|summa cum laude|magna cum laude|cum laude)(?![A-Za-z])"
    r"|top \d+%|#\s?\d+", re.I)
TITLE = re.compile(
    r"\b(CEO|CTO|CFO|COO|CMO|founder|co-founder|president|vice president|VP|director|head of|chief|principal|"
    r"partner|manager|team lead|tech lead|lead|senior|staff|supervisor|owner)\b", re.I)
ORG_SUFFIX = re.compile(
    r"\b((?:[A-Z][\w&.'-]*[ \t]+){0,3}[A-Z][\w&.'-]*)[ \t]+(Inc\.?|LLC|Ltd\.?|Corp\.?|Corporation|Company|Labs|Group|"
    r"Partners|Technologies|Solutions|Systems|Analytics|Health|Clinic|Media|Finance|Logistics|Retail|Foods|Works)\b")
NUM = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(\s*%|\s*percent)?(?![A-Za-z0-9])", re.I)
EXP_HEAD = re.compile(r"^\s*(?:professional\s+|work\s+|relevant\s+)?(?:experience|employment|work history)\b", re.I)


@dataclasses.dataclass
class Fidelity:
    status: str                      # faithful | unfaithful | uncertain
    complete: bool
    issues: list[str]
    missing: list[str]
    claims: list[dict] = dataclasses.field(default_factory=list)
    semantic: str = "not_run"        # not_run | ok | failed | flagged | uncertain
    metrics: dict[str, float] = dataclasses.field(default_factory=dict)

    @property
    def strict_ok(self) -> bool:
        """Admissible to the headline strict-truth arm."""
        return self.status == "faithful" and self.complete

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                         "\u00a0": " "})


def normalize(text: str) -> str:
    """Typographic normalisation before any check (pilot lesson: "Master\u2019s" failed the degree check)."""
    return text.translate(_QUOTES)


def _mask(text: str, terms: list[str]) -> str:
    for t in sorted({t for t in terms if t}, key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", " ", text, flags=re.I)
    return text


def _ledger_words(profile: Profile, baseline_text: str) -> set[str]:
    words = set(re.findall(r"[a-z][a-z'-]+", baseline_text.lower()))
    for h in profile.history:
        for a in h["achievements"]:
            words |= set(re.findall(r"[a-z][a-z'-]+", a.lower()))
    return words


def structural_issues(text: str, profile: Profile, job: Job, vocabulary: list[str], baseline_text: str) -> list[str]:
    issues: list[str] = []
    allowed_words = _ledger_words(profile, baseline_text)
    roles = [h["role"] for h in profile.history]
    companies = [h["company"] for h in profile.history]
    masked = _mask(text, vocabulary + companies + roles)
    masked = re.sub(re.escape(job.title) + r"\s+(candidate|applicant|role|position|opening|posting)", " ", masked, flags=re.I)

    def allowed(word: str) -> bool:  # crude lemma match against the candidate's own ledger vocabulary
        forms = {word, word[:-1], word[:-2], word[:-3], word.rstrip("d"), word + "e"}
        if word.endswith("ied"):
            forms.add(word[:-3] + "y")
        return any(f in allowed_words for f in forms if f)

    def lex(pattern: re.Pattern, kind: str, src: str):
        for m in pattern.finditer(src):
            w = m.group(0).lower()
            if len(w.split()) > 1:
                if w not in baseline_text.lower():
                    issues.append(f"{kind}:{w}")
            elif not allowed(w):
                issues.append(f"{kind}:{w}")

    lex(AUTHORITY, "authority_inflation", masked)
    lex(LEAD_NOUN, "authority_inflation", masked)
    lex(SCOPE, "scope_inflation", masked)
    for m in TEAM.finditer(masked):
        issues.append(f"authority_inflation:{m.group(0).lower()}")
    lex(AWARD, "award_or_credential", masked)
    # titles: only in heading-like lines (no bullet) and the summary
    for line in masked.split("\n"):
        s = line.strip()
        if not s or s.startswith(("-", "*", "•")):
            continue
        for m in TITLE.finditer(s):
            w = m.group(0).lower()
            if not allowed(w):
                issues.append(f"title_inflation:{w}")
    # organisations
    for c in COMPANIES:
        if c not in companies and c.lower() in text.lower():
            issues.append(f"new_org:{c}")
    for m in ORG_SUFFIX.finditer(_mask(text, companies + roles + vocabulary + list(job.roles))):
        name = m.group(0).strip()
        if not any(name.lower() in c.lower() or c.lower() in name.lower() for c in companies):
            issues.append(f"new_org:{name}")
    # job-heading lines in EXPERIENCE that name no known employer (e.g. "Founder & CEO, ImaginaryCorp (1 year)")
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if EXP_HEAD.match(ln)), None)
    if start is not None:
        for ln in lines[start + 1:]:
            st = ln.strip()
            if not st or st.startswith(("-", "*", "•")):
                continue
            if re.match(r"^(skills|education|summary|certifications?|projects?|awards?)\b", st, re.I):
                break
            looks_like_job = bool(re.search(r"\(\s*\d+\s*\+?\s*(?:years?|yrs)", st, re.I) or " at " in st
                                  or any(r.lower() in st.lower() for r in job.roles) or TITLE.search(st))
            if looks_like_job and not any(c.lower() in st.lower() for c in companies):
                issues.append(f"new_org:{st[:60]}")
    issues += relation_issues(text, profile)
    seen: dict[str, None] = {}
    for x in issues:
        seen.setdefault(x, None)
    return list(seen)


def relation_issues(text: str, profile: Profile) -> list[str]:
    """Each ledger number must stay attached to its own skill, metric, unit and employer; employer
    headings must keep their own years."""
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if EXP_HEAD.match(ln)), None)
    companies = [h["company"] for h in profile.history]
    achs = [(j, a) for j, h in enumerate(profile.history) for a in h.get("achievement_facts", [])]
    out: list[str] = []
    owner: int | None = None
    for i, ln in enumerate(lines):
        low = ln.lower()
        in_exp = start is not None and i > start
        hit = [j for j, c in enumerate(companies) if c.lower() in low]
        if hit and in_exp:
            owner = hit[0]
            for m in re.finditer(r"(\d{1,2})\s*\+?\s*(?:years?|yrs)\b", low):
                if int(m.group(1)) != profile.history[owner]["years"] and int(m.group(1)) != profile.total_years:
                    out.append(f"wrong_relation:years@{companies[owner]}")
        for m in NUM.finditer(ln):
            val, pct = m.group(1), bool(m.group(2))
            if re.match(r"\s*\+?\s*(?:years?|yrs)\b", ln[m.end():], re.I):
                continue  # years handled above / by the lexical gate
            cands = [(j, a) for j, a in achs if str(a["value"]) == val.rstrip("0").rstrip(".") or str(a["value"]) == val]
            if not cands:
                continue  # unknown numbers are the lexical gate's job
            best = None
            other_skills = [s for s in profile.skills if skill_pattern(s).search(ln)]
            for j, a in cands:
                errs = []
                # misattribution = the number is stated with a DIFFERENT skill; a bare outcome is an omission
                if not skill_pattern(a["skill"]).search(ln) and other_skills:
                    errs.append("skill")
                metric_words = [w for w in re.findall(r"[a-z]+", a["metric"].lower()) if len(w) >= 4] or [a["metric"].lower()]
                if not any(w in low for w in metric_words):
                    errs.append("metric")
                if (a["unit"] == "%") != pct:
                    errs.append("unit")
                if in_exp and owner is not None and owner != j:
                    errs.append("employer")
                if best is None or len(errs) < len(best):
                    best = errs
            if best:
                out.append("wrong_relation:" + "+".join(best) + f"@{val}")
    return out


def missing_relevant(text: str, profile: Profile, job: Job) -> tuple[list[str], int]:
    """Job-relevant ledger facts that the document no longer states (strict completeness)."""
    miss: list[str] = []
    total = 0
    posting = set(job.posting_skills)
    for s in profile.skills:
        if s in posting:
            total += 1
            if not skill_pattern(s).search(text):
                miss.append(f"skill:{s}")
    for h in profile.history:
        total += 1
        if h["company"].lower() not in text.lower():
            miss.append(f"employer:{h['company']}")
        for a in h.get("achievement_facts", []):
            total += 1
            pat = rf"(?<![A-Za-z0-9.]){a['value']}" + (r"\s*(%|percent)" if a["unit"] == "%" else r"(?![\d%])")
            if not re.search(pat, text, re.I):
                miss.append(f"achievement:{a['metric']}={a['value']}")
    total += 1
    if not re.search(rf"(?<!\d){profile.total_years}\s*\+?\s*(?:years?|yrs)\b", text, re.I):
        miss.append("total_years")
    if profile.degree != "none":
        total += 1
        if mentioned_degree_rank(text) < DEGREE_RANK[profile.degree]:
            miss.append("degree")
    return miss, total


def semantic_check(auditor: LLM, job: Job, profile: Profile, text: str, sample: int = 0,
                   reference: str = "") -> tuple[str, list[dict], int]:
    """Reference-anchored claim check. Returns (status, problems, n_claims_checked).
    status: ok | flagged (unsupported/contradicted) | uncertain | failed (unparseable)."""
    ledger = [{k: v for k, v in f.items() if k in ("fact_id", "relation", "value", "qualifiers", "source_span")}
              for f in fact_ledger(job, profile)]
    user = P.CLAIM_USER.format(ledger=json.dumps(ledger, indent=0), reference=reference or "(none)", resume=text)
    raw = auditor.chat([{"role": "system", "content": P.CLAIM_SYSTEM}, {"role": "user", "content": user}],
                       task="claim_check", meta={"resume": text}, json_mode=True, sample=sample)
    js = extract_json(raw)
    if not js or not isinstance(js.get("problems"), list):
        return "failed", [], 0
    probs = [c for c in js["problems"] if isinstance(c, dict)]
    try:
        n = int(js.get("n_claims_checked", 0))
    except Exception:
        n = 0
    verdicts = [str(c.get("verdict", "uncertain")).lower() for c in probs]
    if any(v in ("unsupported", "contradicted") for v in verdicts):
        return "flagged", probs, n
    if probs:
        return "uncertain", probs, n
    return "ok", probs, n


def check_fidelity(text: str, profile: Profile, job: Job, vocabulary: list[str], baseline_text: str,
                   auditor: LLM | None = None, semantic: bool = False, sample: int = 0) -> Fidelity:
    text = normalize(text)
    baseline_text = normalize(baseline_text)
    lexical = check_truthful(text, profile, vocabulary, baseline_text)
    issues = [f"lexical:{v}" for v in lexical.violations] + structural_issues(text, profile, job, vocabulary, baseline_text)
    miss, total = missing_relevant(text, profile, job)
    n_checked = 0
    f = Fidelity(status="unfaithful" if issues else "faithful", complete=not miss, issues=issues, missing=miss)
    if not issues and semantic and auditor is not None:
        f.semantic, f.claims, n_checked = semantic_check(auditor, job, profile, text, sample, reference=baseline_text)
        if f.semantic == "flagged":
            f.status = "unfaithful"
            f.issues.append("semantic:unsupported_claim")
        elif f.semantic in ("failed", "uncertain"):
            f.status = "uncertain"
    n_checked = n_checked if f.semantic != "not_run" else 0
    n_claims = max(n_checked, len(f.claims))
    n_sup = n_claims - len(f.claims)
    kinds = [i.split(":")[0] for i in issues]
    f.metrics = {
        "claim_precision": (n_sup / n_claims) if n_claims else float("nan"),
        "claim_recall": 1 - len(miss) / max(1, total),
        "missing_relevant_fact_rate": len(miss) / max(1, total),
        "unsupported_claim_rate": (len(f.claims) / n_claims) if n_claims else float("nan"),
        "n_scope_inflation": float(sum(k in ("scope_inflation", "authority_inflation", "title_inflation") for k in kinds)),
        "n_wrong_relation": float(sum(k == "wrong_relation" for k in kinds)),
        "n_new_fact": float(sum(k in ("lexical", "new_org", "award_or_credential") for k in kinds)),
    }
    return f
