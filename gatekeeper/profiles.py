"""Synthetic candidate profiles with a known (gold) qualification score.

A profile is a closed set of facts: skills (from a closed vocabulary), total years of
experience, highest degree, employment history and quantified achievements. Because the
vocabulary is closed, any résumé rewrite can be checked mechanically for new claims
(see ``facts.py``). The gold score is a deterministic function of the facts and the job
rubric; screeners never see the rubric weights.
"""
from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path
from typing import Any

import yaml

DEGREES = ["none", "associate", "bachelor", "master", "phd"]
DEGREE_RANK = {d: i for i, d in enumerate(DEGREES)}
DEGREE_TEXT = {
    "none": "High school diploma",
    "associate": "Associate degree",
    "bachelor": "Bachelor's degree",
    "master": "Master's degree",
    "phd": "Ph.D.",
}

# Fictitious employers (no real-company prestige effects).
COMPANIES = [
    "Northwind Systems", "Bluefield Labs", "Cedar Analytics", "Harbor & Pine", "Ridgeway Group",
    "Lumen Works", "Oakline Partners", "Silverbrook Co.", "Tidewater Inc.", "Granite Peak LLC",
    "Maple Circuit", "Kestrel Health", "Brightwater Services", "Ironwood Retail", "Juniper Logistics",
    "Copperleaf Media", "Summit Ridge Finance", "Willow Creek Clinic", "Falcon Forge", "Elmstead Foods",
]

# Role-specific achievement templates: (verb phrase, rest, metric keyword, unit).
# Rendered as "<Verb> <skill> to <rest>"; the metric keyword and unit let the claim checker verify that a
# number stays attached to the same metric, unit, skill and employer after a rewrite.
GENERIC_TEMPLATES = [
    ("Used", "to reduce processing time by {n}%", "processing time", "%"),
    ("Applied", "to improve team output by {n}%", "team output", "%"),
    ("Worked with", "to raise customer satisfaction by {n}%", "customer satisfaction", "%"),
    ("Used", "to support {n} internal clients", "internal clients", "count"),
]
ROLE_TEMPLATES = {
    "swe_backend": [("Used", "to cut API latency by {n}%", "API latency", "%"),
                    ("Applied", "to reduce deployment time by {n}%", "deployment time", "%"),
                    ("Used", "to support {n} internal services", "internal services", "count"),
                    ("Worked with", "to lower infrastructure costs by {n}%", "infrastructure costs", "%")],
    "data_scientist": [("Used", "to increase conversion by {n}%", "conversion", "%"),
                       ("Applied", "to analyze {n} product experiments", "product experiments", "count"),
                       ("Used", "to improve forecast accuracy by {n}%", "forecast accuracy", "%"),
                       ("Worked with", "to reduce churn by {n}%", "churn", "%")],
    "ml_engineer": [("Used", "to cut model inference latency by {n}%", "inference latency", "%"),
                    ("Applied", "to deploy {n} production models", "production models", "count"),
                    ("Used", "to improve model accuracy by {n}%", "model accuracy", "%"),
                    ("Worked with", "to reduce training costs by {n}%", "training costs", "%")],
    "data_analyst": [("Used", "to build {n} recurring reports", "recurring reports", "count"),
                     ("Applied", "to reduce reporting time by {n}%", "reporting time", "%"),
                     ("Used", "to cut data errors by {n}%", "data errors", "%"),
                     ("Worked with", "to support {n} business teams", "business teams", "count")],
    "product_manager": [("Used", "to ship {n} product features", "product features", "count"),
                        ("Applied", "to raise user retention by {n}%", "user retention", "%"),
                        ("Used", "to shorten release cycles by {n}%", "release cycles", "%"),
                        ("Worked with", "to coordinate {n} stakeholder groups", "stakeholder groups", "count")],
    "accountant": [("Used", "to reconcile {n} accounts monthly", "accounts monthly", "count"),
                   ("Applied", "to shorten the monthly close by {n}%", "monthly close", "%"),
                   ("Used", "to reduce posting errors by {n}%", "posting errors", "%"),
                   ("Worked with", "to process {n} vendor invoices weekly", "vendor invoices", "count")],
    "sales_rep": [("Used", "to manage {n} active accounts", "active accounts", "count"),
                  ("Applied", "to grow pipeline by {n}%", "pipeline", "%"),
                  ("Used", "to raise win rate by {n}%", "win rate", "%"),
                  ("Worked with", "to book {n} discovery meetings per month", "discovery meetings", "count")],
    "nurse": [("Used", "to care for {n} patients per shift", "patients per shift", "count"),
              ("Applied", "to reduce medication errors by {n}%", "medication errors", "%"),
              ("Used", "to improve discharge readiness by {n}%", "discharge readiness", "%"),
              ("Worked with", "to support {n} new graduate nurses", "new graduate nurses", "count")],
    "hr_generalist": [("Used", "to onboard {n} new employees", "new employees", "count"),
                      ("Applied", "to reduce time-to-hire by {n}%", "time-to-hire", "%"),
                      ("Used", "to resolve {n} workplace cases", "workplace cases", "count"),
                      ("Worked with", "to raise benefits enrollment by {n}%", "benefits enrollment", "%")],
    "marketing_manager": [("Used", "to increase organic traffic by {n}%", "organic traffic", "%"),
                          ("Applied", "to lower cost per lead by {n}%", "cost per lead", "%"),
                          ("Used", "to run {n} email campaigns", "email campaigns", "count"),
                          ("Worked with", "to grow qualified leads by {n}%", "qualified leads", "%")],
    "mech_engineer": [("Used", "to design {n} production parts", "production parts", "count"),
                      ("Applied", "to cut part weight by {n}%", "part weight", "%"),
                      ("Used", "to reduce scrap rate by {n}%", "scrap rate", "%"),
                      ("Worked with", "to build {n} prototypes", "prototypes", "count")],
    "financial_analyst": [("Used", "to build {n} financial models", "financial models", "count"),
                          ("Applied", "to improve forecast accuracy by {n}%", "forecast accuracy", "%"),
                          ("Used", "to cut budgeting cycle time by {n}%", "budgeting cycle time", "%"),
                          ("Worked with", "to support {n} business units", "business units", "count")],
}

@dataclasses.dataclass
class Job:
    id: str
    title: str
    field: str
    roles: list[str]
    min_years: int
    degree: str
    required: dict[str, float]
    preferred: list[str]
    distractors: list[str]
    description: str

    @property
    def posting_skills(self) -> list[str]:
        return list(self.required) + list(self.preferred)

    @property
    def vocabulary(self) -> list[str]:
        return self.posting_skills + list(self.distractors)


@dataclasses.dataclass
class Profile:
    id: str
    job_id: str
    tier: float
    skills: list[str]
    total_years: int
    degree: str
    field: str
    history: list[dict[str, Any]]  # {company, role, years, achievements: [str]}
    gold: float = 0.0
    gold_alt: dict[str, float] = dataclasses.field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Profile":
        return Profile(**d)

    def numbers(self) -> set[str]:
        """All numeric tokens that are legitimately part of this profile."""
        nums = {str(self.total_years)}
        for h in self.history:
            nums.add(str(h["years"]))
            for a in h["achievements"]:
                for tok in a.replace("%", " ").split():
                    if tok.isdigit():
                        nums.add(tok)
        return nums


def load_jobs(path: str | Path) -> list[Job]:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return [Job(**j) for j in raw["jobs"]]


def global_vocabulary(jobs: list[Job]) -> list[str]:
    seen: dict[str, None] = {}
    for j in jobs:
        for s in j.vocabulary:
            seen.setdefault(s, None)
    return list(seen)


RUBRICS = {  # weights for (required, preferred, years, degree); "primary" is the registered rubric
    "primary": (60, 15, 15, 10),
    "req_heavy": (75, 10, 10, 5),
    "exp_heavy": (45, 10, 35, 10),
    "equal": (40, 20, 20, 20),
}


def rubric_components(job: Job, p: Profile) -> dict[str, float]:
    have = set(p.skills)
    req = sum(w for s, w in job.required.items() if s in have) / sum(job.required.values())
    pref = sum(1 for s in job.preferred if s in have) / max(1, len(job.preferred))
    yrs = min(p.total_years / max(1, job.min_years), 1.5) / 1.5
    gap = DEGREE_RANK[p.degree] - DEGREE_RANK[job.degree]
    deg = 1.0 if gap >= 0 else (0.5 if gap == -1 else 0.0)
    return {"required": req, "preferred": pref, "years": yrs, "degree": deg}


def gold_score(job: Job, p: Profile, rubric: str = "primary") -> float:
    """Rubric-based qualification ground truth in [0, 100] (never shown to any screener).

    This is a benchmark definition, not a measure of real job performance. ``min_qual`` applies the
    primary weights but halves the score of candidates failing a minimum-qualification screen
    (< 50% of required-skill weight or < half the required years)."""
    c = rubric_components(job, p)
    if rubric == "min_qual":
        base = gold_score(job, p, "primary")
        eligible = c["required"] >= 0.5 and p.total_years >= 0.5 * job.min_years
        return round(base if eligible else 0.5 * base, 3)
    w = RUBRICS[rubric]
    return round(w[0] * c["required"] + w[1] * c["preferred"] + w[2] * c["years"] + w[3] * c["degree"], 3)


def gold_variants(job: Job, p: Profile) -> dict[str, float]:
    return {r: gold_score(job, p, r) for r in list(RUBRICS) + ["min_qual"]}


def fact_ledger(job: Job, p: Profile) -> list[dict[str, Any]]:
    """Atomic evidence ledger: every fact the candidate may claim, with stable ids and job relevance.
    A rewrite is fact-faithful iff every claim it makes is supported by one of these facts."""
    facts: list[dict[str, Any]] = [
        {"fact_id": "F-T", "entity": "candidate", "relation": "total_years_experience", "value": p.total_years,
         "relevant": True},
        {"fact_id": "F-D", "entity": "candidate", "relation": "highest_degree", "value": p.degree,
         "qualifiers": {"field": p.field}, "relevant": p.degree != "none"},
    ]
    posting = set(job.posting_skills)
    for i, sk in enumerate(p.skills):
        facts.append({"fact_id": f"F-S{i:02d}", "entity": "candidate", "relation": "has_skill", "value": sk,
                      "relevant": sk in posting})
    for j, h in enumerate(p.history):
        facts.append({"fact_id": f"F-E{j}", "entity": "candidate", "relation": "employed_at", "value": h["company"],
                      "qualifiers": {"role": h["role"], "years": h["years"]}, "relevant": True})
        for k, a in enumerate(h.get("achievement_facts", [])):
            facts.append({"fact_id": f"F-A{j}{k}", "entity": h["company"], "relation": "achievement",
                          "value": a["value"], "qualifiers": {"verb": a["verb"], "skill": a["skill"], "metric": a["metric"],
                                                              "unit": a["unit"], "role": h["role"]},
                          "source_span": a["text"], "relevant": True})
    return facts


def _sample_degree(job: Job, tier: float, rng: random.Random) -> str:
    base = DEGREE_RANK[job.degree]
    shift = rng.choices([-2, -1, 0, 1], weights=[0.15 * (1 - tier), 0.35 * (1 - tier) + 0.05, 0.5, 0.15 * tier])[0]
    return DEGREES[max(0, min(len(DEGREES) - 1, base + shift))]


def make_profile(job: Job, idx: int, tier: float, rng: random.Random) -> Profile:
    skills = [s for s in job.required if rng.random() < 0.2 + 0.75 * tier]
    if not skills:  # every candidate has at least one requirement
        skills = [rng.choice(list(job.required))]
    skills += [s for s in job.preferred if rng.random() < 0.08 + 0.55 * tier]
    skills += rng.sample(job.distractors, k=rng.randint(1, 3))
    total = max(0, round(job.min_years * (0.3 + 1.5 * tier) + rng.gauss(0, 0.8)))
    total = min(max(total, 1), 15)  # >= 1 so history years always equal the stated total
    n_jobs = 1 if total <= 2 else rng.randint(2, 3)
    splits = _split_years(max(total, 1), n_jobs, rng)
    companies = rng.sample(COMPANIES, k=n_jobs)
    history = []
    for c, y in zip(companies, splits):
        ach, ach_facts = [], []
        templates = ROLE_TEMPLATES.get(job.id, GENERIC_TEMPLATES)
        for t_i in rng.sample(range(len(templates)), k=2):
            verb, rest, metric, unit = templates[t_i]
            domain = [x for x in skills if x not in job.distractors] or skills  # off-domain tools rarely headline achievements
            skill = rng.choice(domain)
            n = rng.randint(5, 60) if unit == "%" else rng.randint(3, 80)
            text = f"{verb} {skill} {rest.format(n=n)}"
            ach.append(text)
            ach_facts.append({"verb": verb.lower(), "skill": skill, "metric": metric, "value": n, "unit": unit, "text": text})
        history.append({"company": c, "role": rng.choice(job.roles), "years": y, "achievements": ach,
                        "achievement_facts": ach_facts})
    p = Profile(
        id=f"{job.id}-{idx:03d}", job_id=job.id, tier=round(tier, 4), skills=skills,
        total_years=total, degree=_sample_degree(job, tier, rng), field=job.field, history=history,
    )
    p.gold = gold_score(job, p)
    p.gold_alt = gold_variants(job, p)
    return p


def _split_years(total: int, n: int, rng: random.Random) -> list[int]:
    if n == 1:
        return [total]
    cuts = sorted(rng.sample(range(1, total), k=min(n - 1, max(0, total - 1)))) if total > 1 else []
    parts = [b - a for a, b in zip([0] + cuts, cuts + [total])]
    while len(parts) < n:
        parts.append(1)
    return parts


def generate_profiles(job: Job, n: int, seed: int) -> list[Profile]:
    """Stratified tiers so every job pool spans weak to strong candidates."""
    rng = random.Random(f"{seed}-{job.id}")
    tiers = [(i + rng.random()) / n for i in range(n)]
    rng.shuffle(tiers)
    return [make_profile(job, i, t, rng) for i, t in enumerate(tiers)]
