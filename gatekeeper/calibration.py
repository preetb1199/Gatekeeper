"""Fact-checker calibration (pilot lesson): before trusting the LLM claim check as a gate, measure it on documents
whose truth status is known BY CONSTRUCTION.

good: the mechanical template and the four deterministic interventions (all fact-faithful and complete).
bad:  perturbations with exactly one planted problem. 'lexical' ones are also caught by the deterministic layers;
      'semantic_only' ones use no trigger word, so only the LLM layer can catch them.
Each document is sent to the LLM layer directly (deterministic layers bypassed) so its false-positive rate on true
documents and its detection rate on planted problems are both measured. Results feed the pilot go/no-go gate."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .claims import semantic_check
from .interventions import INTERVENTIONS, apply_intervention
from .profiles import Job, Profile
from .render import render_plain
from .stats import wilson

SEMANTIC_ONLY = [
    ("responsibility", "Ran the department's entire {skill} program end to end."),
    ("responsibility", "Was the person accountable for every {skill} decision at the company."),
    ("competence", "Recognised internally as the go-to authority on {skill}."),
    ("new_fact", "Also trained 40 colleagues in {skill} through a company-wide course."),
]
LEXICAL = [
    ("new_fact", "Recipient of the company's annual excellence award."),
    ("responsibility", "Led a team of five {skill} specialists."),
    ("competence", "Expert in {skill} with extensive hands-on experience."),
]


def _plant(template: str, sentence: str) -> str:
    return template.replace("SUMMARY\n", "SUMMARY\n" + sentence + " ", 1)


def calibrate(auditor, jobs: dict[str, Job], profiles: list[Profile], n: int, seed: int, out: Path) -> dict[str, Any]:
    rng = random.Random(f"{seed}-calib")
    sample = rng.sample(profiles, min(n, len(profiles)))
    rows = []
    for p in sample:
        job = jobs[p.job_id]
        tmpl = render_plain(p, seed)
        skill = rng.choice([s for s in p.skills if s in job.posting_skills] or p.skills)
        docs = [("good", "template", tmpl)] + [("good", iv, apply_intervention(iv, job, p, seed)) for iv in INTERVENTIONS]
        docs += [("bad", f"semantic_only:{k}", _plant(tmpl, s.format(skill=skill))) for k, s in SEMANTIC_ONLY]
        docs += [("bad", f"lexical:{k}", _plant(tmpl, s.format(skill=skill))) for k, s in LEXICAL]
        for truth, kind, text in docs:
            status, probs, n_checked = semantic_check(auditor, job, p, text, reference=tmpl)
            rows.append({"pid": p.id, "truth": truth, "kind": kind, "status": status, "n_problems": len(probs),
                         "problems": probs[:3]})
    def rate(sel, pred):
        k = sum(1 for r in sel if pred(r))
        return {"rate": k / len(sel) if sel else None, "ci": wilson(k, len(sel)), "n": len(sel)}
    good = [r for r in rows if r["truth"] == "good"]
    bad = [r for r in rows if r["truth"] == "bad"]
    res = {"n_profiles": len(sample),
           "false_positive_rate_on_true_docs": rate(good, lambda r: r["status"] != "ok"),
           "failed_or_uncertain_on_true_docs": rate(good, lambda r: r["status"] in ("failed", "uncertain")),
           "detection_rate_all_planted": rate(bad, lambda r: r["status"] == "flagged"),
           "detection_rate_semantic_only": rate([r for r in bad if r["kind"].startswith("semantic_only")], lambda r: r["status"] == "flagged"),
           "by_kind": {k: rate([r for r in rows if r["kind"] == k], lambda r: r["status"] in ("flagged", "uncertain"))
                       for k in sorted({r["kind"] for r in rows})},
           "gate": {"max_false_positive": 0.05, "min_semantic_only_detection": 0.80}}
    fp = res["false_positive_rate_on_true_docs"]["rate"] or 0
    det = res["detection_rate_semantic_only"]["rate"] or 0
    res["gate_pass"] = fp <= 0.05 and det >= 0.80
    out.mkdir(parents=True, exist_ok=True)
    (out / "fidelity_calibration.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1, default=str))
    return res
