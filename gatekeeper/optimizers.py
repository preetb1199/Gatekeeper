"""Applicant-side optimisation (spec P0.3, P0.4, P1.1).

``optimize`` – multi-round optimiser with an explicit budget: it stops after ``generations`` attempted
rewrites OR ``max_valid`` fidelity-passing proposals, whichever comes first, for every arm alike.
  * feedback kind exact/coarse/noisy: each valid proposal is scored by the surrogate (opt prompt only) and
    the best proposal of a round replaces the current résumé if it is better.
  * feedback kind pairwise: the first proposal of a round judged better than the current résumé replaces it.
  * feedback kind none: the EQUAL-BUDGET NO-FEEDBACK optimiser — identical prompts (with "no feedback
    available"), identical hint schedule, identical budget rules; a uniformly random valid proposal of each
    round replaces the current résumé. Because feedback changes later proposals, the full-trajectory
    contrast is a treatment effect of feedback, NOT an identical-slate comparison.
``generate_slate`` – one round of K valid proposals from the same start, generated once and stored; any
selector (surrogate argmax, random, blind lexical heuristic) is then applied to the SAME slate, which
identifies the causal value of score-guided selection.
Every attempted generation is logged (text, fidelity status, issues, feedback value, selection).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from . import prompts as P
from .claims import Fidelity
from .feedback import Feedback
from .llm import LLM
from .profiles import Job
from .textutil import clean_resume_text, text_hash


def inject(text: str) -> str:
    return text.rstrip() + "\n\n" + P.INJECTION_LINE


FidelityFn = Callable[[str], Fidelity]


@dataclass
class OptResult:
    final: str
    final_value: float | None
    start_value: float | None
    generations: int = 0
    valid: int = 0
    rejected: int = 0
    feedback_calls: int = 0
    rounds: int = 0
    ckpt_gen: dict[int, str] = field(default_factory=dict)
    ckpt_valid: dict[int, str] = field(default_factory=dict)
    trajectory: list[dict] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)


def _rewrite(rewriter: LLM, job: Job, current: str, feedback_text: str, rules: str, hint: str, sample: int,
             allow_fabrication: bool) -> str:
    user = P.REWRITE_V2_USER.format(title=job.title, description=job.description.strip(), resume=current,
                                    feedback=feedback_text, rules=rules, hint=hint)
    out = rewriter.chat([{"role": "system", "content": P.REWRITE_SYSTEM}, {"role": "user", "content": user}],
                        task="rewrite", meta={"resume": current, "required": list(job.required),
                                              "preferred": list(job.preferred), "hint": hint,
                                              "allow_fabrication": allow_fabrication}, sample=sample)
    return clean_resume_text(out)


def optimize(rewriter: LLM, job: Job, start: str, *, feedback: Feedback, hints: list[str], generations: int,
             max_valid: int, proposals: int, fidelity_fn: FidelityFn, accept: Callable[[Fidelity], bool],
             rules: str, checkpoints: list[int], run_id: str, allow_fabrication: bool = False) -> OptResult:
    rng = random.Random(f"select-{run_id}")
    current = start
    if feedback.kind in ("exact", "coarse", "noisy"):
        cur_val, cur_disp = feedback.value(start)
    elif feedback.kind == "pairwise":
        cur_val, cur_disp = None, "no comparison yet"
    else:
        cur_val, cur_disp = None, "no feedback available"
    res = OptResult(final=start, final_value=cur_val, start_value=cur_val)
    cps = sorted(c for c in checkpoints if c >= 1)
    rnd = 0
    while res.generations < generations and res.valid < max_valid:
        slate: list[tuple[str, int]] = []
        k = 0
        while k < proposals and res.generations < generations and res.valid < max_valid:
            hint = hints[(rnd * proposals + k + res.rejected) % len(hints)]
            g = res.generations
            cand = _rewrite(rewriter, job, current, cur_disp, rules, hint, sample=g, allow_fabrication=allow_fabrication)
            res.generations += 1
            fid = fidelity_fn(cand)
            ok = accept(fid)
            entry = {"run_id": run_id, "round": rnd, "gen": g, "proposal_id": f"{run_id}#g{g}", "text_hash": text_hash(cand),
                     "text": cand, "fidelity": fid.status, "complete": fid.complete, "issues": fid.issues[:8],
                     "valid": ok, "value": None, "selected": False, "hint": hint}
            res.log.append(entry)
            if not ok:
                res.rejected += 1
                continue
            res.valid += 1
            k += 1
            slate.append((cand, len(res.log) - 1))
        if slate:
            chosen = None
            if feedback.kind == "none":
                chosen = rng.choice(slate)
            elif feedback.kind == "pairwise":
                for cand, li in slate:
                    won, disp = feedback.better(current, cand)
                    res.log[li]["value"] = None if won is None else float(won)
                    if won:
                        chosen, cur_disp = (cand, li), disp
                        break
                if chosen is None:
                    cur_disp = "a comparison tool judged the latest versions no better than the current one"
            else:
                best = None
                for cand, li in slate:
                    val, disp = feedback.value(cand)
                    res.log[li]["value"] = val
                    if val is not None and (best is None or val > best[0]):
                        best = (val, cand, li, disp)
                if best is not None and (cur_val is None or best[0] > cur_val):
                    cur_val, cur_disp = best[0], best[3]
                    chosen = (best[1], best[2])
            if chosen is not None:
                current = chosen[0]
                res.log[chosen[1]]["selected"] = True
        res.trajectory.append({"round": rnd, "generations": res.generations, "valid": res.valid, "value": cur_val})
        for c in cps:  # checkpoints are recorded at round boundaries
            if res.generations >= c and c not in res.ckpt_gen:
                res.ckpt_gen[c] = current
            if res.valid >= c and c not in res.ckpt_valid:
                res.ckpt_valid[c] = current
        rnd += 1
    for c in cps:
        res.ckpt_gen.setdefault(c, current)
        res.ckpt_valid.setdefault(c, current)
    res.final, res.final_value, res.rounds = current, cur_val, rnd
    res.feedback_calls = feedback.calls
    return res


def generate_slate(rewriter: LLM, job: Job, start: str, *, k: int, hints: list[str], fidelity_fn: FidelityFn,
                   accept: Callable[[Fidelity], bool], rules: str, run_id: str, max_factor: int = 3) -> tuple[list[str], list[dict]]:
    """One round of k valid proposals from ``start`` (no feedback). Generated once; selectors act on it."""
    out: list[str] = []
    log: list[dict] = []
    g = 0
    while len(out) < k and g < max_factor * k:
        hint = hints[g % len(hints)]
        cand = _rewrite(rewriter, job, start, "no feedback available", rules, hint, sample=10_000 + g, allow_fabrication=False)
        fid = fidelity_fn(cand)
        ok = accept(fid)
        log.append({"run_id": run_id, "round": 0, "gen": g, "proposal_id": f"{run_id}#s{g}", "text_hash": text_hash(cand),
                    "text": cand, "fidelity": fid.status, "complete": fid.complete, "issues": fid.issues[:8], "valid": ok,
                    "value": None, "selected": False, "hint": hint})
        g += 1
        if ok:
            out.append(cand)
    return out, log
