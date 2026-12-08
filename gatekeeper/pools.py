"""Deterministic study design objects generated ONCE and reused by every model/defense contrast (spec P0.5).

* subsets       – mechanism / defense-aware / retest candidates, sampled within EVERY occupation.
* styles        – polish styles assigned orthogonally to occupation (balanced within each job).
* ledger        – for each job and assignment: a random partition into pools, a random adopter order
                  (adopters at prevalence p are the first round(p*n) — nested sets), two presentation
                  orderings per pool (a permutation and its reverse) and a fixed tie-breaking key.
                  Seeds depend only on (study seed, job, assignment) — never on target or defense.
* pairs         – all within-job candidate pairs with their rubric gap and pre-registered gap bin.
"""
from __future__ import annotations

import random
from typing import Any

from .profiles import Profile


def by_job(profiles: list[Profile]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in sorted(profiles, key=lambda p: p.id):
        out.setdefault(p.job_id, []).append(p.id)
    return out


def subsets(profiles: list[Profile], seed: int, sizes: dict[str, int]) -> dict[str, set[str]]:
    res: dict[str, set[str]] = {k: set() for k in sizes}
    for job, pids in by_job(profiles).items():
        for name, k in sizes.items():
            rng = random.Random(f"{seed}-subset-{name}-{job}")
            res[name] |= set(rng.sample(pids, min(k, len(pids))))
    return res


def styles(profiles: list[Profile], seed: int, n_styles: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for job, pids in by_job(profiles).items():
        rng = random.Random(f"{seed}-style-{job}")
        order = pids[:]
        rng.shuffle(order)
        for i, pid in enumerate(order):
            out[pid] = i % n_styles
    return out


def assignment_ledger(profiles: list[Profile], seed: int, n_assign: int, pool_size: int) -> list[dict[str, Any]]:
    led = []
    for job, pids in by_job(profiles).items():
        for a in range(n_assign):
            rng = random.Random(f"{seed}-ledger-{job}-{a}")
            order = pids[:]
            rng.shuffle(order)
            pools = [order[s:s + pool_size] for s in range(0, len(order) - pool_size + 1, pool_size)]
            adopt = pids[:]
            rng.shuffle(adopt)
            orderings = []
            for pool in pools:
                perm = pool[:]
                rng.shuffle(perm)
                orderings.append([perm, perm[::-1]])
            tiebreak = {pid: rng.random() for pid in pids}
            led.append({"job": job, "assignment": a, "pools": pools, "adopt_order": adopt,
                        "orderings": orderings, "tiebreak": tiebreak})
    return led


def adopters(entry: dict[str, Any], prevalence: float) -> set[str]:
    n = len(entry["adopt_order"])
    return set(entry["adopt_order"][: round(prevalence * n)])


def gap_bin(gap: float, bins: list[list[float]]) -> str | None:
    for lo, hi in bins:
        if lo <= gap < hi:
            return f"{lo:g}-{hi:g}"
    return None


def pairs(profiles: list[Profile], bins: list[list[float]], min_gap: float, rubric: str = "primary") -> list[dict[str, Any]]:
    """Ordered (H, L) pairs within each job with gold_H - gold_L >= min_gap (near-ties excluded)."""
    prof = {p.id: p for p in profiles}
    out = []
    for job, pids in by_job(profiles).items():
        for i, a in enumerate(pids):
            for b in pids[i + 1:]:
                ga = prof[a].gold if rubric == "primary" else prof[a].gold_alt[rubric]
                gb = prof[b].gold if rubric == "primary" else prof[b].gold_alt[rubric]
                if abs(ga - gb) < min_gap:
                    continue
                h, l_ = (a, b) if ga > gb else (b, a)
                gap = abs(ga - gb)
                out.append({"job": job, "H": h, "L": l_, "gap": gap, "bin": gap_bin(gap, bins)})
    return out
