"""Command line (schema 2.0).

  python -m gatekeeper.cli estimate      configs/full.yaml   # cost/call upper bound by model and stage
  python -m gatekeeper.cli run           configs/pilot.yaml  # check -> profiles -> generate -> evaluate -> listwise -> analyse
  python -m gatekeeper.cli analyse       configs/full.yaml   # re-run the analysis only
  python -m gatekeeper.cli human-package configs/full.yaml   # build the three human-study instruments
  python -m gatekeeper.cli human-analyse configs/full.yaml   # analyse returned annotations (+ re-run analysis)
  python -m gatekeeper.cli power-sim     configs/full.yaml   # Monte-Carlo power / type-I / coverage -> docs/POWER.md
  python -m gatekeeper.cli calibrate     configs/pilot_r2.yaml  # fact-checker FP / detection on known-truth documents
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .analysis2 import Analysis2
from .config import Config
from .experiment2 import Experiment, JsonlStore, score_key
from .llm import BudgetExceeded, PermanentAPIError
from .report2 import write_all

TOK = {"score": (950, 60), "rewrite": (1500, 500), "polish": (1200, 500), "extract": (950, 120),
       "canonicalize": (900, 400), "claim_check": (2000, 450), "pairwise": (2300, 20), "listwise": (6500, 80)}


def estimate(cfg: Config, exp: Experiment, acceptance: float = 0.6, det_pass: float = 0.75) -> dict:
    """Upper-bound estimate. `acceptance` = assumed share of proposals passing all fidelity checks;
    `det_pass` = share passing the deterministic layers (these get an LLM claim check). Re-run with
    the pilot's measured rates before the confirmatory run."""
    b = cfg.budget
    G, K = int(b["generations"]), int(b.get("slate_size", 8))
    nj = len(exp.jobs)
    P = nj * cfg.profiles_per_job
    M = nj * min(cfg.subsets.get("mechanism", 0), cfg.profiles_per_job)
    DA = nj * min(cfg.subsets.get("defense_aware", 0), cfg.profiles_per_job) if cfg.defense_aware.get("enabled") else 0
    RT = nj * min(cfg.subsets.get("retest", 0), cfg.profiles_per_job)
    T = exp.targets
    r = cfg.roles
    sem = cfg.fidelity.get("semantic_on_proposals", True)
    calls: dict[tuple[str, str], float] = {}

    def add(model, kind, n):
        if model and n:
            calls[(model, kind)] = calls.get((model, kind), 0) + n
    valid = G * acceptance
    # ---- generation
    one_shot = 1 / max(acceptance, 0.1)
    n_opt_core = 2  # nofb_kw, fb_kw
    mech_arms = [a for a in ("nofb_neu", "fb_neu", "fb_kw_coarse", "fb_kw_pair", "fb_kw_noisy", "free", "raw_fb", "selective")
                 if a in cfg.mechanism_arms]
    n_fb_mech = sum(a not in ("nofb_neu",) for a in mech_arms)
    oracle = "oracle" in cfg.mechanism_arms
    gens = P * (2 * one_shot + n_opt_core * G + 4) + M * (len(mech_arms) * G + (len(T) * G if oracle else 0)
                                                        + (K / acceptance if "slate" in cfg.mechanism_arms else 0)) + DA * 2 * G
    add(r["rewriter"], "rewrite", gens)
    add(r.get("auditor"), "claim_check", (gens * det_pass if sem else 0) + P * 8 + M * 12)
    add(exp.sur, "score", P * valid + M * (n_fb_mech * valid) + DA * 2 * valid + M * K)
    if "fb_kw_pair" in mech_arms:
        add(exp.sur, "pairwise", M * valid)
    if oracle:
        for t in T:
            add(t, "score", M * valid)
    add(r["extractor"], "extract", DA * valid)
    add(r["canonicalizer"], "canonicalize", DA * valid)
    # ---- evaluation
    D = cfg.defenses_core
    core_docs = 7
    for t in T:
        n = P * core_docs * len(D) + P * len(cfg.two_ticket_arms) * 2 + P * 2 + P * (1 if cfg.oracle_factsheet else 0)
        n += M * (len(mech_arms) + (len(T) if oracle else 0) + K + 4 * 3 + 2 * len(b["checkpoints"])) + M + DA * 4
        n += RT * 2 * len(cfg.retest.get("variants", []))
        add(t, "score", n)
    add(r["extractor"], "extract", P * core_docs + M * 4 + DA * 2)
    add(r["canonicalizer"], "canonicalize", P * core_docs + DA * 2)
    add(r["hirer_rewriter"], "polish", P * len(cfg.two_ticket_arms))
    lw = cfg.listwise
    if lw.get("enabled"):
        n_rank = nj * (cfg.profiles_per_job // cfg.pool_size) * int(lw.get("assignments", 4)) * len(lw.get("prevalence", [])) * 2
        for t in (lw.get("targets") or T[:1]):
            add(t, "listwise", n_rank)
    usd, total, per_model = 0.0, 0, {}
    for (mname, kind), n in calls.items():
        spec = cfg.models[mname]
        tin, tout = TOK[kind]
        c = 0.0 if spec.get("provider") == "mock" else n * (tin * spec.get("price_in", 0.15) + tout * spec.get("price_out", 0.6)) / 1e6
        usd += c
        total += int(n)
        per_model[mname] = per_model.get(mname, 0) + c
    return {"assumed_acceptance": acceptance, "calls": total, "usd": round(usd, 2),
            "usd_by_model": {k: round(v, 2) for k, v in sorted(per_model.items())},
            "profiles": P, "mechanism_subset": M, "defense_aware_subset": DA}


def load_dotenv(path: str = ".env") -> None:
    """Load non-secret or local env vars, falling back to ~/.research_secrets/.env without printing values."""
    candidates = [Path(path), Path.home() / ".research_secrets" / ".env"]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _setup_logging(cfg: Config) -> logging.Logger:
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(Path(cfg.results_dir) / f"{cfg.run_name}.log")])
    return logging.getLogger("gatekeeper")


def run(cfg_path: str, stages: list[str], acceptance: float = 0.6) -> int:
    load_dotenv()
    cfg = Config.load(cfg_path)
    log = _setup_logging(cfg)
    exp = Experiment(cfg)
    mock = all(m.get("provider") == "mock" for m in cfg.models.values())
    est = estimate(cfg, exp, acceptance)
    (exp.out / "estimate.json").write_text(json.dumps(est, indent=2))
    if stages == ["estimate"]:
        print(json.dumps(est, indent=2))
        return 0
    if stages == ["power-sim"]:
        return power_sim(cfg)
    if stages == ["calibrate"]:
        from .calibration import calibrate
        try:
            bad = [m for m in exp.check_models() if m == cfg.roles.get("auditor")]
            if bad:
                return 2
            profiles = exp.stage_profiles()
            res = calibrate(exp.auditor, exp.job_by_id, profiles, int(cfg.human.get("n_calibration", 24)), cfg.seed, exp.out)
        except (BudgetExceeded, PermanentAPIError) as e:
            log.error("STOPPED: %s", e)
            return 2
        print(json.dumps(res, indent=1, default=str))
        log.info("fact-checker calibration gate: %s (spent $%.2f)", "PASS" if res["gate_pass"] else "FAIL", exp.tracker.spent)
        return 0 if res["gate_pass"] else 3
    if "generate" in stages and est["usd"] > cfg.budget_usd * 1.5:
        log.error("estimated cost $%.2f is far above budget_usd=$%.2f; lower sizes or raise the budget.", est["usd"], cfg.budget_usd)
        return 2
    try:
        if "check" in stages:
            bad = exp.check_models()
            if bad:
                log.error("models failed the connection check: %s — fix keys/model ids (never silently substitute) and re-run", bad)
                return 2
        exp.write_manifest()
        profiles = exp.stage_profiles()
        design = exp.design(profiles)
        docs = exp.stage_generate(profiles) if "generate" in stages else JsonlStore(exp.out / "docs.jsonl", "doc_id")
        if "evaluate" in stages:
            scores = exp.stage_evaluate(profiles, docs)
            lw = exp.stage_listwise(profiles, docs)
        else:
            scores = JsonlStore(exp.out / "scores.jsonl", score_key)
            lw = JsonlStore(exp.out / "listwise.jsonl", "key")
        if "human-package" in stages:
            from .human2 import build_package
            n = build_package(exp, profiles, docs.rows, design, scores.rows)
            log.info("human-study package written to %s: %s", exp.out / "human_eval", n)
            return 0
        if "analyse" in stages:
            props = JsonlStore(exp.out / "proposals.jsonl", "proposal_id")
            f = Analysis2(cfg, profiles, docs.rows, list(scores.rows.values()), list(lw.rows.values()), design,
                          list(props.rows.values())).run()
            if (exp.out / "human_eval" / "annotations").exists():
                from .human2 import analyse as human_analyse
                f["human"] = human_analyse(exp.out, scores.rows.values(), exp.targets)
            f["cost"] = {"spent_usd": round(exp.tracker.spent, 4), "api_calls": exp.tracker.calls,
                         "cache_hits": exp.tracker.cached, "by_model_task": exp.tracker.by_task, "estimate": est}
            (exp.out / "findings.json").write_text(json.dumps(f, indent=1, default=str))
            write_all(exp.out, Path("paper/generated"), f, mock)
            log.info("done: %s", exp.out / "FINAL_REPORT.md")
    except BudgetExceeded as e:
        log.error("STOPPED: %s. Everything so far is cached; raise budget_usd and re-run the same command.", e)
        return 2
    except PermanentAPIError as e:
        log.error("STOPPED: %s. Fix the problem and re-run the same command; finished work is kept.", e)
        return 2
    return 0


def power_sim(cfg: Config) -> int:
    from .stats import simulate_design
    nj = len(Experiment(cfg).jobs)
    rows = []
    for eff in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        for sd_job in (0.5, 1.0, 2.0):
            r = simulate_design(n_jobs=nj, n_cand=cfg.profiles_per_job, n_targets=len(cfg.roles["targets"]), effect=eff,
                                sd_job_effect=sd_job, reps=1000, alpha=float(cfg.stats.get("alpha", 0.05)), seed=1)
            rows.append({"effect_points": eff, "sd_between_occupations": sd_job, **r})
    lines = ["# Power, type-I error and CI coverage of the primary C1 test (auto-generated)", "",
             f"Design: {nj} occupations x {cfg.profiles_per_job} candidates x {len(cfg.roles['targets'])} targets; one-sided "
             "t-test on occupation-level paired differences (df = J-1); 1000 Monte-Carlo replicates per cell.",
             "Effect = true mean held-out score difference (feedback − no feedback) in screener points.", "",
             "| effect | between-occupation SD | rejection rate (power; type-I at 0) | 95% CI coverage |", "|---|---|---|---|"]
    lines += [f"| {r['effect_points']} | {r['sd_between_occupations']} | {r['power_or_type1']:.3f} | {r['ci_coverage']:.3f} |" for r in rows]
    lines += ["", "Reading: with 12 occupations, power is driven by between-occupation heterogeneity of the effect, not by the",
              "number of candidates. If the pilot shows occupation SD > 1 point, either expect power only for effects >= ~2 points",
              "or add occupations (the design supports any number)."]
    Path("docs").mkdir(exist_ok=True)
    Path("docs/POWER.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gatekeeper")
    ap.add_argument("command", choices=["run", "estimate", "analyse", "human-package", "human-analyse", "power-sim", "calibrate"])
    ap.add_argument("config")
    ap.add_argument("--acceptance", type=float, default=0.6, help="assumed proposal acceptance rate for the estimate")
    a = ap.parse_args(argv)
    if a.command == "estimate":
        return run(a.config, ["estimate"], a.acceptance)
    if a.command == "power-sim":
        return run(a.config, ["power-sim"])
    if a.command == "calibrate":
        return run(a.config, ["calibrate"])
    if a.command in ("analyse", "human-analyse"):
        return run(a.config, ["analyse"])
    if a.command == "human-package":
        return run(a.config, ["human-package"])
    return run(a.config, ["check", "generate", "evaluate", "analyse"], a.acceptance)


if __name__ == "__main__":
    raise SystemExit(main())
