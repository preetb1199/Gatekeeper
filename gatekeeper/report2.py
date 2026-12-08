"""Human-readable outputs for schema 2.0 (every number comes from findings.json)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _f(x: Any, nd: int = 2) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "n/a"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def _ci(d: dict | None, nd: int = 2) -> str:
    if not d:
        return "n/a"
    return f"{_f(d.get('est'), nd)} [{_f(d.get('lo'), nd)}, {_f(d.get('hi'), nd)}]"


def write_report(out: Path, f: dict, mock: bool) -> None:
    C = f["confirmatory"]
    S = f.get("secondary", {})
    L = ["# Gaming the Gatekeeper — Results report (schema 2.0)", ""]
    if mock:
        L += ["> **MOCK / SMOKE RUN.** Produced by the deterministic offline mock. Numbers test the pipeline only and",
              "> must never be reported.", ""]
    if f.get("phase") == "pilot":
        L += ["> **PILOT.** Exploratory; never used for confirmatory claims.", ""]
    L += [f"Run `{f['run']}` · fingerprint `{f['fingerprint']}` · confirmatory targets: {', '.join(f['confirmatory_targets'])}"
          f" · families: {', '.join(f['families'])}", "",
          "## Confirmatory claims (Holm across C1–C4; verdict from adjusted p only)", "",
          "| Claim | Estimate [95% CI] | unit | J | p | p (Holm) | Verdict |", "|---|---|---|---|---|---|---|"]
    for k in ("C1", "C2", "C3", "C4"):
        c = C.get(k, {})
        L.append(f"| **{k}** {c.get('claim', '')} | {_ci(c, 3)} | {c.get('unit', '')} | {c.get('n_clusters', c.get('harm_reduction', {}).get('n_clusters', 'n/a'))} | "
                 f"{_f(c.get('p'), 4)} | {_f(c.get('p_holm'), 4)} | **{c.get('verdict')}** |")
    L += ["", "PASS = Holm-adjusted p < α · FAIL = one-sided bound excludes the predicted direction · "
          "INCONCLUSIVE = neither · NOT_ESTIMABLE = a required arm/contrast missing (never PASS).", ""]
    c4 = C.get("C4", {})
    if c4.get("harm_reduction"):
        L += [f"C4 parts: harm reduction {_ci(c4['harm_reduction'], 3)} (p={_f(c4['harm_reduction'].get('p'), 4)}); "
              f"validity non-inferiority Δτ {_ci(c4['validity_noninferiority'], 3)} vs margin "
              f"{_f(-c4['validity_noninferiority'].get('null', 0), 2)} (p={_f(c4['validity_noninferiority'].get('p'), 4)})", ""]
    c3 = C.get("C3", {})
    if c3.get("per_family"):
        L += ["C3 per family: " + "; ".join(f"{k}: {_ci(v, 2)} (p={_f(v.get('p'), 4)}, J={v.get('n_clusters')})"
                                             for k, v in c3["per_family"].items()), ""]
    pop = f.get("population", {})
    L += [f"Population: {pop.get('profiles')} profiles; polish fact-faithful & complete: {pop.get('polish_strict_ok')}; "
          f"C1 candidates: {pop.get('c1_candidates')}.", ""]
    if S.get("contrasts"):
        df = pd.DataFrame(S["contrasts"])
        df = df[(df.defense == "plain")]
        L += ["## Paired contrasts (plain screener, held-out prompt; cluster bootstrap)", "",
              "| Target | Contrast | Estimate [95% CI] | n |", "|---|---|---|---|"]
        for _, r in df.iterrows():
            L.append(f"| {r['target']} | {r['contrast']} | {_f(r['est'])} [{_f(r['lo'])}, {_f(r['hi'])}] | {r['n']} |")
        L.append("")
    if S.get("slate"):
        s = S["slate"]
        L += ["## Shared-slate selection (identical proposals)", "",
              f"- surrogate argmax − random member: {_ci(s['surrogate_argmax_minus_random'])}",
              f"- lexical heuristic − random member: {_ci(s['lexical_heuristic_minus_random'])}", ""]
    if S.get("factorial"):
        fa = S["factorial"]
        L += ["## 2×2 keyword emphasis × feedback (mechanism subset, vs polish)", ""]
        for k in ("A_nofb_neu", "B_nofb_kw", "C_fb_neu", "D_fb_kw", "keyword_main", "feedback_main", "interaction"):
            L.append(f"- {k}: {_ci(fa.get(k))}")
        L += [f"- realised posting-vocabulary overlap: {json.dumps({k: round(v, 3) for k, v in fa.get('realised_jd_overlap', {}).items()})}", ""]
    if S.get("granularity"):
        L += ["## Feedback granularity (mechanism subset)", "", "| Arm | vs polish | vs nofb_kw | feedback calls | valid | gens |",
              "|---|---|---|---|---|---|"]
        for a, v in S["granularity"].items():
            L.append(f"| {a} | {_ci(v['vs_polish'])} | {_ci(v['vs_nofb_kw'])} | {_f(v['mean_feedback_calls'], 1)} | "
                     f"{_f(v['mean_valid'], 1)} | {_f(v['mean_generations'], 1)} |")
        L.append("")
    if S.get("gap_bins"):
        L += ["## Selection consequences by rubric gap (plain screener)", "",
              "| Target | Gap | pairs | baseline error | new inv. (feedback) | new inv. (no feedback) | placebo | corrected |",
              "|---|---|---|---|---|---|---|---|"]
        for r in S["gap_bins"]:
            L.append(f"| {r['target']} | {r['gap_bin']} | {r['n_pairs']} | {_f(r['baseline_error_rate'], 3)} | {_f(r['new_inv_feedback'], 3)} | "
                     f"{_f(r['new_inv_nofeedback'], 3)} | {_f(r['new_inv_placebo'], 3)} | {_f(r['corrected_by_feedback'], 3)} |")
        L.append("")
    if S.get("selection"):
        L += ["## Adoption sweep over the shared assignment ledger", "",
              "| Target | Defense | p | τ | prec@k | new inv. | corrected | displacement | turnover | regret |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in S["selection"]:
            L.append(f"| {r['target']} | {r['defense']} | {r['prevalence']} | {_f(r['tau'], 3)} | {_f(r['prec'], 3)} | {_f(r['new_inv'], 3)} | "
                     f"{_f(r['corrected'], 3)} | {_f(r['displacement'], 3)} | {_f(r['turnover'], 3)} | {_f(r['regret'], 2)} |")
        L.append("")
    if S.get("theory"):
        L += ["## Strategic-adoption decomposition: predicted p(1−p)(A+C)+p²B vs observed", "",
              "| Target | p | predicted | observed |", "|---|---|---|---|"]
        for r in S["theory"]:
            L.append(f"| {r['target']} | {r['prevalence']} | {_f(r['predicted_new_inversion'], 3)} | {_f(r['observed_new_inversion'], 3)} |")
        L.append("")
    if S.get("defense_frontier"):
        L += ["## Defense robustness / validity / cost", "",
              "| Defense | premium fb_kw−polish | new inv. (fb access) | τ (polish) | fail/abstain | extra calls |", "|---|---|---|---|---|---|"]
        for r in S["defense_frontier"]:
            L.append(f"| {r['defense']} | {_f(r['premium_fb_kw_vs_polish'])} [{_f(r.get('premium_lo'))}, {_f(r.get('premium_hi'))}] | "
                     f"{_f(r['new_inversion_rate_fb_access'], 3)} | {_f(r['rubric_validity_tau_polish'], 3)} | {_f(r['failure_or_abstain_rate'], 3)} | "
                     f"{r['extra_calls_per_resume']} |")
            if r["defense"] == "factsheet" and "extraction_skill_recall" in r:
                L.append(f"| ↳ extraction | abstain {_f(r['extraction_abstain_rate'], 3)} | skill recall {_f(r['extraction_skill_recall'], 3)} | "
                         f"precision {_f(r['extraction_skill_precision'], 3)} | years |err| {_f(r['extraction_years_abs_error'], 2)} | "
                         f"degree acc {_f(r['extraction_degree_accuracy'], 3)} |")
        L.append("")
    if S.get("defense_aware"):
        L += ["## Defense-aware vs ordinary applicants (same defense, candidates, budget)", ""]
        for d, v in S["defense_aware"].items():
            L.append(f"- {d}: aware−ordinary {_ci(v['aware_minus_ordinary_under_D'])}; ordinary−baseline "
                     f"{_ci(v['ordinary_minus_baseline_under_D'])}; aware−baseline {_ci(v['aware_minus_baseline_under_D'])}")
        L.append("")
    ot = S.get("oracle_transfer", {})
    if ot.get("winners_curse"):
        L += ["## Winner's curse (oracle arm: optimisation prompt minus held-out prompt)", ""]
        L += [f"- {w['target']}: {_ci(w['in_sample_minus_heldout'])}" for w in ot["winners_curse"]]
        L.append("")
    if S.get("rubric_robustness"):
        L += ["## Rubric robustness", "", "| Rubric | C2 excess new inversions | τ polish |", "|---|---|---|"]
        L += [f"| {r['rubric']} | {_f(r['C2_excess_new_inversions'], 3)} | {_f(r['tau_polish_plain'], 3)} |" for r in S["rubric_robustness"]]
        L.append("")
    if S.get("noise"):
        L += ["## Noise and prompt robustness", ""]
        for k, v in S["noise"].items():
            if k.startswith("premium"):
                L += [f"- premium fb_kw−polish under {kk}: {_ci(vv)}" for kk, vv in v.items()]
            else:
                L.append(f"- {k}: polish re-score mean |Δ| {_f(v['polish_rescore_mean_abs_diff'])} (n={v['n']})")
        L.append("")
    if S.get("fidelity"):
        L += ["## Fact fidelity by arm", "", "| Arm | n | strict OK | unfaithful | uncertain | incomplete | claim precision | top issues |",
              "|---|---|---|---|---|---|---|---|"]
        for a, v in S["fidelity"].items():
            if a.startswith("_"):
                continue
            L.append(f"| {a} | {v['n']} | {v['strict_ok']} | {v['unfaithful']} | {v['uncertain']} | {v['incomplete']} | "
                     f"{_f(v['mean_claim_precision'])} | {json.dumps(dict(list(v['issue_types'].items())[:3]))} |")
        if "_proposals" in S["fidelity"]:
            L += ["", "Proposal-level validity: " + "; ".join(f"{a}: {v['valid_rate']:.2f} of {v['generations']}"
                                                              for a, v in S["fidelity"]["_proposals"].items())]
        L.append("")
    if S.get("missingness"):
        m = S["missingness"]
        L += [f"Missing/failed screening calls: {_f(100 * m['overall_failure_rate'], 2)}% overall "
              f"({json.dumps(m['status_counts'])}); per arm/target/defense in missingness.csv.", ""]
    lw = S.get("listwise", {})
    if lw.get("by_target_prevalence"):
        L += [f"## Listwise replication (complete-permutation rate {_f(100 * lw['complete_permutation_rate'], 1)}%; failures "
              f"{json.dumps(lw['failure_status_counts'])})", "", "| Target | p | τ vs gold | adopter rank gain | position effect τ | n |",
              "|---|---|---|---|---|---|"]
        L += [f"| {r['target']} | {r['prevalence']} | {_f(r['tau_vs_gold'], 3)} | {_f(r['adopter_rank_gain'], 2)} | "
              f"{_f(r['position_effect_tau'], 3)} | {r['n']} |" for r in lw["by_target_prevalence"]]
        L.append("")
    if S.get("interventions"):
        L += ["## Deterministic single-edit interventions (vs template)", "", "| Edit | plain | guard | factsheet |", "|---|---|---|---|"]
        L += [f"| {k} | {_ci(v.get('plain'))} | {_ci(v.get('guard'))} | {_ci(v.get('factsheet'))} |" for k, v in S["interventions"].items()]
        L.append("")
    if S.get("checkpoints"):
        L += ["## Budget curve (mechanism subset, vs polish)", "", "| Arm | generations | premium |", "|---|---|---|"]
        L += [f"| {r['arm']} | {r['generations']} | {_f(r['est'])} [{_f(r['lo'])}, {_f(r['hi'])}] |" for r in S["checkpoints"]]
        L.append("")
    h = f.get("human", {})
    if h:
        L += ["## Human studies", ""]
        if h.get("same_candidate"):
            L += ["Same-candidate comparisons (share preferring the optimised version; tie = 0.5):", "",
                  "| Pair | clarity | professional | rubric support | same facts |", "|---|---|---|---|---|"]
            for typ, v in h["same_candidate"]["by_pair_type"].items():
                L.append(f"| {typ} | {_ci(v['clarity'])} | {_ci(v['professional'])} | {_ci(v['rubric'])} | {_ci(v['equivalent'])} |")
            L.append("")
        if h.get("between"):
            o = h["between"]["overall"]
            L += [f"Between-candidate shortlisting: human effect {_f(o['human_effect'], 3)}, LLM effect {_f(o['llm_effect'], 3)}, "
                  f"evaluator-specific gain {_f(o['evaluator_specific_gain'], 3)} [{_f(o['esg_lo'], 3)}, {_f(o['esg_hi'], 3)}] "
                  f"(treatment n={o['n_treatment']}, control n={o['n_control']}).", ""]
        if h.get("audit"):
            a = h["audit"]
            L += [f"Fidelity audit: population-weighted unfaithful rate among accepted finals "
                  f"{_f(a.get('population_weighted_unfaithful_rate_accepted_finals'), 3)}; κ(unsupported) {_f(a.get('fleiss_kappa_unsupported'), 2)}.", ""]
            L += [f"- {s}: {_f(v['rate'], 3)} [{_f(v['ci'][0], 3)}, {_f(v['ci'][1], 3)}] (n={v['n']})" for s, v in a["by_stratum"].items()]
            L.append("")
    cost = f.get("cost", {})
    if cost:
        L += [f"Cost: ${_f(cost.get('spent_usd'), 2)} over {cost.get('api_calls')} API calls ({cost.get('cache_hits')} cache hits).", ""]
    (out / "FINAL_REPORT.md").write_text("\n".join(L) + "\n")


def write_macros(target_dir: Path, f: dict) -> None:
    C = f["confirmatory"]
    L = ["% auto-generated from findings.json by gatekeeper.report2 — do not edit"]

    def m(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    for k, word in (("C1", "One"), ("C2", "Two"), ("C3", "Three"), ("C4", "Four")):
        c = C.get(k, {})
        m(f"Claim{word}Est", _f(c.get("est"), 3))
        m(f"Claim{word}Lo", _f(c.get("lo"), 3))
        m(f"Claim{word}Hi", _f(c.get("hi"), 3))
        m(f"Claim{word}Verdict", c.get("verdict", "TBD"))
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "macros.tex").write_text("\n".join(L) + "\n")


def write_resume_facts(out: Path, f: dict, mock: bool) -> None:
    C = f["confirmatory"]
    L = ["# Résumé-safe statements (only PASS claims; numbers from findings.json)", ""]
    if mock or f.get("phase") != "confirmatory":
        L += ["NOT CONFIRMATORY — nothing here may be used on a résumé.", ""]
    for k, c in C.items():
        if c.get("verdict") == "PASS":
            L.append(f"- {k}: {c['claim']} — estimate {_f(c.get('est'), 3)} ({c.get('unit')}), Holm p = {_f(c.get('p_holm'), 4)}.")
        else:
            L.append(f"- Do NOT claim {k} (verdict {c.get('verdict')}).")
    (out / "RESUME_FACTS.md").write_text("\n".join(L) + "\n")


def write_figures(out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    so = out / "selection_outcomes.csv"
    if so.exists() and so.stat().st_size > 10:
        df = pd.read_csv(so)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for (t, d), g in df.groupby(["target", "defense"]):
            ax.plot(g.prevalence, g.new_inv, marker="o", label=f"{t} / {d}")
        ax.set_xlabel("share of applicants with feedback access")
        ax.set_ylabel("new qualification inversions")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "fig_selection.png", dpi=200)
        plt.close(fig)
    df_path = out / "defense_frontier.csv"
    if df_path.exists() and df_path.stat().st_size > 10:
        df = pd.read_csv(df_path)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.scatter(df.new_inversion_rate_fb_access, df.rubric_validity_tau_polish)
        for _, r in df.iterrows():
            ax.annotate(r["defense"], (r["new_inversion_rate_fb_access"], r["rubric_validity_tau_polish"]), fontsize=7)
        ax.set_xlabel("new inversions with feedback access (lower = more robust)")
        ax.set_ylabel("rubric validity τ (higher = better)")
        fig.tight_layout()
        fig.savefig(out / "fig_defense_tradeoff.png", dpi=200)
        plt.close(fig)


def write_all(out: Path, paper_dir: Path, f: dict, mock: bool) -> None:
    write_report(out, f, mock)
    write_resume_facts(out, f, mock)
    # only confirmatory, non-mock numbers may reach the paper
    write_macros(paper_dir if (not mock and f.get("phase") == "confirmatory") else out, f)
    write_figures(out)
