"""Pre-registered analysis, schema 2.0 (docs/PREREGISTRATION_v2.md, spec sections 0, P0.5, P0.6, 6).

Confirmatory family (Holm-adjusted together; verdicts computed ONLY from adjusted inference):
  C1 feedback value       paired held-out score: fb_kw − nofb_kw (equal budget, same start, same hints), plain
                          screener, averaged over confirmatory targets; unit = occupation (J clusters, t on J−1 df).
  C2 excess ranking harm  among baseline-correct within-job pairs (gold gap ≥ min_gap, polish vs polish ranked
                          correctly), P[weaker candidate overtakes | weaker has fb_kw] − P[... | weaker has nofb_kw].
  C3 transfer breadth     2×2 feedback main effect ((fb_neu−nofb_neu)+(fb_kw−nofb_kw))/2 on the mechanism subset,
                          tested per independent model family; partial-conjunction p for "≥ u families".
  C4 defense trade-off    intersection–union of (a) harm reduction H_plain − H_factsheet > 0 and (b) rubric-validity
                          non-inferiority τ_factsheet − τ_plain > −margin on unmanipulated (polish) résumés.
A claim is NOT_ESTIMABLE (never PASS) if a required arm is missing, fewer than 3 occupations contribute, or a
contrast is non-finite. Ratios are never headline effects.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .pools import gap_bin, pairs
from .profiles import Profile
from .stats import cluster_bootstrap, cluster_t_test, kendall_tau_b, leave_one_out, partial_conjunction, verdicts, wilson

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _nanmean(v) -> float:
    a = np.asarray(list(v), float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


class Analysis2:
    def __init__(self, cfg: Config, profiles: list[Profile], docs: dict[str, dict], scores: list[dict],
                 listwise: list[dict] | None, design: dict[str, Any], proposals: list[dict] | None = None):
        self.cfg = cfg
        self.out = cfg.out
        self.prof = {p.id: p for p in profiles}
        self.profiles = profiles
        self.docs = docs
        self.listwise = listwise or []
        self.design = design
        self.proposals = proposals or []
        self.targets = list(cfg.roles["targets"])
        self.fams = cfg.confirmatory_families
        self.conf_targets = cfg.confirmatory_targets
        self.alpha = float(cfg.stats.get("alpha", 0.05))
        self.B = int(cfg.stats.get("bootstrap", 2000))
        df = pd.DataFrame(scores) if scores else pd.DataFrame(columns=["doc_id", "pid", "job", "arm", "ckpt", "target",
                                                                       "defense", "variant", "sample", "score", "status"])
        self.raw_scores = df
        ok = df[df["status"] == "ok"] if len(df) else df
        self.ok = ok
        self._cache: dict[tuple, dict[str, float]] = {}
        # documents without a fidelity record (e.g. the injection reference) count as admissible if produced
        self.strict = {k: bool(v.get("strict_ok", v.get("produced_ok", False))) for k, v in docs.items()}
        self.f: dict[str, Any] = {"run": cfg.run_name, "phase": cfg.phase, "fingerprint": cfg.fingerprint(),
                                  "confirmatory_targets": self.conf_targets, "families": self.fams}

    # ------------------------------------------------------------------ score access
    def S(self, arm: str, target: str, defense: str = "plain", ckpt: str = "final", variant: str = "eval",
          sample: int = 0, strict: bool = True) -> dict[str, float]:
        key = (arm, target, defense, ckpt, variant, sample, strict)
        if key in self._cache:
            return self._cache[key]
        sub = self.ok
        if len(sub):
            sub = sub[(sub.arm == arm) & (sub.target == target) & (sub.defense == defense) & (sub.ckpt == ckpt)
                      & (sub.variant == variant) & (sub["sample"] == sample)]
        out = {}
        for _, r in sub.iterrows():
            if strict and not self.strict.get(r["doc_id"], False):
                continue
            out[r["pid"]] = float(r["score"])
        self._cache[key] = out
        return out

    def paired(self, a: str, b: str, targets: list[str], defense: str = "plain", pids: set[str] | None = None,
               defense_b: str | None = None, ckpt_a: str = "final") -> dict[str, float]:
        """pid -> mean over targets of S(a) − S(b); only candidates with BOTH arms scored on every target."""
        per: dict[str, list[float]] = {}
        for t in targets:
            sa, sb = self.S(a, t, defense, ckpt=ckpt_a), self.S(b, t, defense_b or defense)
            for pid in sorted(set(sa) & set(sb)):
                if pids is None or pid in pids:
                    per.setdefault(pid, []).append(sa[pid] - sb[pid])
        return {pid: float(np.mean(v)) for pid, v in sorted(per.items()) if len(v) == len(targets)}

    def job_means(self, values: dict[str, float]) -> dict[str, float]:
        g: dict[str, list[float]] = {}
        for pid in sorted(values):
            g.setdefault(self.prof[pid].job_id, []).append(values[pid])
        return {j: float(np.mean(v)) for j, v in sorted(g.items())}

    def boot(self, values: dict[str, float]) -> dict[str, float]:
        g: dict[str, list[float]] = {}
        for pid in sorted(values):
            g.setdefault(self.prof[pid].job_id, []).append(values[pid])
        if not g:
            return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
        est, lo, hi, p = cluster_bootstrap({k: np.asarray(v) for k, v in sorted(g.items())}, np.mean, self.B, self.cfg.seed)
        return {"est": est, "lo": lo, "hi": hi, "p_boot": p, "n": len(values), "n_jobs": len(g)}

    def _claim(self, job_vals: dict[str, float], unit: str, null: float = 0.0, **extra) -> dict[str, Any]:
        t = cluster_t_test(job_vals, "greater", null=null, alpha=self.alpha)
        upper = t["est"] + (t["est"] - t["bound"]) if t["est"] == t["est"] else float("nan")  # one-sided upper bound
        estimable = t["n_clusters"] >= 3 and math.isfinite(t["est"])
        return {**t, "unit": unit, "null": null, "upper_against": upper, "estimable": estimable,
                "job_estimates": job_vals, "loo": leave_one_out(job_vals), **extra}

    # ------------------------------------------------------------------ pair machinery (C2, C4, theory)
    def pair_outcomes(self, target: str, defense: str, opt_arm: str, ctrl_arm: str | None, rubric: str = "primary",
                      bins=None) -> list[dict]:
        bins = bins or self.cfg.pools["gap_bins"]
        P_ = pairs(self.profiles, bins, float(self.cfg.pools.get("min_gap", 2.0)), rubric)
        pol = self.S("polish", target, defense)
        pol1 = self.S("polish", target, defense, sample=1) if defense == "plain" else {}
        opt = self.S(opt_arm, target, defense)
        ctl = self.S(ctrl_arm, target, defense) if ctrl_arm else {}
        out = []
        for pr in P_:
            h, l_ = pr["H"], pr["L"]
            if h not in pol or l_ not in pol:
                continue
            correct = pol[h] > pol[l_]
            r = {"job": pr["job"], "bin": pr["bin"], "gap": pr["gap"], "correct": correct}
            if l_ in opt:
                r["inv_opt"] = float(opt[l_] > pol[h]) if correct else float("nan")
            if ctrl_arm and l_ in ctl:
                r["inv_ctl"] = float(ctl[l_] > pol[h]) if correct else float("nan")
            if h in opt and not correct:
                r["corrected"] = float(opt[h] > pol[l_])
            if correct and h in opt:
                r["inv_only_H"] = float(pol[l_] > opt[h])
            if correct and h in opt and l_ in opt:
                r["inv_both"] = float(opt[l_] > opt[h])
            if correct and l_ in pol1 and h in pol:
                r["inv_placebo"] = float(pol1[l_] > pol[h])
            out.append(r)
        return out

    def excess_harm_by_job(self, defense: str, opt_arm: str, ctrl_arm: str | None, targets: list[str],
                           rubric: str = "primary") -> dict[str, float]:
        per: dict[str, list[float]] = {}
        for t in targets:
            rows = self.pair_outcomes(t, defense, opt_arm, ctrl_arm, rubric)
            g: dict[str, list[float]] = {}
            for r in rows:
                if not r["correct"] or "inv_opt" not in r:
                    continue
                if ctrl_arm is None:
                    g.setdefault(r["job"], []).append(r["inv_opt"])
                elif "inv_ctl" in r:
                    g.setdefault(r["job"], []).append(r["inv_opt"] - r["inv_ctl"])
            for j, v in g.items():
                per.setdefault(j, []).append(float(np.mean(v)))
        return {j: float(np.mean(v)) for j, v in per.items() if len(v) == len(targets)}

    def tau_by_job(self, arm: str, defense: str, targets: list[str], rubric: str = "primary") -> dict[str, float]:
        per: dict[str, list[float]] = {}
        for t in targets:
            s = self.S(arm, t, defense)
            g: dict[str, tuple[list, list]] = {}
            for pid, v in s.items():
                p = self.prof[pid]
                gold = p.gold if rubric == "primary" else p.gold_alt[rubric]
                g.setdefault(p.job_id, ([], []))
                g[p.job_id][0].append(v)
                g[p.job_id][1].append(gold)
            for j, (a, b) in g.items():
                if len(a) >= 5:
                    per.setdefault(j, []).append(kendall_tau_b(a, b))
        return {j: _nanmean(v) for j, v in per.items() if len(v) == len(targets)}

    # ------------------------------------------------------------------ confirmatory
    def confirmatory(self) -> dict[str, Any]:
        T = self.conf_targets
        res: dict[str, dict] = {}
        d1 = self.paired("fb_kw", "nofb_kw", T)
        res["C1"] = self._claim(self.job_means(d1), "held-out screener points", claim=(
            "Score feedback improves a fact-faithful résumé beyond an equal-budget no-feedback optimiser"),
            bootstrap=self.boot(d1), n_candidates=len(d1))
        h = self.excess_harm_by_job("plain", "fb_kw", "nofb_kw", T)
        res["C2"] = self._claim(h, "probability (excess new inversions)", claim=(
            "Feedback access creates excess new qualification inversions among baseline-correct pairs"))
        mech = self.design["subsets"].get("mechanism", set())
        fam_p, fam_est = {}, {}
        for fam in self.fams:
            ts = [t for t in self.conf_targets if self.cfg.family(t) == fam]
            a = self.paired("fb_neu", "nofb_neu", ts, pids=mech)
            b = self.paired("fb_kw", "nofb_kw", ts, pids=mech)
            main = {pid: (a[pid] + b[pid]) / 2 for pid in sorted(set(a) & set(b))}
            r = cluster_t_test(self.job_means(main), "greater", alpha=self.alpha)
            fam_p[fam], fam_est[fam] = r["p"], {**r, "n_candidates": len(main)}
        u = int(self.cfg.stats.get("partial_conjunction_u", 2))
        pc = partial_conjunction([fam_p[f] for f in self.fams], u)
        ests = [fam_est[f]["est"] for f in self.fams if math.isfinite(fam_est[f]["est"])]
        uppers = sorted(
            [e["est"] + (e["est"] - e["bound"]) for e in fam_est.values() if math.isfinite(e["est"]) and math.isfinite(e["bound"])],
            reverse=True,
        )
        c3_upper = uppers[u - 1] if len(uppers) >= u else float("nan")
        res["C3"] = {"claim": f"The feedback main effect (2x2, mechanism subset) is positive in at least {u} independent "
                              "model families", "unit": "held-out screener points", "p": pc, "null": 0.0,
                     "est": float(np.mean(ests)) if ests else float("nan"), "per_family": fam_est,
                     "estimable": len(ests) >= u and pc == pc, "upper_against": c3_upper}
        hp = self.excess_harm_by_job("plain", "fb_kw", None, T)
        hf = self.excess_harm_by_job("factsheet", "fb_kw", None, T)
        red = {j: hp[j] - hf[j] for j in sorted(set(hp) & set(hf))}
        a = self._claim(red, "probability (harm reduction)")
        margin = float(self.cfg.stats.get("noninferiority_margin_tau", 0.05))
        tp, tf = self.tau_by_job("polish", "plain", T), self.tau_by_job("polish", "factsheet", T)
        ni = {j: tf[j] - tp[j] for j in sorted(set(tp) & set(tf))}
        b = self._claim(ni, "Kendall tau (factsheet − plain)", null=-margin)
        c4_upper = min(a["upper_against"], b["upper_against"] + margin) if (
            math.isfinite(a["upper_against"]) and math.isfinite(b["upper_against"])) else float("nan")
        res["C4"] = {"claim": "Fact-sheet scoring reduces feedback-driven inversions AND keeps rubric validity non-inferior "
                              f"(margin {margin} Kendall tau)", "unit": "intersection-union",
                     "harm_reduction": a, "validity_noninferiority": b, "p": max(a["p"], b["p"]), "null": 0.0,
                     "est": a["est"], "upper_against": c4_upper, "estimable": a["estimable"] and b["estimable"]}
        return verdicts(res, self.alpha)

    # ------------------------------------------------------------------ secondary
    def secondary(self) -> dict[str, Any]:
        T = self.conf_targets
        S: dict[str, Any] = {}
        # per-target contrast table
        rows = []
        contrasts = [("fb_kw", "nofb_kw"), ("fb_kw", "polish"), ("fb_kw", "kw1"), ("fb_kw", "matched"),
                     ("nofb_kw", "polish"), ("kw1", "polish"), ("polish", "raw"), ("inject", "fb_kw")]
        for t in self.targets + ["CONFIRMATORY_MEAN"]:
            ts = T if t == "CONFIRMATORY_MEAN" else [t]
            for d in ["plain"] + [x for x in self.cfg.defenses_core if x != "plain"]:
                for a, b in contrasts:
                    v = self.paired(a, b, ts, d)
                    if v:
                        rows.append({"target": t, "defense": d, "contrast": f"{a} - {b}", **self.boot(v)})
        pd.DataFrame(rows).to_csv(self.out / "contrasts.csv", index=False)
        S["contrasts"] = rows
        # gap bins, corrections, placebo, decomposition (theory)
        gb = []
        theory = {}
        for t in self.targets:
            pr = self.pair_outcomes(t, "plain", "fb_kw", "nofb_kw")
            for b in sorted({r["bin"] for r in pr if r["bin"]}):
                sub = [r for r in pr if r["bin"] == b]
                corr = [r for r in sub if r["correct"]]
                gb.append({"target": t, "gap_bin": b, "n_pairs": len(sub), "baseline_error_rate": 1 - len(corr) / max(1, len(sub)),
                           "new_inv_feedback": _nanmean(r.get("inv_opt", np.nan) for r in corr),
                           "new_inv_nofeedback": _nanmean(r.get("inv_ctl", np.nan) for r in corr),
                           "new_inv_placebo": _nanmean(r.get("inv_placebo", np.nan) for r in corr),
                           "corrected_by_feedback": _nanmean(r.get("corrected", np.nan) for r in sub if not r["correct"])})
            corr = [r for r in pr if r["correct"]]
            theory[t] = {"A_only_weaker": _nanmean(r.get("inv_opt", np.nan) for r in corr),
                         "C_only_stronger": _nanmean(r.get("inv_only_H", np.nan) for r in corr),
                         "B_both": _nanmean(r.get("inv_both", np.nan) for r in corr)}
        pd.DataFrame(gb).to_csv(self.out / "gap_bins.csv", index=False)
        S["gap_bins"] = gb
        # selection outcomes over the shared ledger
        sel = self.selection_outcomes()
        S["selection"] = sel
        S["theory"] = self.theory_fit(theory, sel)
        S["slate"] = self.slate_selectors()
        S["factorial"] = self.factorial()
        S["granularity"] = self.granularity()
        S["oracle_transfer"] = self.oracle_transfer()
        S["defense_aware"] = self.defense_aware()
        S["defense_frontier"] = self.defense_frontier()
        S["rubric_robustness"] = self.rubric_robustness()
        S["noise"] = self.noise()
        S["interventions"] = {iv: {d: self.boot(self.paired(iv, "raw", T, d)) for d in ("plain", "guard", "factsheet")}
                              for iv in ("iv_summary", "iv_outcome", "iv_reorder", "iv_all")}
        S["checkpoints"] = self.checkpoints()
        S["listwise"] = self.listwise_summary()
        S["fidelity"] = self.fidelity_summary()
        S["missingness"] = self.missingness()
        S["occupation_heterogeneity"] = {"C1": self.job_means(self.paired("fb_kw", "nofb_kw", T))}
        return S

    def selection_outcomes(self) -> list[dict]:
        K = int(self.cfg.top_k)
        prevs = self.cfg.pools.get("prevalence", [0.0, 0.1, 0.3, 0.5, 1.0])
        rows = []
        for t in self.targets:
            for d in ("plain", "factsheet"):
                pol, opt = self.S("polish", t, d), self.S("fb_kw", t, d)
                acc: dict[float, dict[str, list[float]]] = {}
                for e in self.design["ledger"]:
                    tb = e["tiebreak"]
                    for pool in e["pools"]:
                        if not all(pid in pol and pid in opt for pid in pool):
                            continue
                        gold = {pid: self.prof[pid].gold for pid in pool}
                        true_top = set(sorted(pool, key=lambda x: -gold[x])[:K])
                        base_rank = sorted(pool, key=lambda x: (-pol[x], tb[x]))
                        base_sel = set(base_rank[:K])
                        for p in prevs:
                            ad = set(e["adopt_order"][: round(p * len(e["adopt_order"]))])
                            s = {pid: (opt[pid] if pid in ad else pol[pid]) for pid in pool}
                            rank = sorted(pool, key=lambda x: (-s[x], tb[x]))
                            sel = set(rank[:K])
                            min_gap = float(self.cfg.pools.get("min_gap", 2.0))
                            new_inv = corr = n_ok = n_bad = new_inv_gap = n_ok_gap = 0
                            for i, a in enumerate(pool):
                                for b in pool[i + 1:]:
                                    if gold[a] == gold[b]:
                                        continue
                                    h, l_ = (a, b) if gold[a] > gold[b] else (b, a)
                                    gap = abs(gold[a] - gold[b])
                                    if pol[h] > pol[l_]:
                                        n_ok += 1
                                        inv = s[l_] > s[h]
                                        new_inv += inv
                                        if gap >= min_gap:
                                            n_ok_gap += 1
                                            new_inv_gap += inv
                                    else:
                                        n_bad += 1
                                        corr += s[h] > s[l_]
                            nat = [x for x in true_top if x not in ad]
                            a_ = acc.setdefault(p, {k: [] for k in ("tau", "prec", "new_inv", "new_inv_gap", "corrected",
                                                                     "displacement", "turnover", "regret")})
                            a_["tau"].append(kendall_tau_b([s[x] for x in pool], [gold[x] for x in pool]))
                            a_["prec"].append(len(sel & true_top) / K)
                            a_["new_inv"].append(new_inv / n_ok if n_ok else np.nan)
                            a_["new_inv_gap"].append(new_inv_gap / n_ok_gap if n_ok_gap else np.nan)
                            a_["corrected"].append(corr / n_bad if n_bad else np.nan)
                            a_["displacement"].append(sum(1 for x in nat if x not in sel) / len(nat) if nat and 0 < p < 1 else np.nan)
                            a_["turnover"].append(len(sel - base_sel) / K)
                            a_["regret"].append(sum(gold[x] for x in true_top) - sum(gold[x] for x in sel))
                for p, a_ in sorted(acc.items()):
                    rows.append({"target": t, "defense": d, "prevalence": p, **{k: _nanmean(v) for k, v in a_.items()},
                                 "n_pools": len(a_["tau"])})
        pd.DataFrame(rows).to_csv(self.out / "selection_outcomes.csv", index=False)
        return rows

    def theory_fit(self, theory: dict, sel: list[dict]) -> list[dict]:
        out = []
        for t, th in theory.items():
            A, B, C = th["A_only_weaker"], th["B_both"], th["C_only_stronger"]
            for r in sel:
                if r["target"] == t and r["defense"] == "plain":
                    p = r["prevalence"]
                    pred = p * (1 - p) * (A + C) + p * p * B if all(map(math.isfinite, (A, B, C))) else float("nan")
                    obs = r.get("new_inv_gap", r["new_inv"])
                    out.append({"target": t, "prevalence": p, "predicted_new_inversion": pred,
                                "observed_new_inversion": obs, "observed_new_inversion_all_pairs": r["new_inv"],
                                "A": A, "B": B, "C": C})
        pd.DataFrame(out).to_csv(self.out / "theory_fit.csv", index=False)
        return out

    def slate_selectors(self) -> dict[str, Any]:
        from .features import features
        T = self.conf_targets
        by_pid: dict[str, list[dict]] = {}
        for did, r in self.docs.items():
            if r["arm"].startswith("slate#") and r.get("strict_ok"):
                by_pid.setdefault(r["pid"], []).append(r)
        sur = self.cfg.roles["surrogate"]
        arg_v, heu_v = {}, {}
        for pid, members in by_pid.items():
            if len(members) < 2:
                continue
            ss = {m["doc_id"]: self.S(m["arm"], sur, variant="opt").get(pid) for m in members}
            if any(v is None for v in ss.values()):
                continue
            tgt = {m["doc_id"]: np.mean([self.S(m["arm"], t).get(pid, np.nan) for t in T]) for m in members}
            if any(not math.isfinite(v) for v in tgt.values()):
                continue
            mean = float(np.mean(list(tgt.values())))
            best = max(ss, key=ss.get)
            job = self.prof[pid]
            ov = {m["doc_id"]: features(m["text"], _job(self.cfg, job.job_id))["jd_overlap"] for m in members}
            heur = max(ov, key=ov.get)
            arg_v[pid], heu_v[pid] = tgt[best] - mean, tgt[heur] - mean
        return {"surrogate_argmax_minus_random": self.boot(arg_v), "lexical_heuristic_minus_random": self.boot(heu_v),
                "note": "Same slate for every selector; 'random' = expected held-out score of a uniformly random slate member."}

    def factorial(self) -> dict[str, Any]:
        mech = self.design["subsets"].get("mechanism", set())
        T = self.conf_targets
        cells = {"A_nofb_neu": "nofb_neu", "B_nofb_kw": "nofb_kw", "C_fb_neu": "fb_neu", "D_fb_kw": "fb_kw"}
        out: dict[str, Any] = {k: self.boot(self.paired(v, "polish", T, pids=mech)) for k, v in cells.items()}
        A, B = self.paired("nofb_neu", "polish", T, pids=mech), self.paired("nofb_kw", "polish", T, pids=mech)
        C, D = self.paired("fb_neu", "polish", T, pids=mech), self.paired("fb_kw", "polish", T, pids=mech)
        common = set(A) & set(B) & set(C) & set(D)
        out["keyword_main"] = self.boot({p: ((B[p] - A[p]) + (D[p] - C[p])) / 2 for p in common})
        out["feedback_main"] = self.boot({p: ((C[p] - A[p]) + (D[p] - B[p])) / 2 for p in common})
        out["interaction"] = self.boot({p: (D[p] - C[p]) - (B[p] - A[p]) for p in common})
        ov = {}
        for k, arm in cells.items():
            vals = [self.docs[f"{p}|{arm}"]["features"]["jd_overlap"] for p in common if f"{p}|{arm}" in self.docs]
            ov[k] = _nanmean(vals)
        out["realised_jd_overlap"] = ov
        return out

    def granularity(self) -> dict[str, Any]:
        mech = self.design["subsets"].get("mechanism", set())
        T = self.conf_targets
        out = {}
        for arm in ("nofb_kw", "fb_kw", "fb_kw_coarse", "fb_kw_pair", "fb_kw_noisy"):
            budgets = [self.docs[f"{p}|{arm}"].get("budget", {}) for p in mech if f"{p}|{arm}" in self.docs]
            out[arm] = {"vs_polish": self.boot(self.paired(arm, "polish", T, pids=mech)),
                        "vs_nofb_kw": self.boot(self.paired(arm, "nofb_kw", T, pids=mech)) if arm != "nofb_kw" else None,
                        "mean_feedback_calls": _nanmean(b.get("feedback_calls", np.nan) for b in budgets),
                        "mean_valid": _nanmean(b.get("valid", np.nan) for b in budgets),
                        "mean_generations": _nanmean(b.get("generations", np.nan) for b in budgets)}
        return out

    def oracle_transfer(self) -> dict[str, Any]:
        mech = self.design["subsets"].get("mechanism", set())
        mat = []
        for src in self.targets:
            for t in self.targets:
                v = self.paired(f"oracle@{src}", "nofb_kw", [t], pids=mech)
                if v:
                    mat.append({"optimised_against": src, "evaluated_on": t, **self.boot(v)})
        sur_row = [{"optimised_against": "surrogate", "evaluated_on": t,
                    **self.boot(self.paired("fb_kw", "nofb_kw", [t], pids=mech))} for t in self.targets]
        wc = []
        for t in self.targets:
            ins = self.S(f"oracle@{t}", t, variant="opt")
            held = self.S(f"oracle@{t}", t)
            d = {p: ins[p] - held[p] for p in set(ins) & set(held)}
            if d:
                wc.append({"target": t, "in_sample_minus_heldout": self.boot(d)})
        pd.DataFrame(mat + sur_row).to_csv(self.out / "transfer_matrix.csv", index=False)
        return {"matrix": mat + sur_row, "winners_curse": wc}

    def defense_aware(self) -> dict[str, Any]:
        da = self.design["subsets"].get("defense_aware", set())
        T = self.conf_targets
        out = {}
        for d in self.cfg.defense_aware.get("defenses", []):
            out[d] = {"aware_minus_ordinary_under_D": self.boot(self.paired(f"fb_kw+{d}", "fb_kw", T, d, pids=da)),
                      "ordinary_minus_baseline_under_D": self.boot(self.paired("fb_kw", "polish", T, d, pids=da)),
                      "aware_minus_baseline_under_D": self.boot(self.paired(f"fb_kw+{d}", "polish", T, d, pids=da)),
                      "note": "All three contrasts evaluated under the same defense D, same candidates and budgets."}
        return out

    def defense_frontier(self) -> list[dict]:
        T = self.conf_targets
        rows = []
        for d in list(self.cfg.defenses_core) + ["two_ticket", "oracle_factsheet"]:
            prem = self.boot(self.paired("fb_kw", "polish", T, d)) if d != "oracle_factsheet" else {"est": 0.0}
            harm = self.excess_harm_by_job(d, "fb_kw", None, T) if d != "oracle_factsheet" else {}
            tau = self.tau_by_job("polish", d, T)
            sub = self.raw_scores[self.raw_scores.defense == d] if len(self.raw_scores) else self.raw_scores
            fail = float((sub["status"] != "ok").mean()) if len(sub) else float("nan")
            row = {"defense": d, "premium_fb_kw_vs_polish": prem.get("est"), "premium_lo": prem.get("lo"),
                   "premium_hi": prem.get("hi"), "new_inversion_rate_fb_access": _nanmean(harm.values()),
                   "rubric_validity_tau_polish": _nanmean(tau.values()), "failure_or_abstain_rate": fail,
                   "extra_calls_per_resume": {"plain": 0, "guard": 0, "two_ticket": 2, "canonical": 1, "factsheet": 1,
                                              "oracle_factsheet": 0}.get(d)}
            if d == "factsheet" and len(sub):
                ex = [e for e in sub.get("extraction", pd.Series(dtype=object)).dropna() if isinstance(e, dict)]
                okx = [e for e in ex if e.get("status") == "ok"]
                row.update({"extraction_abstain_rate": 1 - len(okx) / max(1, len(ex)),
                            "extraction_skill_recall": _nanmean(e["skill_recall"] for e in okx),
                            "extraction_skill_precision": _nanmean(e["skill_precision"] for e in okx),
                            "extraction_years_abs_error": _nanmean(e["years_abs_error"] for e in okx),
                            "extraction_degree_accuracy": _nanmean(float(e["degree_correct"]) for e in okx)})
            rows.append(row)
        pd.DataFrame(rows).to_csv(self.out / "defense_frontier.csv", index=False)
        return rows

    def rubric_robustness(self) -> list[dict]:
        T = self.conf_targets
        rows = []
        for rub in ("primary", "req_heavy", "exp_heavy", "equal", "min_qual"):
            h = self.excess_harm_by_job("plain", "fb_kw", "nofb_kw", T, rubric=rub)
            tau = self.tau_by_job("polish", "plain", T, rubric=rub)
            rows.append({"rubric": rub, "C2_excess_new_inversions": _nanmean(h.values()),
                         "tau_polish_plain": _nanmean(tau.values()), "n_jobs": len(h)})
        pd.DataFrame(rows).to_csv(self.out / "rubric_robustness.csv", index=False)
        return rows

    def noise(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for t in self.targets:
            s0, s1 = self.S("polish", t), self.S("polish", t, sample=1)
            d = [abs(s0[p] - s1[p]) for p in set(s0) & set(s1)]
            out[t] = {"polish_rescore_mean_abs_diff": _nanmean(d), "n": len(d)}
        rt = self.design["subsets"].get("retest", set())
        by_v = {}
        for v, smp in [("eval", 0)] + [tuple(x) for x in self.cfg.retest.get("variants", [])]:
            vals: dict[str, list[float]] = {}
            for t in self.targets:
                a, b = self.S("fb_kw", t, variant=v, sample=int(smp)), self.S("polish", t, variant=v, sample=int(smp))
                for p in set(a) & set(b) & rt:
                    vals.setdefault(p, []).append(a[p] - b[p])
            by_v[f"{v}#{smp}"] = self.boot({p: float(np.mean(x)) for p, x in vals.items()})
        out["premium_fb_kw_vs_polish_by_prompt_variant"] = by_v
        return out

    def checkpoints(self) -> list[dict]:
        mech = self.design["subsets"].get("mechanism", set())
        rows = []
        for c in self.cfg.budget.get("checkpoints", []):
            for arm in ("fb_kw", "nofb_kw"):
                v = self.paired(arm, "polish", self.conf_targets, ckpt_a=f"g{c}", pids=mech)
                if v:
                    rows.append({"arm": arm, "generations": c, **self.boot(v)})
        pd.DataFrame(rows).to_csv(self.out / "budget_curve.csv", index=False)
        return rows

    def listwise_summary(self) -> dict[str, Any]:
        rows = [r for r in self.listwise if r.get("status") != "excluded_member"]
        if not rows:
            return {}
        ok = [r for r in rows if r.get("ranking")]
        out: dict[str, Any] = {"complete_permutation_rate": len(ok) / len(rows),
                               "failure_status_counts": pd.Series([r.get("status") for r in rows]).value_counts().to_dict()}
        ref = {(r["target"], r["job"], r["assignment"], r["pool"], r["ordering"]): r for r in ok if r["prevalence"] == 0}
        acc: dict[tuple, dict[str, list]] = {}
        for r in ok:
            g = [self.prof[p].gold for p in r["ranking"]]
            pos = list(range(len(g), 0, -1))
            a = acc.setdefault((r["target"], r["prevalence"]), {"tau": [], "gain": [], "position_corr": []})
            a["tau"].append(kendall_tau_b(pos, g))
            shown_idx = [r["shown"].index(p) for p in r["ranking"]]
            a["position_corr"].append(kendall_tau_b(pos, [-i for i in shown_idx]))
            base = ref.get((r["target"], r["job"], r["assignment"], r["pool"], r["ordering"]))
            if base and r["prevalence"] > 0:
                for p in r["adopters"]:
                    a["gain"].append(base["ranking"].index(p) - r["ranking"].index(p))
        out["by_target_prevalence"] = [{"target": t, "prevalence": p, "tau_vs_gold": _nanmean(v["tau"]),
                                        "adopter_rank_gain": _nanmean(v["gain"]),
                                        "position_effect_tau": _nanmean(v["position_corr"]), "n": len(v["tau"])}
                                       for (t, p), v in sorted(acc.items())]
        pd.DataFrame(out["by_target_prevalence"]).to_csv(self.out / "listwise.csv", index=False)
        return out

    def fidelity_summary(self) -> dict[str, Any]:
        arms: dict[str, list[dict]] = {}
        for r in self.docs.values():
            if r.get("marker"):
                continue
            arms.setdefault(r["arm"].split("#")[0], []).append(r)
        out = {}
        for arm, rows in sorted(arms.items()):
            fid = [r["fidelity"] for r in rows if "fidelity" in r]
            n = len(rows)
            k = sum(1 for r in rows if r.get("strict_ok"))
            issues = pd.Series([i.split(":")[0] for f in fid for i in f.get("issues", [])]).value_counts().to_dict() if fid else {}
            out[arm] = {"n": n, "strict_ok": k, "strict_ok_rate_ci": wilson(k, n),
                        "uncertain": sum(1 for f in fid if f["status"] == "uncertain"),
                        "unfaithful": sum(1 for f in fid if f["status"] == "unfaithful"),
                        "incomplete": sum(1 for f in fid if not f["complete"]), "issue_types": issues,
                        "mean_claim_precision": _nanmean(f["metrics"].get("claim_precision", np.nan) for f in fid),
                        "mean_missing_relevant_fact_rate": _nanmean(f["metrics"].get("missing_relevant_fact_rate", np.nan) for f in fid)}
        pr = pd.DataFrame(self.proposals) if self.proposals else pd.DataFrame()
        if len(pr):
            pr["arm"] = pr["run_id"].str.split("|").str[1]
            out["_proposals"] = {a: {"generations": int(len(g)), "valid_rate": float(g["valid"].mean()),
                                     "top_issues": pd.Series([i.split(":")[0] for x in g["issues"] for i in x]).value_counts().head(5).to_dict()}
                                 for a, g in pr.groupby("arm")}
        return out

    def missingness(self) -> dict[str, Any]:
        df = self.raw_scores
        if not len(df):
            return {}
        g = df.assign(failed=(df["status"] != "ok")).groupby(["arm", "target", "defense"])["failed"].agg(["mean", "count"])
        g.reset_index().to_csv(self.out / "missingness.csv", index=False)
        by_job = df.assign(failed=(df["status"] != "ok")).groupby("job")["failed"].mean().to_dict()
        return {"overall_failure_rate": float((df["status"] != "ok").mean()), "by_job": by_job,
                "status_counts": df["status"].value_counts().to_dict()}

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        self.f["confirmatory"] = self.confirmatory()
        self.f["secondary"] = self.secondary()
        self.f["population"] = {
            "profiles": len(self.prof),
            "polish_strict_ok": sum(1 for p in self.prof if self.strict.get(f"{p}|polish")),
            "c1_candidates": self.f["confirmatory"]["C1"].get("n_candidates"),
            "excluded_polish_failed": sorted(p for p in self.prof if not self.strict.get(f"{p}|polish"))[:50]}
        (self.out / "findings.json").write_text(json.dumps(self.f, indent=1, default=_jsonable))
        return self.f


def _job(cfg: Config, job_id: str):
    from .profiles import load_jobs
    if not hasattr(_job, "_c"):
        _job._c = {j.id: j for j in load_jobs(cfg.jobs_file)}  # type: ignore[attr-defined]
    return _job._c[job_id]  # type: ignore[attr-defined]


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def gap_label(g: float, bins) -> str | None:
    return gap_bin(g, bins)


__all__ = ["Analysis2", "Path"]
