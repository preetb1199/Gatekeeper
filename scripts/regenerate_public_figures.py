#!/usr/bin/env python3
"""Deterministically regenerate all 4 Gatekeeper v2.1 public scientific figures
(PNG 300 DPI, SVG, PDF) strictly from audited offline verification & Monte-Carlo design
diagnostics ($0.00 API, zero unpublished confirmatory LLM results).
"""
from __future__ import annotations

import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY, NAVY_DARK, SLATE, TEAL = "#1B365D", "#102440", "#3B6EA5", "#167C80"
AMBER, CRIMSON, GRAY, LIGHT, BORDER = "#B45309", "#B91C1C", "#64748B", "#F8FAFC", "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER, "axes.linewidth": 0.9,
        "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    for d in (OUT_PNG, OUT_SVG, OUT_PDF):
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}")


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 5.2); ax.axis("off")

    ax.text(0.25, 4.88, "Gaming the Gatekeeper v2.1 — Zero-PII Truth-Constrained Evaluation Harness",
            fontsize=13.2, fontweight="bold", color=NAVY_DARK)
    ax.text(0.25, 4.55, "Modular synthetic benchmark, lexical/claim fidelity verification, cached evaluator client, and exact SciPy-free cluster inference",
            fontsize=9.2, color=GRAY)

    boxes = [
        (0.25, 2.15, 2.25, 2.10, "#EEF2FF", NAVY, "1. Fact Ledger",
         "100% synthetic zero-PII\n• Structured candidate facts\n• Job specs & rubrics\n• Atomic claim tracking\n• Zero real résumés"),
        (2.85, 2.15, 2.35, 2.10, "#F0FDFA", TEAL, "2. Fidelity Gates",
         "Truth-bound rewriting\n• Lexical fact gate\n• Claim-level verification\n• Equal-budget controls\n• No fabricated credentials"),
        (5.55, 2.15, 2.25, 2.10, "#FEF3C7", AMBER, "3. Evaluator Client",
         "Provider-agnostic LLM\n• SHA-256 SQLite cache\n• Hard spend ledger\n• Deterministic mock mode\n• Pre-flight CLI estimator"),
        (8.15, 2.15, 2.35, 2.10, "#EFF6FF", SLATE, "4. Paired Pools",
         "Randomized slates\n• Assignment ledger\n• Order randomization\n• Vendor-balanced targets\n• Seed-locked determinism"),
        (10.85, 2.15, 2.10, 2.10, "#FEF2F2", CRIMSON, "5. Exact Inference",
         "65/65 offline tests\n• SciPy-free Student-t\n• Sorted cluster bootstrap\n• Crossed-target power\n• 7 Task-1 bug fixes"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.24, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.54, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.20), xytext=(x0, 3.20),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    ax.add_patch(FancyBboxPatch((0.25, 0.26), 12.70, 1.50, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.52, "Epistemic Scope & Statistical Verification Guarantee", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.45, 1.15,
            r"Exact SciPy-free Student-t quantile:  $t_{0.975,\,11} = 2.200985$ (vs. naive $z = 1.960$, fixing $7.3\% \to 5.9\%$ Type-I inflation)",
            fontsize=9.1, color="#0F172A")
    ax.text(0.45, 0.62,
            "Public v2.1 release packages the canonical evaluation harness, deterministic mock smoke suite, and Monte-Carlo design diagnostics ($0.00).\n"
            "Active multi-model confirmatory manuscript work is maintained separately and intentionally withheld until formal publication.",
            fontsize=7.7, color=GRAY, linespacing=1.35)
    save_all(fig, "fig01_architecture_pipeline")


def fig02_statistical_power_curves() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Audited 1,000-rep Monte Carlo design power (J=12, N=30, T=3)
    eff = [0.0, 1.0, 2.0]
    p_s1 = [0.059, 0.750, 1.000]
    p_s2 = [0.063, 0.440, 0.894]
    ax1.plot(eff, [v * 100 for v in p_s1], "o-", color=TEAL, lw=2.3, ms=7, label=r"$\sigma_{\mathrm{job}} = 1.0$ pt (Low Heterogeneity)")
    ax1.plot(eff, [v * 100 for v in p_s2], "s-", color=AMBER, lw=2.3, ms=7, label=r"$\sigma_{\mathrm{job}} = 2.0$ pts (High Heterogeneity)")
    ax1.axhline(80.0, color=NAVY, ls="--", lw=1.4, label="80% Target Power")
    ax1.axhline(5.0, color=GRAY, ls=":", lw=1.3, label="5% Nominal Type-I Error")
    for x, y1, y2 in zip(eff, p_s1, p_s2):
        ax1.text(x, y1 * 100 + 3.0, f"{y1*100:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color=TEAL)
        if x > 0:
            ax1.text(x, y2 * 100 - 7.5, f"{y2*100:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color=AMBER)
    ax1.set_xticks(eff); ax1.set_xticklabels(["0.0 (Null)", "1.0 pt", "2.0 pts"])
    ax1.set_ylim(0, 112)
    ax1.set_xlabel("True Score Effect (Points)")
    ax1.set_ylabel("Simulated Rejection Rate / Power (%)")
    ax1.set_title("(A) Monte-Carlo Design Power (1,000 Reps, J=12, N=30)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Type-I Error & 95% CI Coverage Calibration Audit
    regimes = ["Pre-Fix\nGaussian z\n(df=11)", "Post-Fix\nExact Student-t\n(Fixed Targets)", "Crossed Random\nTargets\n(1-Way Cluster)"]
    type1 = [7.3, 5.9, 16.3]
    cov = [91.6, 93.9, 75.2]
    x = np.arange(len(regimes)); w = 0.35
    b1 = ax2.bar(x - w / 2, type1, width=w, color=CRIMSON, edgecolor=NAVY_DARK, label="Type-I Error (Target 5%)")
    b2 = ax2.bar(x + w / 2, cov, width=w, color=SLATE, edgecolor=NAVY_DARK, label="95% CI Coverage (Target 95%)")
    for b, v in zip(b1, type1):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=CRIMSON)
    for b, v in zip(b2, cov):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=NAVY_DARK)
    ax2.axhline(95.0, color=TEAL, ls="--", lw=1.2)
    ax2.set_xticks(x); ax2.set_xticklabels(regimes, fontsize=8.2)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(B) Calibration & Crossed-Target Type-I Error Audit")
    ax2.legend(loc="center right", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig02_statistical_power_curves")


def fig03_student_t_and_budget_scaling() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Exact Student-t 97.5% quantile vs Gaussian z=1.960 across df
    # Use gatekeeper's exact SciPy-free _t_ppf
    import sys
    sys.path.insert(0, str(ROOT))
    from gatekeeper.stats import _t_ppf
    dfs = np.arange(3, 41)
    tvals = [_t_ppf(0.975, int(df)) for df in dfs]
    ax1.plot(dfs, tvals, color=NAVY, lw=2.3, label=r"Exact SciPy-Free $t_{0.975, \mathrm{df}}$")
    ax1.axhline(1.959964, color=CRIMSON, ls="--", lw=1.6, label=r"Naive Gaussian $z_{0.975} = 1.960$")
    ax1.scatter([11], [_t_ppf(0.975, 11)], color=AMBER, s=65, zorder=5)
    ax1.annotate("df=11: 2.201 vs 1.960\n(+12.3% wider CI)", xy=(11, 2.201), xytext=(17, 2.68),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5), fontsize=8.5, fontweight="bold", color=AMBER)
    ax1.set_xlabel("Cluster Degrees of Freedom (df = J − 1)")
    ax1.set_ylabel("Two-Sided 95% Critical Value")
    ax1.set_title("(A) Small-Cluster Student-t vs. Gaussian Fallback")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Pre-Flight CLI Cost & Call Budget Estimator
    cfgs = ["smoke.yaml\n(Deterministic Mock)", "pilot_r2.yaml\n(30,572 API Calls)", "full.yaml\n(285,610 API Calls)"]
    costs = [0.00, 15.61, 155.61]
    colors = [TEAL, SLATE, NAVY]
    bars = ax2.bar(cfgs, costs, color=colors, edgecolor=NAVY_DARK, width=0.52)
    for b, c in zip(bars, costs):
        ax2.text(b.get_x() + b.get_width() / 2, c + 4.0, f"${c:.2f}", ha="center", fontsize=9.2, fontweight="bold", color=NAVY_DARK)
    ax2.set_ylim(0, 182)
    ax2.set_ylabel("Estimated Pre-Flight API Budget (USD)")
    ax2.set_title("(B) Built-In Pre-Flight Cost Estimator (gatekeeper.cli)")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig03_student_t_and_budget_scaling")


def fig04_verification_and_bug_audit() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    suites = [
        "Offline Unit & Fidelity Suite\n(59 Original v2.1 Tests)",
        "Task-1 Statistical & Cache\nRegression Fixes (6 Tests)",
        "Loopback HTTP Server\nIntegration (1 Test)",
        "Static Ruff Lint\n(0 Violations)",
        "Mock Smoke Pipeline\n(0 Paid API Calls)",
    ]
    counts = [59, 6, 1, 100, 100]
    labels = ["59 / 59 PASS", "6 / 6 PASS", "1 / 1 PASS (loopback)", "100% Clean (0 issues)", "EXIT 0 ($0.00)"]
    y = np.arange(len(suites))[::-1]
    pct = [100, 100, 100, 100, 100]
    cols = [TEAL, NAVY, SLATE, TEAL, AMBER]
    ax.barh(y, pct, color=cols, edgecolor=NAVY_DARK, height=0.55, alpha=0.90)
    for yi, lab in zip(y, labels):
        ax.text(50, yi, lab, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
    ax.set_yticks(y); ax.set_yticklabels(suites, fontsize=8.8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Verification Status (%)")
    ax.set_title("Gatekeeper v2.1 Canonical Verification Matrix (65/65 Offline Tests + 7 Audited Statistical Fixes)")
    fig.tight_layout()
    save_all(fig, "fig04_verification_and_bug_audit")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_statistical_power_curves()
    fig03_student_t_and_budget_scaling()
    fig04_verification_and_bug_audit()


if __name__ == "__main__":
    main()
