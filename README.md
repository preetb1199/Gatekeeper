# Gaming the Gatekeeper — Zero-PII Evaluation Harness for Truth-Constrained Optimization

<p align="center">
  <strong>Modular synthetic benchmark, atomic fact-ledger fidelity gates, pre-flight cost/power simulation, and exact small-cluster statistical inference for probing LLM evaluators.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/Gatekeeper/actions"><img src="https://img.shields.io/badge/tests-65%20passing-167C80.svg" alt="Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://www.preet-baxi.com/Gatekeeper/"><img src="https://img.shields.io/badge/release-v2.1.0-1B365D.svg" alt="v2.1.0"></a>
  <a href="https://www.preet-baxi.com/Gatekeeper/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/Gatekeeper/">Project Webpage</a> &middot;
  <a href="docs/GATEKEEPER_RESEARCH_OVERVIEW.pdf">1-Page Overview (PDF)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="https://www.preet-baxi.com/Prompt_Injection_ACL26/">Companion ACL 2026 Study</a>
</p>

---

## Abstract

Whereas our peer-reviewed [Findings of ACL 2026](https://www.preet-baxi.com/Prompt_Injection_ACL26/) study quantified explicit prompt injections embedded in résumés, **Gaming the Gatekeeper (`v2.1`)** provides an open-source, zero-PII evaluation harness for probing **truth-constrained strategic presentation optimization**—where every underlying candidate fact is held fixed via an atomic fact ledger and lexical/claim fidelity checks.

> **Epistemic & Pre-Publication Notice:** This repository releases the canonical `v2.1` software harness, deterministic mock smoke runner, and Monte-Carlo statistical design diagnostics only (`$0.00` offline). Mock outputs are engineering checks—**not** empirical LLM results. Active multi-model confirmatory studies and defense evaluations remain under manuscript preparation and are excluded from this public baseline.

---

## Architecture & Audited Design Diagnostics

All four figures below are deterministically regenerated offline (`$0.00` API) via `python3 scripts/regenerate_public_figures.py`:

### Zero-PII Evaluation Harness Architecture
![Gatekeeper v2.1 Harness Architecture](docs/figures/fig01_architecture_pipeline.png)
*([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf))*

### Monte-Carlo Power Curves & Crossed-Target Calibration Audit
![Gatekeeper Statistical Power and Calibration](docs/figures/fig02_statistical_power_curves.png)
*([SVG](docs/figures/svg/fig02_statistical_power_curves.svg) · [PDF](docs/figures/pdf/fig02_statistical_power_curves.pdf))*

### Additional Figures (Full Gallery on [Project Webpage](https://www.preet-baxi.com/Gatekeeper/))
- **Fig. 3 — Exact SciPy-Free Student-t vs. Gaussian Fallback & Pre-Flight Cost Estimator:** [PNG](docs/figures/fig03_student_t_and_budget_scaling.png) · [SVG](docs/figures/svg/fig03_student_t_and_budget_scaling.svg) · [PDF](docs/figures/pdf/fig03_student_t_and_budget_scaling.pdf)
- **Fig. 4 — Canonical Verification Matrix (`65/65` Offline Tests + 7 Bug Fixes):** [PNG](docs/figures/fig04_verification_and_bug_audit.png) · [SVG](docs/figures/svg/fig04_verification_and_bug_audit.svg) · [PDF](docs/figures/pdf/fig04_verification_and_bug_audit.pdf)

---

## Offline Quick Start ($0.00)

```bash
git clone https://github.com/preetb1199/Gatekeeper.git
cd Gatekeeper
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ruff check .
python3 -m pytest -q --ignore=tests/test_http_path.py
python3 -m gatekeeper.cli estimate configs/pilot_r2.yaml
python3 -m gatekeeper.cli run configs/smoke.yaml
python3 scripts/regenerate_public_figures.py
```

## License

Released under the **MIT License** ([`LICENSE`](LICENSE)).
