# Gaming the Gatekeeper (`v2.1` Evaluation Harness)

**An open-source, zero-PII evaluation harness for studying truth-constrained strategic optimization against LLM evaluators.**

- **Project Site:** https://www.preet-baxi.com/Gatekeeper/
- **Companion Peer-Reviewed Study (Explicit Prompt Injection):** [Prompt Injection in Automated Résumé Screening with LLMs (Findings of ACL 2026)](https://www.preet-baxi.com/Prompt_Injection_ACL26/)

---

## Scope & Epistemic Notice

This repository releases the **canonical `v2.1` software harness**—synthetic zero-PII candidate profiles, atomic fact-ledger and claim-level fidelity checks, paired pool construction, SQLite caching, pre-flight cost estimation, statistical power simulation, and a deterministic offline mock backend.

- **Mock runs are engineering checks, not scientific results.**
- Active follow-up multi-model confirmatory studies and next-generation defense evaluations are maintained separately and intentionally excluded from this baseline release until publication.

## Quickstart ($0.00 Offline)

```bash
git clone https://github.com/preetb1199/Gatekeeper.git
cd Gatekeeper
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Static lint & offline unit test suite
ruff check .
python3 -m pytest -q --ignore=tests/test_http_path.py

# Pre-flight cost estimation & deterministic offline smoke test
python3 -m gatekeeper.cli estimate configs/pilot_r2.yaml
python3 -m gatekeeper.cli run configs/smoke.yaml
```

## Module Overview

- `gatekeeper/profiles.py` — Synthetic candidate profiles, job specs, atomic fact ledgers, and rubrics (zero PII).
- `gatekeeper/facts.py` & `gatekeeper/claims.py` — Lexical and claim-level truth-preservation verification gates.
- `gatekeeper/controls.py`, `gatekeeper/feedback.py`, `gatekeeper/optimizers.py` — Controlled rewrite and feedback interfaces.
- `gatekeeper/screeners.py` & `gatekeeper/pools.py` — Evaluator prompt interfaces and randomized candidate slates.
- `gatekeeper/llm.py` — Provider-agnostic client, SQLite caching, budget enforcement, and deterministic mock backend.
- `gatekeeper/stats.py` & `gatekeeper/cli.py` — Power simulation, cost estimation, and CLI entry points.

## License

Released under the **MIT License** ([`LICENSE`](LICENSE)).
