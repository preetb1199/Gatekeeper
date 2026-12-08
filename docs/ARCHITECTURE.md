# Gaming the Gatekeeper v2.1 — Harness Architecture

## Module Breakdown
- **`gatekeeper/profiles.py`**: Generates 100% synthetic, zero-PII candidate profiles, atomic fact ledgers, job descriptions, and structured rubrics.
- **`gatekeeper/facts.py` & `gatekeeper/claims.py`**: Enforces lexical and claim-level truth-preservation invariants so candidate rewrites cannot fabricate credentials or inflate experience.
- **`gatekeeper/controls.py`, `feedback.py`, `optimizers.py`**: Implements controlled polish/keyword baselines and equal-budget feedback-guided rewrite interfaces.
- **`gatekeeper/screeners.py` & `pools.py`**: Randomized candidate slate construction, vendor-balanced target lists (`Config.confirmatory_targets`), and listwise/pointwise evaluator interfaces.
- **`gatekeeper/llm.py`**: Provider-agnostic HTTP client with full-parameter SHA-256 SQLite caching, spend caps, and a `$0.00` deterministic mock backend (`configs/smoke.yaml`).
- **`gatekeeper/stats.py` & `cli.py`**: Exact SciPy-free Student-$t$ quantiles, deterministic sorted cluster bootstrap, Monte-Carlo power simulator (`power-sim`), and pre-flight cost estimator (`estimate`).
