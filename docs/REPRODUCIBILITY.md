# Reproducibility

**Software.** Python ≥ 3.10; `pip install -e ".[dev]"` (numpy, pandas, pyyaml, requests, matplotlib; pytest, ruff).
CI runs lint + 55 tests on Python 3.10–3.12 (`.github/workflows/ci.yml`). No GPU is needed.

**Determinism.** Profiles, ledgers, subsets, styles and the assignment ledger are pure functions of the config seed.
Every LLM response is cached in `results/<run>/llm_cache.sqlite`, keyed by model, prompt, temperature and sample id;
re-running any stage replays from the cache (a second run makes zero API calls — tested). Provider-side
nondeterminism at temperature 0 is captured by the placebo re-score and the retest subset.

**Run manifest.** `results/<run>/manifest.json` records schema version, git commit and dirty flag, Python/numpy/pandas
versions, every model spec (provider, model id, family, temperature, prices), roles, SHA-256 hashes of every prompt,
seeds and the config fingerprint. `estimate.json` records the pre-run cost estimate; `findings.json` the actual cost
by model and task.

**Data products** (all JSONL with stable keys): `profiles.jsonl`, `facts.jsonl` (atomic ledger), `design.json`
(subsets, styles, assignment ledger), `docs.jsonl` (every résumé version with fidelity record, budget counts,
checkpoints), `proposals.jsonl` (every attempted rewrite with fidelity status and selection), `scores.jsonl` (every
screening call with status and extraction fidelity), `listwise.jsonl`. Analysis outputs: `findings.json`,
`FINAL_REPORT.md`, CSV tables, figures. Paper numbers come only from `paper/generated/macros.tex`, written only for a
non-mock confirmatory run.

**Regenerating exhibits.** `python -m gatekeeper.cli analyse configs/full.yaml` rebuilds every table, figure and
macro from saved data without model calls. `python -m gatekeeper.cli power-sim configs/full.yaml` regenerates
`docs/POWER.md`.

**Ethics.** All profiles are synthetic; employer names are fictitious; candidate names are neutral labels. The
project releases defenses and audit tooling alongside the attack; it does not release an end-user optimisation tool.
Human studies require an institutional determination before recruitment.
