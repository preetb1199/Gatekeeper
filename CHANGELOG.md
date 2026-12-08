# Changelog — Gaming the Gatekeeper

## v2.1.0 (2026-12) — Public Baseline Harness Release
- Fixed 7 audited statistical and engineering bugs (vendor double-weighting, exact SciPy-free Student-$t$, candidate variance in `simulate_design`, partial-conjunction/IU bounds, theory-fit denominator alignment, full-parameter SQLite cache key, and sorted deterministic bootstrap).
- Added deterministic 300-DPI public design-diagnostic figures (`scripts/regenerate_public_figures.py`), 1-page overview PDF, and GitHub Pages site.
- Verified `65/65` offline tests and `0` ruff lint errors.
