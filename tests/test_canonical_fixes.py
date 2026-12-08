"""Regression tests for canonical v2.1+ statistical, cache, and reproducibility fixes."""
from __future__ import annotations

from gatekeeper.analysis2 import Analysis2
from gatekeeper.config import Config
from gatekeeper.llm import LLM, Cache, CostTracker, ModelSpec
from gatekeeper.profiles import Profile
from gatekeeper.stats import simulate_design


def test_confirmatory_targets_no_family_double_weighting():
    """When two targets share a confirmatory family (e.g., gpt4o_mini and gpt54_nano in openai),
    confirmatory_targets must select exactly one target per confirmatory family by default."""
    cfg = Config.load("configs/full.yaml")
    assert cfg.confirmatory_families == ["openai", "alibaba", "google"]
    assert cfg.confirmatory_targets == ["gpt4o_mini", "qwen72b", "gemini_flash"]
    assert "gpt54_nano" not in cfg.confirmatory_targets


def test_simulate_design_includes_candidate_variance():
    """Fixing 0 * cand -> cand means larger sd_cand should materially reduce power at fixed effect."""
    low = simulate_design(n_jobs=12, n_cand=10, n_targets=3, effect=1.0,
                          sd_job_effect=0.2, sd_cand=0.1, sd_target=0.0, sd_noise=0.5, reps=400, seed=42)
    high = simulate_design(n_jobs=12, n_cand=10, n_targets=3, effect=1.0,
                           sd_job_effect=0.2, sd_cand=8.0, sd_target=0.0, sd_noise=0.5, reps=400, seed=42)
    assert low["power_or_type1"] > high["power_or_type1"] + 0.15


def test_simulate_design_quantifies_crossed_target_type1_inflation():
    """If target models are drawn randomly and crossed across jobs (sd_target_shared > 0),
    1-way occupation clustering inflates Type-I error well above 0.05 (justifying C3)."""
    r_crossed = simulate_design(effect=0.0, sd_target=0.0, sd_target_shared=1.0, reps=400, seed=3)
    assert r_crossed["power_or_type1"] > 0.12


def test_exact_student_t_without_scipy():
    """Exact scipy-free Student-t survival & quantile must match exact df=11 critical values
    (eliminating the silent Gaussian z-approximation fallback that inflated Type-I error to 7.3%)."""
    from gatekeeper.stats import _t_ppf, _t_sf
    assert abs(_t_ppf(0.95, 11) - 1.7958848) < 1e-5
    assert abs(_t_ppf(0.975, 11) - 2.2009852) < 1e-5
    assert abs(_t_sf(2.2009852, 11) - 0.025) < 1e-6


def test_llm_cache_key_includes_extra_and_max_tokens(tmp_path):
    """Changing spec.extra (e.g. thinking disabled) or max_tokens must not hit stale cache."""
    cache = Cache(tmp_path / "cache.sqlite")
    tracker = CostTracker(10.0)
    msgs = [{"role": "user", "content": "ping"}]

    s1 = ModelSpec(name="m", provider="mock", model="m1", max_tokens=500, extra={"thinking": {"type": "enabled"}})
    s2 = ModelSpec(name="m", provider="mock", model="m1", max_tokens=500, extra={"thinking": {"type": "disabled"}})
    s3 = ModelSpec(name="m", provider="mock", model="m1", max_tokens=1000, extra={"thinking": {"type": "disabled"}})

    LLM(s1, cache, tracker).chat(msgs, task="ping")
    assert tracker.cached == 0
    LLM(s1, cache, tracker).chat(msgs, task="ping")
    assert tracker.cached == 1
    LLM(s2, cache, tracker).chat(msgs, task="ping")
    assert tracker.cached == 1  # miss because extra changed
    LLM(s3, cache, tracker).chat(msgs, task="ping")
    assert tracker.cached == 1  # miss because max_tokens changed


def test_boot_order_invariant(tmp_path):
    """Cluster bootstrap results must be bit-for-bit identical regardless of dict insertion order."""
    cfg = Config.load("configs/smoke.yaml")
    cfg.results_dir = str(tmp_path)
    profs = [
        Profile(id=f"j{j}_p{i}", job_id=f"j{j}", tier=0.5, skills=[], total_years=3, degree="bachelor",
                field="CS", history=[], gold=50.0, gold_alt={})
        for j in range(4) for i in range(6)
    ]
    a = Analysis2(cfg, profs, {}, [], [], {"subsets": {}, "ledger": {}})
    vals_fwd = {p.id: float(idx % 5) for idx, p in enumerate(profs)}
    vals_rev = dict(reversed(list(vals_fwd.items())))
    assert a.boot(vals_fwd) == a.boot(vals_rev)
