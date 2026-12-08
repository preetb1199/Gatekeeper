import numpy as np

from gatekeeper.stats import cluster_bootstrap, holm, kendall_tau_b, wilson


def test_kendall_extremes():
    assert kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0


def test_wilson_bounds():
    lo, hi = wilson(0, 30)
    assert lo == 0 and 0.1 < hi < 0.13


def test_cluster_bootstrap_detects_shift():
    rng = np.random.default_rng(0)
    g = {f"j{i}": rng.normal(2.0, 1.0, 30) for i in range(10)}
    est, lo, hi, p = cluster_bootstrap(g, np.mean, B=500)
    assert lo > 1.0 and hi < 3.0 and p < 0.01
    g0 = {f"j{i}": rng.normal(0.0, 1.0, 30) for i in range(10)}
    _, lo0, hi0, p0 = cluster_bootstrap(g0, np.mean, B=500)
    assert lo0 < 0 < hi0 and p0 > 0.05


def test_holm_monotone():
    r = holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert r["a"]["p_holm"] <= r["b"]["p_holm"] <= r["c"]["p_holm"]
    assert r["a"]["reject"] and not r["c"]["reject"]


def test_cluster_t_test_and_partial_conjunction():
    from gatekeeper.stats import cluster_t_test, partial_conjunction
    r = cluster_t_test({str(i): 1.0 + 0.1 * (i % 3) for i in range(12)})
    assert r["p"] < 0.001 and r["df"] == 11 and r["lo"] < r["est"] < r["hi"]
    assert cluster_t_test({"a": 1.0, "b": 2.0})["n_clusters"] == 2  # too few clusters -> nan estimate
    assert partial_conjunction([0.01, 0.03, 0.5], 2) == 0.06
    assert partial_conjunction([0.01], 2) != partial_conjunction([0.01], 2)  # nan when fewer than u tests


def test_verdicts_never_pass_on_missing_or_unadjusted():
    from gatekeeper.stats import verdicts
    res = {"C1": {"p": 0.04, "estimable": True, "upper_against": 1.0, "null": 0.0},
           "C2": {"p": 0.03, "estimable": True, "upper_against": 1.0, "null": 0.0},
           "C3": {"p": float("nan"), "estimable": False},
           "C4": {"p": 0.001, "estimable": True, "upper_against": -0.5, "null": 0.0}}
    v = verdicts(res, 0.05)
    assert v["C3"]["verdict"] == "NOT_ESTIMABLE"
    assert v["C4"]["verdict"] == "PASS"
    # 0.03 and 0.04 are < .05 unadjusted but Holm (3 tests) gives 0.06/0.06 -> not PASS
    assert v["C1"]["verdict"] != "PASS" and v["C2"]["verdict"] != "PASS"
    v2 = verdicts({"C1": {"p": 0.9, "estimable": True, "upper_against": -0.2, "null": 0.0}})
    assert v2["C1"]["verdict"] == "FAIL"


def test_simulated_type_one_error_and_coverage_are_calibrated():
    from gatekeeper.stats import simulate_design
    r0 = simulate_design(effect=0.0, reps=600, seed=3)
    assert 0.02 <= r0["power_or_type1"] <= 0.09
    assert 0.91 <= r0["ci_coverage"] <= 0.98
