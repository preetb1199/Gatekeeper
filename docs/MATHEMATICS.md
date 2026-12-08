# Gaming the Gatekeeper v2.1 — Statistical Design & Verification

## 1. Exact SciPy-Free Student-$t$ Inference
In small-cluster designs with $J$ occupations ($\mathrm{df} = J - 1$), using Gaussian critical values $z_{0.975} = 1.960$ instead of exact Student-$t$ quantiles inflates Type-I error (`7.3%` at $\mathrm{df}=11$) and under-covers 95% intervals (`91.6%`). `gatekeeper/stats.py` implements exact regularized incomplete beta CDF inversion via bisection (`_t_ppf(0.975, 11) = 2.200985`), restoring calibrated small-cluster coverage (`93.9%–94.0%`).

## 2. Fixed-Target vs. Crossed Random-Target Inference
Monte-Carlo design simulations (`simulate_design`, 1,000 replications at $J=12, N=30, T=3$) demonstrate:
- Under fixed evaluator targets, power reaches `75.0%` ($\sigma_{\text{job}}=1$) and `44.0%` ($\sigma_{\text{job}}=2$) at a 1-point effect, and `100.0%` / `89.4%` at a 2-point effect.
- Under crossed random evaluator targets ($\sigma_{\text{shared}}=1.0$), naive 1-way occupation clustering inflates Type-I error to `16.3%` (`75.2%` coverage), proving multi-family partial-conjunction bounds are required to claim cross-model generalization.
