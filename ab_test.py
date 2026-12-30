"""A/B test analysis: sample-size planning, SRM check, two-proportion z-test, lift CI, guardrail and decision.

Example experiment (synthetic data): does an in-app nudge after payday increase the share of users
who create a savings pot within 7 days, without increasing support contacts (guardrail)?
Pure Python (no SciPy needed).
"""
import math
import random
from dataclasses import dataclass


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def norm_ppf(p):
    """Inverse normal CDF by bisection (accurate enough for planning)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if norm_cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def sample_size_per_arm(base_rate, mde_rel, alpha=0.05, power=0.8):
    """Users per arm to detect a relative lift of mde_rel on base_rate (two-sided)."""
    p1, p2 = base_rate, base_rate * (1 + mde_rel)
    z_a, z_b = norm_ppf(1 - alpha / 2), norm_ppf(power)
    pbar = (p1 + p2) / 2
    n = (z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return math.ceil(n)


def srm_pvalue(n_control, n_treatment, expected_split=0.5):
    """Sample-ratio-mismatch check (chi-square, 1 df). p < 0.001 means the randomisation is broken."""
    total = n_control + n_treatment
    e_c, e_t = total * expected_split, total * (1 - expected_split)
    chi2 = (n_control - e_c) ** 2 / e_c + (n_treatment - e_t) ** 2 / e_t
    return math.erfc(math.sqrt(chi2 / 2))


@dataclass
class Result:
    rate_c: float
    rate_t: float
    abs_lift: float
    rel_lift: float
    ci_low: float
    ci_high: float
    p_value: float


def two_proportion_test(conv_c, n_c, conv_t, n_t, alpha=0.05):
    p_c, p_t = conv_c / n_c, conv_t / n_t
    pooled = (conv_c + conv_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pooled
    p_value = 2 * (1 - norm_cdf(abs(z)))
    se = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_a = norm_ppf(1 - alpha / 2)
    diff = p_t - p_c
    return Result(p_c, p_t, diff, diff / p_c, diff - z_a * se, diff + z_a * se, p_value)


def simulate(n_per_arm=20000, base=0.080, lift=0.10, support_base=0.020, support_lift=0.0, seed=42):
    rng = random.Random(seed)
    n_c = n_per_arm + rng.randint(-150, 150)
    n_t = 2 * n_per_arm - n_c
    conv_c = sum(rng.random() < base for _ in range(n_c))
    conv_t = sum(rng.random() < base * (1 + lift) for _ in range(n_t))
    sup_c = sum(rng.random() < support_base for _ in range(n_c))
    sup_t = sum(rng.random() < support_base * (1 + support_lift) for _ in range(n_t))
    return n_c, n_t, conv_c, conv_t, sup_c, sup_t


def decide(primary, guardrail, srm_p, alpha=0.05):
    if srm_p < 0.001:
        return "STOP: sample ratio mismatch - fix assignment before reading results"
    if guardrail.p_value < alpha and guardrail.abs_lift > 0:
        return "DO NOT SHIP: guardrail (support contacts) got worse"
    if primary.p_value < alpha and primary.ci_low > 0:
        return "SHIP: significant positive lift and guardrail is flat"
    return "INCONCLUSIVE: keep the control, or rerun with more users"


def main():
    n = sample_size_per_arm(0.08, 0.10)
    print(f"Plan: detect a 10% relative lift on an 8% base rate -> {n:,} users per arm (alpha 0.05, power 80%)")
    n_c, n_t, cc, ct, sc, st = simulate()
    srm = srm_pvalue(n_c, n_t)
    primary = two_proportion_test(cc, n_c, ct, n_t)
    guard = two_proportion_test(sc, n_c, st, n_t)
    print(f"Users: control {n_c:,}, treatment {n_t:,} | SRM p = {srm:.3f}")
    print(f"Savings pot created: {primary.rate_c:.2%} -> {primary.rate_t:.2%} "
          f"(relative lift {primary.rel_lift:+.1%}, 95% CI {primary.ci_low:+.2%} to {primary.ci_high:+.2%} pts, p = {primary.p_value:.4f})")
    print(f"Guardrail support contacts: {guard.rate_c:.2%} -> {guard.rate_t:.2%} (p = {guard.p_value:.3f})")
    extra = primary.abs_lift * 1_000_000
    print(f"Impact: ~{extra:,.0f} more users with a savings pot per 1M eligible users")
    print("Decision:", decide(primary, guard, srm))


if __name__ == "__main__":
    main()

