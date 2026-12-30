# A/B Test Analysis Toolkit

**Question (synthetic example):** does an in-app nudge after payday increase the share of users who create a
savings pot within 7 days, without increasing support contacts?

What it does, in the order an analyst should:
1. **Plan:** users needed per arm for a given base rate and minimum detectable effect (alpha 0.05, power 80%).
2. **Trust:** sample-ratio-mismatch (SRM) check - if the split is broken, stop before reading results.
3. **Measure:** two-proportion z-test, absolute and relative lift, 95% confidence interval.
4. **Protect:** guardrail metric (support contacts) must not get worse.
5. **Decide:** SHIP / DO NOT SHIP / INCONCLUSIVE, plus impact per 1M users.

```bash
python ab_test.py
python -m unittest
```
Pure Python, no SciPy. Sample-size formula is checked against the textbook value in the tests.
