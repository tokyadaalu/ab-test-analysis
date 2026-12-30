import unittest
from ab_test import sample_size_per_arm, srm_pvalue, two_proportion_test, decide, norm_ppf


class ABTest(unittest.TestCase):
    def test_norm_ppf(self):
        self.assertAlmostEqual(norm_ppf(0.975), 1.95996, places=4)

    def test_sample_size_matches_standard_formula(self):
        # 10% -> 12% (20% relative), alpha .05, power .8: textbook answer ~3,841 per arm
        self.assertAlmostEqual(sample_size_per_arm(0.10, 0.20), 3841, delta=5)

    def test_srm_detects_broken_split(self):
        self.assertGreater(srm_pvalue(50000, 50100), 0.05)
        self.assertLess(srm_pvalue(50000, 52000), 0.001)

    def test_significant_lift_ships_and_guardrail_blocks(self):
        primary = two_proportion_test(800, 10000, 950, 10000)
        flat = two_proportion_test(200, 10000, 205, 10000)
        worse = two_proportion_test(200, 10000, 300, 10000)
        self.assertTrue(decide(primary, flat, 0.5).startswith("SHIP"))
        self.assertTrue(decide(primary, worse, 0.5).startswith("DO NOT SHIP"))
        self.assertTrue(decide(primary, flat, 0.0001).startswith("STOP"))


if __name__ == "__main__":
    unittest.main()
