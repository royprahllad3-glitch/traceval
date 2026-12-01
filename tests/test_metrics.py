"""Tests for statistical metrics: pass@k, pass^k, and bootstrap CIs."""

import unittest

from traceval.core.metrics import bootstrap_ci, pass_at_k, pass_pow_k


class TestMetrics(unittest.TestCase):
    def test_pass_at_k_and_pass_pow_k(self) -> None:
        self.assertAlmostEqual(pass_at_k(n=3, c=3, k=3), 1.0)
        self.assertAlmostEqual(pass_pow_k(n=3, c=3, k=3), 1.0)

        self.assertAlmostEqual(pass_at_k(n=3, c=1, k=3), 1.0)
        self.assertAlmostEqual(pass_pow_k(n=3, c=1, k=3), 0.0)

        self.assertAlmostEqual(pass_at_k(n=4, c=2, k=2), 1.0 - (1 / 6))
        self.assertAlmostEqual(pass_pow_k(n=4, c=2, k=2), 1 / 6)

    def test_bootstrap_ci(self) -> None:
        lo, hi = bootstrap_ci([0.8, 0.9, 1.0, 0.7, 0.85])
        self.assertLessEqual(lo, 0.85)
        self.assertGreaterEqual(hi, 0.85)


if __name__ == "__main__":
    unittest.main()
