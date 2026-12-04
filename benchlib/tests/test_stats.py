"""Offline unit tests for benchlib.core.stats (hand-computed cases)."""
import math
import unittest

from benchlib.core import stats


class TestPercentiles(unittest.TestCase):
    def test_median_p95_p99_on_1_to_10(self):
        vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        # linear interpolation: median = (5+6)/2
        self.assertAlmostEqual(stats.median(vals), 5.5)
        # p95: pos = 9*0.95 = 8.55 -> between v[8]=9 and v[9]=10
        self.assertAlmostEqual(stats.p95(vals), 9 + 0.55, places=10)
        # p99: pos = 9*0.99 = 8.91
        self.assertAlmostEqual(stats.p99(vals), 9 + 0.91, places=10)

    def test_single_value_and_unsorted_input(self):
        self.assertEqual(stats.median([7]), 7.0)
        self.assertEqual(stats.p95([10, 1]), stats.p95([1, 10]))

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            stats.median([])

    def test_min_of_n_skips_missing_and_raises_when_none(self):
        rows = [{"tps": None}, {"tps": 30.0}, {"tps": 12.5}]
        self.assertEqual(stats.min_of_n(rows, "tps"), {"tps": 12.5})
        with self.assertRaises(ValueError):
            stats.min_of_n([{"tps": None}], "tps")
        # callable key + object rows
        self.assertEqual(
            stats.min_of_n([3, 1, 2], lambda x: x), 1)


class TestBinomial(unittest.TestCase):
    def test_exact_two_sided_p(self):
        # n=4, 3 wins 1 loss: p = 2*(C(4,0)+C(4,1))/16 = 10/16
        self.assertAlmostEqual(stats.binom_two_sided(3, 1), 0.625)
        # 4/0 sweep: p = 2*(1/16) = 0.125
        self.assertAlmostEqual(stats.binom_two_sided(4, 0), 0.125)
        # perfectly split -> 1.0 (cap)
        self.assertAlmostEqual(stats.binom_two_sided(2, 2), 1.0)
        # no non-tied pairs -> no evidence
        self.assertEqual(stats.binom_two_sided(0, 0), 1.0)
        # n=2: 2/0 -> 2*(1/4) = 0.5
        self.assertAlmostEqual(stats.binom_two_sided(2, 0), 0.5)


class TestPairedStats(unittest.TestCase):
    def test_hand_computed_case(self):
        a = [1.0, 2.0, 3.0, 4.0]
        b = [2.0, 4.0, 6.0, 8.0]        # deltas 1,2,3,4
        r = stats.paired_stats(a, b)
        self.assertEqual(r["n"], 4)
        self.assertAlmostEqual(r["mean_delta"], 2.5)
        # sample sd of 1,2,3,4 = sqrt(5/3); SE = sd/2
        self.assertAlmostEqual(r["se"], math.sqrt(5.0 / 3.0) / 2.0, places=12)
        self.assertAlmostEqual(r["z"], 2.5 / r["se"], places=12)
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (4, 0, 0))
        self.assertAlmostEqual(r["binomial_p"], 0.125)
        self.assertEqual(r["first_match"], 0)
        self.assertEqual(r["drift"], {"final": 10.0, "max_abs": 10.0})

    def test_higher_is_better_flips_wins(self):
        a = [1.0, 2.0, 3.0, 4.0]
        b = [2.0, 4.0, 6.0, 8.0]
        r = stats.paired_stats(a, b, higher_is_better=False)
        self.assertEqual((r["wins"], r["losses"]), (0, 4))

    def test_identical_series_exact_identity(self):
        r = stats.paired_stats([5.0, 5.0], [5.0, 5.0])
        self.assertEqual(r["mean_delta"], 0.0)
        self.assertEqual(r["se"], 0.0)
        self.assertIsNone(r["z"])          # |0|/0 is "n/a", not infinity
        self.assertEqual(r["binomial_p"], 1.0)
        self.assertEqual(r["first_match"], 2)

    def test_uniform_shift_se_zero_z_none(self):
        r = stats.paired_stats([1.0, 2.0], [1.5, 2.5])
        self.assertEqual(r["se"], 0.0)
        self.assertIsNone(r["z"])
        self.assertEqual(r["drift"]["final"], 1.0)

    def test_drift_tracks_running_cumsum(self):
        # deltas +5, -4, -4, +5 -> cumsum 5,1,-3,2 : max_abs = 5
        a = [0.0, 0.0, 0.0, 0.0]
        b = [5.0, -4.0, -4.0, 5.0]
        r = stats.paired_stats(a, b)
        self.assertEqual(r["drift"], {"final": 2.0, "max_abs": 5.0})

    def test_length_mismatch_and_empty_raise(self):
        with self.assertRaises(ValueError):
            stats.paired_stats([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            stats.paired_stats([], [])


class TestBootstrap(unittest.TestCase):
    def test_reproducible_with_same_seed(self):
        d = [0.1, -0.2, 0.3, 0.0, 0.4, -0.1, 0.2, 0.5]
        ci1 = stats.bootstrap_ci(d, seed=7, n=2000)
        ci2 = stats.bootstrap_ci(d, seed=7, n=2000)
        self.assertEqual(ci1, ci2)

    def test_ci_brackets_mean_and_orders(self):
        d = [1.0, 1.1, 0.9, 1.05, 0.95, 1.02, 0.98, 1.01]
        lo, hi = stats.bootstrap_ci(d, seed=3, n=2000)
        self.assertLess(lo, hi)
        mean = sum(d) / len(d)
        self.assertLessEqual(lo, mean)
        self.assertLessEqual(mean, hi)

    def test_degenerate_deltas_ci_collapses(self):
        lo, hi = stats.bootstrap_ci([2.0] * 8, seed=1, n=500)
        self.assertAlmostEqual(lo, 2.0)
        self.assertAlmostEqual(hi, 2.0)


if __name__ == "__main__":
    unittest.main()
