import unittest

import numpy as np

from scripts.resampling_summary import bca_interval, bh_adjust, permutation_p


class ResamplingTests(unittest.TestCase):
    def test_bca_reduces_to_percentiles_for_symmetric_samples(self):
        draws = np.array([-3., -2., -1., 1., 2., 3.])
        jack = np.array([-1., 0., 1.])
        np.testing.assert_allclose(bca_interval(0, draws, jack), np.quantile(draws, [0.025, 0.975]))

    def test_permutation_counts_ties_and_adds_one(self):
        self.assertEqual(permutation_p(-2, [-2, 2, 0]), 0.75)

    def test_bh_restores_input_order(self):
        np.testing.assert_allclose(bh_adjust([0.04, 0.9, 0.01, 0.03]), [0.16/3, 0.9, 0.04, 0.16/3])


if __name__ == '__main__':
    unittest.main()
