import unittest

import numpy as np

from scripts.resample_sessions import generate, slope


class RefitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        n = 8
        x = rng.normal(size=(n, 3))
        x -= x.mean(axis=1, keepdims=True)
        group = rng.normal(size=(n, 1))
        noise = rng.normal(size=x.shape)
        noise -= noise.mean(axis=1, keepdims=True)
        noise -= (np.sum(noise * x) / np.sum(x * x)) * x
        y = 1.6 * x + group + noise
        self.panel = np.stack([np.ones_like(x), x, y], axis=-1)

    def test_within_slope(self):
        self.assertAlmostEqual(slope(self.panel), 1.6, places=8)

    def test_paired_draws(self):
        other = self.panel.copy()
        other[:, :, -1] *= 2
        models = {'a': self.panel, 'b': other}
        for shuffle in (False, True):
            estimates = [value for _, _, value in generate(models, 3, 77, shuffle)]
            np.testing.assert_allclose(estimates[1::2], 2 * np.array(estimates[::2]), atol=1e-7)


if __name__ == '__main__':
    unittest.main()
