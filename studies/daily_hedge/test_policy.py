"""Small deterministic policy and derivative checks. Run python -m unittest test_policy."""
import unittest

import numpy as np

if __package__:
    from . import market, policy
else:
    import market
    import policy


def hand_paths():
    # Deterministic, smooth, differently phased paths; no random data streams.
    day = np.arange(1, 21)
    path = np.arange(1, 58)[:, None]
    returns = 0.009 * np.sin(0.47 * day + 0.32 * path) + 0.000035 * (path - 29)
    return np.column_stack((np.full(len(path), 100.), 100. * np.exp(returns.cumsum(axis=1))))


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.spots = hand_paths()
        self.width = 4
        self.theta = np.linspace(-0.42, 0.71, 5 * self.width + 1)
        self.batch = policy.EpisodeBatch(self.spots)

    def test_forward_independent_scalar_implementation(self):
        x, time = market.features(self.spots)
        replay = policy.holdings(self.spots, self.theta, self.width)
        w, b, output, out_bias = (self.theta[:12].reshape(3, 4), self.theta[12:16],
                                  self.theta[16:20], self.theta[-1])
        for i in (0, 9, 30):
            prev = 0.
            for t in range(20):
                hidden = np.tanh(np.array([x[i, t], time[i, t], prev]) @ w + b)
                prev = 1. / (1. + np.exp(-(hidden @ output + out_bias)))
                self.assertAlmostEqual(replay[i, t], prev, places=13)
        self.assertTrue(np.all((replay >= 0.) & (replay <= 1.)))

    def test_no_lookahead(self):
        altered = self.spots.copy()
        altered[:, 10:] *= 1.3
        old = policy.holdings(self.spots, self.theta, self.width)
        new = policy.holdings(altered, self.theta, self.width)
        np.testing.assert_array_equal(old[:, :10], new[:, :10])
        self.assertGreater(np.max(np.abs(old[:, 10] - new[:, 10])), 1e-4)

    def test_accounting_and_full_parameter_gradients(self):
        h = self.batch.forward(self.theta, self.width)
        for cost in (0., 0.001):
            with self.subTest(cost=cost):
                independent = market.account(self.spots, h.T, cost)["loss"]
                np.testing.assert_allclose(self.batch.losses(h, cost), independent, atol=5e-14)
                sorted_losses = np.sort(independent)
                self.assertGreater(sorted_losses[-3] - sorted_losses[-4], 1e-5)
                ids = np.argsort(independent)[-3:]
                trades = np.diff(h[:, ids], axis=0, prepend=0., append=0.)
                self.assertGreater(np.abs(trades).min(), 1e-7)
                value, gradient = self.batch.value_gradient(self.theta, self.width, cost)
                self.assertAlmostEqual(value, sorted_losses[-3:].mean(), places=12)

                def reference_value(params):
                    weights = policy.holdings(self.spots, params, self.width)
                    losses = market.account(self.spots, weights, cost)["loss"]
                    return np.sort(losses)[-3:].mean()

                step = 1e-5
                numeric = []
                for coordinate in range(len(self.theta)):
                    perturbation = np.zeros_like(self.theta)
                    perturbation[coordinate] = step
                    numeric.append((reference_value(self.theta + perturbation)
                                    - reference_value(self.theta - perturbation)) / (2 * step))
                np.testing.assert_allclose(gradient, numeric, rtol=2e-5, atol=2e-8)

    def test_tail_cutoff_tie(self):
        losses = np.zeros(40)
        losses[[2, 6]] = 3.
        losses[11] = 4.
        np.testing.assert_array_equal(np.sort(policy.tail_indices(losses)), [2, 11])
        self.assertEqual(policy.es95(losses), 3.5)


if __name__ == "__main__":
    unittest.main()
