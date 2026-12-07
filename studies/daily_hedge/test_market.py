"""Deterministic market and ledger checks. Run with python -m unittest test_market."""

import math
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import market


class MarketTests(unittest.TestCase):
    def setUp(self):
        self.spots = np.full((1, 21), 100.0)

    def test_premium_and_atm_delta(self):
        # At the money C = S * erf(sigma * sqrt(T) / sqrt(8)).
        vol_time = 0.2 * math.sqrt(20 / 252)
        expected = 100 * math.erf(vol_time / math.sqrt(8))
        self.assertAlmostEqual(market.premium(), expected, places=12)
        self.assertAlmostEqual(market.delta(self.spots)[0, 0], .5 + expected / 200)

    def test_gbm_engine_on_known_shocks(self):
        # Specify every shock to test GBM drift, scale, cumulation and path axis.
        shocks = np.zeros((2, 20))
        shocks[1, 2:4] = [1.0, -1.0]
        with patch("market.np.random.Generator") as constructor:
            constructor.return_value.standard_normal.return_value = shocks
            spots = market.simulate(2, 0)
        expected = np.full((2, 21), 100.0)
        for p in range(2):
            for t in range(20):
                expected[p, t + 1] = expected[p, t] * math.exp(
                    -(0.2**2) / (2 * 252) + 0.2 * shocks[p, t] / math.sqrt(252)
                )
        assert_allclose(spots, expected, rtol=2e-14)

    def test_feature_scale_and_alignment(self):
        self.spots[0, 1] = 100 * math.exp(-0.2 * math.sqrt(19 / 252))
        self.spots[0, 2:4] = [1, 2000]
        m, time = market.features(self.spots)
        self.assertEqual(m.shape, (1, 20))
        assert_allclose(m[0, :4], [0, -1, -6, 6], atol=1e-13)
        assert_allclose(time[0, [0, 7, 19]], [1, 13 / 20, 1 / 20])

    def test_scheduled_dates_and_band(self):
        self.spots[0] = np.linspace(100, 108, 21)
        delta = market.delta(self.spots)
        for spacing in (1, 2, 5):
            held = market.schedule(self.spots, spacing)
            for t in range(20):
                expected = delta[:, t] if t % spacing == 0 else held[:, t - 1]
                assert_array_equal(held[:, t], expected)
        assert_array_equal(market.band(self.spots, 0), market.schedule(self.spots, 1))
        # Force entries into the lower and upper boundaries, then an unchanged position.
        self.spots[0, 1:4] = [110, 85, 85]
        delta = market.delta(self.spots)[0]
        held = market.band(self.spots, .1)[0]
        self.assertAlmostEqual(held[0], delta[0] - .1)
        self.assertAlmostEqual(held[1], delta[1] - .1)
        self.assertAlmostEqual(held[2], delta[2] + .1)
        assert_array_equal(market.band(self.spots, 1), np.zeros((1, 20)))
        self.assertTrue(np.all((held >= 0) & (held <= 1)))
        # At constant price the two successive bands overlap and the opening
        # holding lies inside the second band.
        self.spots[:] = 100
        flat = market.band(self.spots, .1)[0]
        self.assertEqual(flat[1], flat[0])

    def test_future_price_changes_leave_actions_and_features_unchanged(self):
        changed = self.spots.copy()
        changed[:, 10:] = np.linspace(125, 75, 11)
        policies = [lambda p: market.schedule(p, 2), lambda p: market.band(p, .1),
                    lambda p: market.features(p)[0], lambda p: market.features(p)[1]]
        for policy in policies:
            assert_array_equal(policy(self.spots)[:, :10], policy(changed)[:, :10])

    def test_no_stock_and_fixed_stock(self):
        self.spots[:, -1] = 110
        p = market.premium()
        for holding, gross, fees in [(0, 10 - p, 0), (.5, 5 - p, .105)]:
            holdings = np.full((1, 20), holding)
            result = market.account(self.spots, holdings, .001)
            assert_allclose(result["gross"], [gross])
            assert_allclose(result["fees"], [fees])
            assert_allclose(result["turnover"], [2 * holding])
            assert_allclose(result["loss"], [gross + fees])
            ledger = market.cash_ledger(self.spots, holdings, .001)
            self.assertAlmostEqual(ledger["fee"][0, 0], .001 * 100 * holding)
            self.assertAlmostEqual(ledger["fee"][0, -1], .001 * 110 * holding)
            assert_allclose(ledger["loss"], [gross + fees], atol=1e-12)

    def test_signed_trades_and_cash_balances(self):
        # Hedges earn 0.5*4 + 0.25*(-5) + 0.75*4 = 3.75 dollars.
        # Dollar trades are 50 bought, 26 sold, 49.50 bought, 77.25 sold.
        self.spots[0, 1:] = [104, *([99] * 18), 103]
        holdings = np.array([[.5, .25, *([.75] * 18)]])
        p = market.premium()
        for c in (0.0, .001):
            result = market.account(self.spots, holdings, c)
            ledger = market.cash_ledger(self.spots, holdings, c)
            assert_allclose(result["dollar_turnover"], [202.75])
            assert_allclose(result["turnover"], [2])
            assert_allclose(result["gross"], [-.75 - p])
            assert_allclose(result["loss"], [-.75 - p + 202.75 * c])
            assert_allclose(ledger["loss"], result["loss"], atol=1e-12)
            assert_allclose(ledger["trade"][0, [0, 1, 2, 20]], [.5, -.25, .5, -.75])
            assert_allclose(ledger["cash"][0, [0, 1, 2, 20]],
                            [p - 50 - 50*c, p - 24 - 76*c, p - 73.5 - 125.5*c,
                             p + .75 - 202.75*c])

    def test_action_bounds_and_invalid_fees(self):
        for invalid in (-.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                market.account(self.spots, np.full((1, 20), invalid))
        with self.assertRaises(ValueError):
            market.account(self.spots, np.zeros((1, 20)), -.01)


if __name__ == "__main__":
    unittest.main()
