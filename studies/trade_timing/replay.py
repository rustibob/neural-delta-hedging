"""Replay the separate 30-day hold-or-reset experiment quoted in the report.

The original timing study selected an Adam rate of 0.003 by validation, then
fitted ten Bernoulli policies with 16 hidden units and 128 updates of 2,048
paths each. actors.npz contains those ten final weight vectors, their fit
seeds and the original input scaler. This script reselects the fixed trigger
on the original validation prices and evaluates the archived actors. Fit
uncertainty is outside the scope of the paired market-path interval.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from daily_hedge.audit import bootstrap

DAYS = 30
SPOT = STRIKE = 100.0
SIGMA = 0.20
FEE = 0.001
STEPS_PER_YEAR = 252
VALIDATION_SEED = 14101
TEST_SEED = 31001
ACTION_SEEDS = range(31100, 31110)
BOOTSTRAP_SEED = 32001


def market_paths(n, seed):
    daily_vol = SIGMA / np.sqrt(STEPS_PER_YEAR)
    z = np.random.default_rng(seed).standard_normal((DAYS, n))
    log_returns = daily_vol * z - 0.5 * daily_vol**2
    spot = np.empty((DAYS + 1, n))
    spot[0] = SPOT
    spot[1:] = SPOT * np.exp(np.cumsum(log_returns, axis=0))
    log_moneyness = np.log(spot[:-1] / STRIKE)
    remaining_vol = SIGMA * np.sqrt(np.arange(DAYS, 0, -1)[:, None] / STEPS_PER_YEAR)
    delta = ndtr(log_moneyness / remaining_vol + remaining_vol / 2)
    premium = SPOT * (2 * ndtr(remaining_vol[0, 0] / 2) - 1)
    return spot, delta, log_moneyness, premium


def terminal_losses(tape, choose):
    """Both rules open at delta, then keep the holding or reset to today's delta."""
    spot, delta, log_moneyness, premium = tape
    shares = delta[0]
    fees = FEE * spot[0] * np.abs(shares)
    gain = shares * (spot[1] - spot[0])
    for day in range(1, DAYS):
        gap = delta[day] - shares
        trade = choose((DAYS-day)/DAYS, log_moneyness[day], gap)
        new_shares = np.where(trade, delta[day], shares)
        fees += FEE * spot[day] * np.abs(new_shares - shares)
        gain += new_shares * (spot[day+1] - spot[day])
        shares = new_shares
    fees += FEE * spot[-1] * np.abs(shares)
    return np.maximum(spot[-1] - STRIKE, 0) - premium - gain + fees


def trigger(width):
    def choose(remaining, log_moneyness, gap):
        return np.abs(gap) > width
    return choose


def sampled_actor(weights, scaler, action_seed):
    rng = np.random.default_rng(action_seed)
    width = (len(weights) - 1) // 5
    inputs, bias, output = np.split(weights[:-1], [3 * width, 4 * width])
    input_matrix = inputs.reshape(3, width)

    def choose(remaining, log_moneyness, gap):
        state = np.stack(np.broadcast_arrays(remaining, log_moneyness, gap), axis=-1)
        scaled = (state - scaler[0]) / scaler[1]
        probability = expit(np.tanh(scaled @ input_matrix + bias) @ output + weights[-1])
        return rng.random(gap.size) < probability
    return choose


def es(loss):
    tail_size = loss.size // 20
    return np.partition(loss, loss.size - tail_size)[-tail_size:].mean()


def replay():
    validation = market_paths(50_000, VALIDATION_SEED)
    # The grid ends with the never-trade rule. The first minimum wins a tie.
    grid = [i / 40 for i in range(21)] + [np.inf]
    width = min(grid, key=lambda w: es(terminal_losses(validation, trigger(w))))
    assert width == .025
    tape = market_paths(100_000, TEST_SEED)
    loss = {"constant": terminal_losses(tape, trigger(width))}
    with np.load(HERE / "actors.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["fit_seed"], np.arange(16101, 16111))
        for fit, (actor, seed) in enumerate(zip(saved["actor"], ACTION_SEEDS, strict=True)):
            loss[fit] = terminal_losses(tape, sampled_actor(actor, saved["scaler"], seed))

    # Average ten separately computed ES values. Each uses its own 5,000 paths.
    fits = list(range(len(ACTION_SEEDS)))
    neural_es = np.mean([es(loss[i]) for i in fits])
    trigger_es = es(loss["constant"])
    draws = bootstrap({k: {"loss": v} for k, v in loss.items()}, 5_000, 1_000, BOOTSTRAP_SEED)
    paired = np.mean([draws[i] for i in fits], axis=0) - draws["constant"]
    lo, hi = np.quantile(paired, [.025, .975])
    return loss, np.array([trigger_es, neural_es, neural_es - trigger_es, lo, hi])


if __name__ == "__main__":
    _, values = replay()
    summary = HERE / "results.csv"
    with summary.open(newline="") as stream:
        rows = {r["policy"]: r for r in csv.DictReader(stream)}
    neural = rows["learned"]
    published = [rows["constant"]["es95_usd"], neural["es95_usd"],
                 neural["difference_vs_constant_usd"], neural["paired_ci_low_usd"],
                 neural["paired_ci_high_usd"]]
    np.testing.assert_allclose(values, np.array(published, dtype=float), rtol=0, atol=1e-9)
    print(f"30-day ES: trigger {values[0]:.6f}, learned {values[1]:.6f}; "
          f"learned minus trigger {values[2]:.6f} [{values[3]:.6f}, {values[4]:.6f}]")
