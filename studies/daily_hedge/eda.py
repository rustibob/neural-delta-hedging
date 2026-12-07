"""Regenerate the development-only market diagnostics from the validation seed."""

import argparse
import json
from pathlib import Path

import numpy as np

import market


def mean_check(values, expected):
    """Monte Carlo uncertainty in a mean from independent simulated paths."""
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    se = sd / np.sqrt(values.size)
    return dict(mean=mean, expected=expected, sd=sd, se=float(se), z=float((mean-expected)/se))


def describe(config):
    n = config["validation_n"]
    spots = market.simulate(n, config["validation_seed"])
    daily = np.diff(np.log(spots), axis=1)
    drift = -(market.SIGMA ** 2) * market.DT / 2
    variance = market.SIGMA ** 2 * market.DT
    log_mean = mean_check(daily, drift)
    sample_variance = float(daily.var(ddof=1))
    # Under independent Gaussian shocks, variance of sample variance is 2v²/(n-1).
    variance_se = variance * np.sqrt(2 / (daily.size - 1))

    times = np.arange(market.DAYS, 0, -1) * market.DT
    normalizer = market.SIGMA * np.sqrt(times)
    raw = np.log(spots[:, :-1] / market.K) / normalizer
    moneyness, time_fraction = market.features(spots)
    clipped = np.abs(raw) > 6
    np.testing.assert_array_equal(moneyness, np.clip(raw, -6, 6))
    np.testing.assert_allclose(time_fraction, np.broadcast_to(times / market.T, raw.shape))
    reconstructed = market.K * np.exp(moneyness * normalizer)
    cash_payoff = np.maximum(spots[:, -1] - market.K, 0)
    days = [dict(day=t, decisions=int(n), count=int(clipped[:, t].sum()),
                 frequency=float(clipped[:, t].mean()))
            for t in range(market.DAYS)]
    return dict(
        split="validation", seed=config["validation_seed"], n=n, days=market.DAYS,
        tail_n=int(np.ceil(.05 * n)), decision_count=int(daily.size),
        premium=market.premium(), payoff=mean_check(cash_payoff, market.premium()),
        terminal_spot=mean_check(spots[:, -1], market.S0),
        log_return=dict(**log_mean, expected_sd=float(np.sqrt(variance)),
                        variance=sample_variance, expected_variance=variance,
                        variance_se=float(variance_se), variance_z=float((sample_variance-variance)/variance_se)),
        clipping=dict(count=int(clipped.sum()), frequency=float(clipped.mean()),
                      count_low=int((raw < -6).sum()), count_high=int((raw > 6).sum()),
                      paths_ever_clipped=int(clipped.any(axis=1).sum()),
                      last_five_days_count=int(clipped[:, -5:].sum()),
                      last_five_days_frequency=float(clipped[:, -5:].mean()),
                      by_day=days),
        features=dict(unclipped_spot_reconstruction_max_abs_error=float(
            np.abs(reconstructed[~clipped] - spots[:, :-1][~clipped]).max()),
            decision_day_first=0, decision_day_last=market.DAYS-1,
            time_fraction_first=float(time_fraction[0, 0]), time_fraction_last=float(time_fraction[0, -1]))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=Path("results/eda.json"))
    args = parser.parse_args()
    data = describe(json.loads(args.config.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Saved {data['n']:,}-path validation diagnostics to {args.output}")
