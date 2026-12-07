"""Inventory sensitivity, trading frequency and terminal tail losses of the daily hedge."""

import argparse
import csv
import gzip
import json
from math import isclose
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from studies.daily_hedge import market, policy

ANALYSIS = Path(__file__).resolve().parent
DAILY_HEDGE = ANALYSIS.parent / "studies" / "daily_hedge"
RESULTS = DAILY_HEDGE / "results"
SUMMARY = ANALYSIS / "results" / "policy_behaviour.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def response(weights, width, moneyness, time_fraction, previous):
    """Evaluate one decision and its derivative with respect to incoming inventory."""
    wx, wt, wh, bias, output, offset = policy.unpack(weights, width)
    hidden = np.tanh(
        np.outer(np.atleast_1d(moneyness), wx)
        + np.outer(np.atleast_1d(previous), wh)
        + wt * time_fraction
        + bias
    )
    holding = expit(hidden @ output + offset)
    sensitivity = holding * (1 - holding) * ((1 - hidden**2) @ (wh * output))
    return holding, sensitivity


def inventory_response(validation, selection, weights):
    day = 10
    inherited = np.array([0.25, 0.50, 0.75])
    moneyness, remaining = market.features(validation)
    time_fraction = remaining[0, day]
    near_strike = np.abs(moneyness[:, day]) <= 0.25
    width = selection["primary_width"]
    profiles = {}
    for name, fit in selection["fees"].items():
        parameters = weights[fit["weight_key"]]
        holdings = policy.holdings(validation, parameters, width)
        previous = holdings[:, day - 1]
        # Check the one-date formula against the network's full rollout.
        rolled, _ = response(parameters, width, moneyness[:, day], time_fraction, previous)
        np.testing.assert_allclose(rolled, holdings[:, day], rtol=0, atol=2e-15)
        target, slope = response(parameters, width, 0, time_fraction, inherited)

        step = 1e-5
        plus, _ = response(parameters, width, 0, time_fraction, inherited + step)
        minus, _ = response(parameters, width, 0, time_fraction, inherited - step)
        np.testing.assert_allclose((plus - minus) / (2 * step), slope, atol=1e-8, rtol=1e-7)

        profile = []
        for held, new, sensitivity in zip(inherited, target, slope, strict=True):
            visits = np.count_nonzero(near_strike & (np.abs(previous - held) <= 0.05))
            profile.append({
                "previous_shares": float(held),
                "new_shares": float(new),
                "trade_shares": float(new - held),
                "d_new_d_previous": float(sensitivity),
                "validation_visits_nearby": int(visits),
            })
        orders = np.diff(holdings, axis=1)
        profiles[name] = {
            "cost": fit["cost"],
            "weight_key": fit["weight_key"],
            "day10_near_strike_visits": int(near_strike.sum()),
            "profile": profile,
            "validation_intermediate_decisions": int(orders.size),
            "exact_zero_orders": int(np.count_nonzero(orders == 0)),
            "mean_absolute_order_shares": float(np.abs(orders).mean()),
        }

    return {
        "status": "post-study descriptive check; validation only",
        "validation_paths": len(validation),
        "day": day,
        "spot_at_probe": market.K,
        "normalised_moneyness_at_probe": 0,
        "time_fraction": float(time_fraction),
        "neighbourhood": {
            "absolute_normalised_moneyness_at_most": 0.25,
            "absolute_previous_holding_difference_at_most": 0.05,
        },
        "intermediate_trade_dates": [1, market.DAYS - 1],
        "policies": profiles,
    }


def trade_counts(holdings):
    """Count orders between consecutive decisions, excluding entry and liquidation."""
    orders = np.diff(holdings, axis=1)
    return {
        "between_day_decisions": int(orders.size),
        "exact_holds": int(np.count_nonzero(orders == 0)),
        "median_absolute_order_shares": float(np.median(np.abs(orders))),
    }


def check_path_records(book):
    """Check the cash flows and ordering against each published neural test episode."""
    with gzip.open(RESULTS / "path_records.csv.gz", "rt", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["policy"] == "neural" and float(row["fee"]) == market.COST
        ]
    np.testing.assert_array_equal(
        [int(row["path_id"]) for row in rows], np.arange(len(book["loss"]))
    )
    for field in ("gross", "fees", "loss"):
        np.testing.assert_allclose(
            book[field], [float(row[field]) for row in rows], atol=2e-12, rtol=0
        )


def tail_errors(spots, holdings):
    """Compare the neural policy's worst terminal losses with the whole test sample."""
    book = market.account(spots, holdings, market.COST)
    check_path_records(book)
    before, after = spots[:, -2], spots[:, -1]
    change = after - before
    held = holdings[:, -1]
    daily_vol = market.SIGMA * np.sqrt(market.DT)
    scaled = np.log(before / market.K) / daily_vol
    np.testing.assert_allclose(np.clip(scaled, -6, 6), market.features(spots)[0][:, -1])
    delta = market.delta(spots)[:, -1]
    call_mark = before * delta - market.K * ndtr(scaled - daily_vol / 2)
    final_error = np.maximum(after - market.K, 0) - call_mark - held * change

    observations = {
        "stock_move_usd": change,
        "absolute_stock_move_usd": np.abs(change),
        "holding_shares": held,
        "holding_minus_delta_shares": held - delta,
        "final_gross_error_usd": final_error,
        "gross_loss_usd": book["gross"],
        "fees_usd": book["fees"],
        "loss_usd": book["loss"],
    }
    groups = {"all": np.arange(len(spots)), "neural_tail": policy.tail_indices(book["loss"])}
    summary = {}
    for name, ids in groups.items():
        means = {field: float(values[ids].mean()) for field, values in observations.items()}
        np.testing.assert_allclose(means["gross_loss_usd"] + means["fees_usd"], means["loss_usd"])
        crossings = (before[ids] > market.K) != (after[ids] > market.K)
        summary[name] = {
            "n": len(ids),
            "strike_crossings": int(np.count_nonzero(crossings)),
            "day19_clipped_low": int(np.count_nonzero(scaled[ids] < -6)),
            "day19_clipped_high": int(np.count_nonzero(scaled[ids] > 6)),
            "means": means,
        }
    return summary


def summarise():
    config = read_json(DAILY_HEDGE / "config.json")
    selection = read_json(DAILY_HEDGE / "freeze.json")["selection"]
    fit = selection["fees"]["fee"]
    test_seed = read_json(RESULTS / "test_stream.json")["test_seed"]
    validation = market.simulate(config["validation_n"], config["validation_seed"])
    test = market.simulate(config["test_n"], test_seed)
    with np.load(RESULTS / "development" / "weights.npz") as weights:
        features = inventory_response(validation, selection, weights)
        neural = policy.holdings(test, weights[fit["weight_key"]], selection["primary_width"])

    return {
        "feature_response": features,
        "tail_errors": tail_errors(test, neural),
        "trade_counts": {
            "neural": trade_counts(neural),
            "band": trade_counts(market.band(test, fit["band_width"])),
        },
    }


def check_summary(actual, expected, field="summary"):
    """Compare each count and label exactly and allow rounding in floating-point fields."""
    if isinstance(expected, dict) and expected.keys() == actual.keys():
        for key in expected:
            check_summary(actual[key], expected[key], f"{field}.{key}")
    elif isinstance(expected, list) and len(expected) == len(actual):
        for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            check_summary(value, reference, f"{field}[{index}]")
    elif isinstance(expected, float) and isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        return
    elif actual != expected:
        raise ValueError(f"{field} differs from the saved value: {actual} vs {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the saved summary")
    args = parser.parse_args()
    summary = summarise()
    if args.check:
        check_summary(summary, read_json(SUMMARY))
        print("Inventory responses, exact holds and tail losses match the saved values.")
    else:
        SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {SUMMARY.name}")
