"""Fit the matched controls and reproduce the third held-out comparison."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "experiment"
sys.path.insert(0, str(EXP))
import train  # sets single-thread numerical-library settings before importing NumPy
import market
import policy
import numpy as np
from scipy.special import ndtr

MULTIPLIERS = (1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3)
N = 20_000
B = 2_000
CONTROLS = ("price_time", "scaled_delta")


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_original():
    freeze = load(EXP / "freeze.json")
    for name, digest in freeze["sha256"].items():
        if checksum(EXP / name) != digest:
            raise ValueError(f"Original frozen input differs: {name}")
    return freeze["selection"]


def price_time_weights(theta, width):
    """Remove the entire hidden-layer connection from the previous holding."""
    masked = theta.copy()
    policy.unpack(masked, width)[2].fill(0.0)
    return masked


class PriceTimeBatch(policy.EpisodeBatch):
    def forward(self, theta, width):
        return super().forward(price_time_weights(theta, width), width)

    def value_gradient(self, theta, width, cost):
        # Zero connections also zero the adjoint carried from tomorrow's action.
        value, grad = super().value_gradient(price_time_weights(theta, width), width, cost)
        return value, price_time_weights(grad, width)


def scaled_delta(spots, multiplier):
    vol = multiplier * market.SIGMA * np.sqrt(market.DT * np.arange(market.DAYS, 0, -1))
    return ndtr(np.log(spots[:, :-1] / market.K) / vol + vol / 2)


def develop(out):
    verify_original()
    cfg = load(EXP / "config.json")
    training = PriceTimeBatch(market.simulate(cfg["train_n"], cfg["train_seed"]))
    prices = market.simulate(cfg["validation_n"], cfg["validation_seed"])
    validation = PriceTimeBatch(prices)
    checkpoints = PriceTimeBatch(prices[:1024])
    rows, weights, medians = [], {}, {}
    for width in train.WIDTHS:
        scores = []
        for idx in range(3):
            seed = train.initialization_seed(cfg["init_seeds"], width, idx)
            fit, theta = train.fit(training, validation, checkpoints, width, seed, idx,
                                   "fee", market.COST, {})
            theta = price_time_weights(theta, width)
            scores.append(fit["validation_es"])
            weights[fit["weight_key"]] = theta
            keys = ("weight_key", "width", "init_index", "init_seed", "train_es",
                    "validation_es", "iterations", "function_evaluations", "status")
            rows.append({k: fit[k] for k in keys})
        medians[width] = float(np.median(scores))

    chosen = min(train.WIDTHS, key=lambda w: (medians[w], w))
    grid = [{"multiplier": m, "validation_es": policy.es95(
        market.account(prices, scaled_delta(prices, m))["loss"])} for m in MULTIPLIERS]
    best = min(grid, key=lambda r: (r["validation_es"], r["multiplier"]))
    out.mkdir(exist_ok=True)
    write(out / "validation.json", {"fits": rows, "scaled_delta": grid})
    write(out / "selection.json", {"width": chosen, "initialisation": 0,
                                   "width_medians": medians,
                                   "volatility_multiplier": best["multiplier"]})
    np.savez(out / "weights.npz", **weights)


def freeze_controls():
    verify_original()
    required = ["followup/Protocol.md", "followup/run.py", "followup/selection.json",
                "followup/validation.json", "followup/weights.npz", "experiment/freeze.json"]
    write(HERE / "freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
                                 "sha256": {name: checksum(ROOT / name) for name in required}})


def verify_freeze():
    verify_original()
    for name, digest in load(HERE / "freeze.json")["sha256"].items():
        if checksum(ROOT / name) != digest:
            raise ValueError(f"Follow-up frozen input differs: {name}")


def issue():
    verify_freeze()
    cfg = load(EXP / "config.json")
    prior = load(ROOT / "replication/receipt.json")
    reserved = {cfg["train_seed"], cfg["validation_seed"], cfg["bootstrap_seed"],
                prior["price_seed"], prior["bootstrap_seed"], *cfg["init_seeds"],
                load(EXP / "results/test_stream.json")["test_seed"]}
    issued = {}
    for key in ("price_seed", "bootstrap_seed"):
        seed = secrets.randbits(128)
        while seed in reserved:
            seed = secrets.randbits(128)
        reserved.add(seed)
        issued[key] = seed
    write(HERE / "receipt.json", {"issued_utc": datetime.now(timezone.utc).isoformat(),
                                  "freeze_sha256": checksum(HERE / "freeze.json"), **issued})


def score():
    verify_freeze()
    receipt = load(HERE / "receipt.json")
    if receipt["freeze_sha256"] != checksum(HERE / "freeze.json"):
        raise ValueError("Third sample belongs to a different freeze")
    selected = load(HERE / "selection.json")
    original = load(EXP / "freeze.json")["selection"]
    fee = original["fees"]["fee"]
    spots = market.simulate(N, receipt["price_seed"])
    w = selected["width"]
    with np.load(HERE / "weights.npz") as weights:
        ablated = policy.holdings(spots, weights[f"fee_w{w}_i0"], w)
    with np.load(EXP / "results/development/weights.npz") as weights:
        full = policy.holdings(spots, weights[fee["weight_key"]], original["primary_width"])
    actions = {"neural": full, "price_time": ablated,
               "scaled_delta": scaled_delta(spots, selected["volatility_multiplier"]),
               "daily_delta": market.schedule(spots, fee["schedule_spacing"]),
               "band": market.band(spots, fee["band_width"])}
    levels, losses = {}, {}
    k = N // 20
    for name, h in actions.items():
        account = market.account(spots, h, fee["cost"])
        loss = account["loss"]
        np.testing.assert_allclose(loss, market.cash_ledger(spots, h, fee["cost"])["loss"],
                                   rtol=0, atol=2e-12)
        losses[name] = loss
        levels[name] = dict(es=policy.es95(loss), mean_loss=float(loss.mean()),
                            mean_fees=float(account["fees"].mean()),
                            mean_turnover=float(account["turnover"].mean()))
    data = np.stack([losses[name] for name in ("neural", *CONTROLS)])
    rng = np.random.default_rng(receipt["bootstrap_seed"])
    differences = np.empty((B, len(CONTROLS)))
    for b in range(B):
        draw = rng.integers(N, size=N)
        tails = np.partition(data[:, draw], N-k, axis=1)[:, -k:].mean(axis=1)
        differences[b] = tails[0] - tails[1:]
    lo, hi = np.quantile(differences, [.025, .975], axis=0)
    contrasts, fractions = {}, {}
    daily, neural = levels["daily_delta"]["es"], levels["neural"]["es"]
    for j, name in enumerate(CONTROLS):
        es = levels[name]["es"]
        contrasts[name] = dict(difference=neural-es, lo=float(lo[j]), hi=float(hi[j]))
        fractions[name] = (daily-es)/(daily-neural) if daily != neural else None
    return dict(n=N, tail_paths=k, bootstrap_reps=B, fee=fee["cost"], levels=levels,
                contrasts=contrasts, fractions_of_daily_gain=fractions,
                receipt_sha256=checksum(HERE / "receipt.json"))


def check_control():
    # On development-only synthetic episodes check the full derivative, including
    # zero masked coordinates, and the analytical two-input response independently.
    spots = market.simulate(213, 874903)
    batch = PriceTimeBatch(spots)
    width = 5
    theta = policy.initialize(width, 23423)
    masked = price_time_weights(theta, width)
    independent = policy.EpisodeBatch(spots)
    def objective(v):
        h = independent.forward(price_time_weights(v, width), width)
        return policy.es95(market.cash_ledger(spots, h.T)["loss"])
    value, gradient = batch.value_gradient(theta, width, market.COST)
    np.testing.assert_allclose(value, objective(theta), atol=1e-12, rtol=0)
    identity = np.eye(len(theta)) * 1e-6
    fd = [(objective(theta+d)-objective(theta-d))/(2e-6) for d in identity]
    np.testing.assert_allclose(gradient, fd, atol=1e-7, rtol=1e-6)
    x, tau = market.features(spots)
    wx, wt, _, bias, output, bias_out = policy.unpack(masked, width)
    from scipy.special import expit
    direct = expit(np.tanh(x[:, :, None]*wx + tau[:, :, None]*wt + bias) @ output + bias_out)
    np.testing.assert_allclose(batch.forward(theta, width).T, direct, rtol=1e-13, atol=1e-13)


def check_refit():
    verify_freeze()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        develop(out)
        actual, expected = load(out / "selection.json"), load(HERE / "selection.json")
        for key in ("width", "initialisation", "volatility_multiplier"):
            assert actual[key] == expected[key]
        a, b = load(out / "validation.json"), load(HERE / "validation.json")
        for x, y in zip(a["fits"], b["fits"], strict=True):
            assert x["weight_key"] == y["weight_key"]
            np.testing.assert_allclose([x["train_es"], x["validation_es"]],
                                       [y["train_es"], y["validation_es"]], rtol=0, atol=1e-5)
        for x,y in zip(a["scaled_delta"], b["scaled_delta"], strict=True):
            assert x["multiplier"] == y["multiplier"]
            np.testing.assert_allclose(x["validation_es"], y["validation_es"], atol=1e-12, rtol=0)


def check_score():
    actual, expected = score(), load(HERE / "results.json")
    for key in ("n", "tail_paths", "bootstrap_reps", "receipt_sha256", "fee"):
        assert actual[key] == expected[key]
    for group in ("levels", "contrasts"):
        assert actual[group].keys() == expected[group].keys()
        for name, row in actual[group].items():
            for k, v in row.items():
                np.testing.assert_allclose(v, expected[group][name][k], rtol=0, atol=1e-12)
    for name, value in actual["fractions_of_daily_gain"].items():
        np.testing.assert_allclose(value, expected["fractions_of_daily_gain"][name], atol=1e-12, rtol=0)
    print(json.dumps(actual["contrasts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("develop", "freeze", "issue", "evaluate", "check", "refit", "gradient"))
    step = parser.parse_args().step
    if step == "develop":
        check_control()
        develop(HERE)
    elif step == "freeze":
        freeze_controls()
    elif step == "issue":
        issue()
    elif step == "evaluate":
        write(HERE / "results.json", score())
    elif step == "refit":
        check_refit()
    elif step == "gradient":
        check_control()
    else:
        check_score()
