"""Evaluate the original frozen policies on one newly issued price tape."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent / "experiment"
sys.path.insert(0, str(EXPERIMENT))
import market
import policy


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def write_new(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_design():
    plan = load(HERE / "plan.json")
    freeze = load(EXPERIMENT / "freeze.json")
    if checksum(EXPERIMENT / "freeze.json") != plan["model_source_sha256"]:
        raise ValueError("New path replication refers to another model freeze")
    for path, sha in freeze["sha256"].items():
        if checksum(EXPERIMENT / path) != sha:
            raise ValueError(f"Frozen input differs: {path}")
    return plan, freeze["selection"]


def issue():
    plan, _ = verify_design()
    cfg = load(EXPERIMENT / "config.json")
    used = {cfg["train_seed"], cfg["validation_seed"], cfg["bootstrap_seed"],
            load(EXPERIMENT / "results/test_stream.json")["test_seed"], *cfg["init_seeds"]}
    def unused_seed():
        while True:
            seed = secrets.randbits(128)
            if seed not in used:
                used.add(seed)
                return seed
    record = dict(issued_utc=datetime.now(timezone.utc).isoformat(),
                  plan_sha256=checksum(HERE / "plan.json"), script_sha256=checksum(Path(__file__)),
                  freeze_sha256=plan["model_source_sha256"], price_seed=unused_seed(),
                  bootstrap_seed=unused_seed())
    write_new(HERE / "receipt.json", record)


def score():
    plan, selected = verify_design()
    receipt = load(HERE / "receipt.json")
    if (receipt["plan_sha256"] != checksum(HERE / "plan.json")
            or receipt["script_sha256"] != checksum(Path(__file__))
            or receipt["freeze_sha256"] != plan["model_source_sha256"]):
        raise ValueError("The plan, script or model freeze differs from the seed receipt")
    n = plan["n"]
    k = int(n * plan["tail_fraction"])
    s = market.simulate(n, receipt["price_seed"])
    setting = selected["fees"]["fee"]
    assert setting["cost"] == plan["market_fee"]
    with np.load(EXPERIMENT / "results/development/weights.npz") as f:
        held = [policy.holdings(s, f[setting["weight_key"]], selected["primary_width"]),
                market.schedule(s, setting["schedule_spacing"]), market.band(s, setting["band_width"])]
    losses, levels = [], {}
    for name, action in zip(plan["policies"], held, strict=True):
        account = market.account(s, action, setting["cost"])
        loss = account["loss"]
        np.testing.assert_allclose(loss, market.cash_ledger(s, action, setting["cost"])["loss"],
                                   rtol=0, atol=2e-12)
        losses.append(loss)
        levels[name] = dict(es=float(np.partition(loss, n-k)[-k:].mean()),
                            mean_loss=float(loss.mean()), mean_fees=float(account["fees"].mean()),
                            mean_turnover=float(account["turnover"].mean()))
    stacked = np.stack(losses)
    rng = np.random.default_rng(receipt["bootstrap_seed"])
    differences = np.empty((plan["n_bootstrap"], 2))
    for b in range(len(differences)):
        indices = rng.integers(n, size=n)
        tail_means = np.partition(stacked[:, indices], n-k, axis=1)[:, -k:].mean(axis=1)
        differences[b] = tail_means[0] - tail_means[1:]
    bounds = np.quantile(differences, plan["percentiles"], axis=0)
    contrasts = {}
    for i, name in enumerate(plan["policies"][1:]):
        contrasts[name] = dict(difference=levels["neural"]["es"]-levels[name]["es"],
                               lo=float(bounds[0, i]), hi=float(bounds[1, i]))
    return dict(n=n, tail_paths=k, bootstrap_reps=len(differences), fee=setting["cost"],
                receipt_sha256=checksum(HERE / "receipt.json"), levels=levels, contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("issue", "first", "check"):
        group.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.issue:
        issue()
        return
    record = score()
    if args.first:
        write_new(HERE / "results.json", record)
    else:
        expected = load(HERE / "results.json")
        if record["receipt_sha256"] != expected["receipt_sha256"] or record["n"] != expected["n"]:
            raise ValueError("Different replication receipt or path count")
        for group in ("levels", "contrasts"):
            for name, metrics in record[group].items():
                for key, value in metrics.items():
                    np.testing.assert_allclose(value, expected[group][name][key], atol=1e-12, rtol=0)
    print(json.dumps(record["contrasts"], indent=2))


if __name__ == "__main__":
    main()
