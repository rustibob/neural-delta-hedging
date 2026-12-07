"""Development-only fit and validation selection. Run python train.py --help."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

# Set these before importing the numerical libraries in this entry point.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import minimize

if __package__:
    from . import market, policy
else:
    import market
    import policy


WIDTHS = (8, 16)
SPACINGS = (1, 2, 5)
BANDS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25)
OPTIONS = dict(maxiter=100, maxfun=1200, maxls=30, ftol=1e-11, gtol=1e-6)
PRIMARY = 0


def write_csv(path, rows):
    with path.open("w", newline="") as writer_file:
        writer = csv.DictWriter(writer_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fit(train, validation, checkpoint_paths, width, seed, init_index, level, cost,
        checkpoints):
    """Train one bounded full-batch fit and save snapshots of accepted steps."""
    start = time.perf_counter()
    key = f"{level}_w{width}_i{init_index}"
    initial = policy.initialize(width, seed)
    accepted_theta = initial.copy()
    history = []
    labels = []

    def save_checkpoint(label, iteration, theta):
        h = checkpoint_paths.forward(theta, width)
        checkpoints[f"{key}_{label}_loss"] = checkpoint_paths.losses(h, cost)
        checkpoints[f"{key}_{label}_theta"] = theta.copy()
        checkpoints[f"{key}_{label}_iteration"] = np.int64(iteration)
        labels.append(label)

    def objective(theta):
        value, gradient = train.value_gradient(theta, width, cost)
        if not history:
            history.append(value)
        return value, gradient

    def callback(intermediate_result):
        nonlocal accepted_theta
        if not (np.isfinite(intermediate_result.fun) and
                np.isfinite(intermediate_result.x).all()):
            raise FloatingPointError(f"Nonfinite accepted point in {key}")
        accepted_theta = intermediate_result.x.copy()
        history.append(float(intermediate_result.fun))
        iteration = len(history) - 1
        if iteration in (1, 10, 30):
            save_checkpoint(f"iter{iteration}", iteration, accepted_theta)

    save_checkpoint("init", 0, initial)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(-8.0, 8.0)] * len(initial), options=OPTIONS,
                      callback=callback)
    # A failed line search can leave its rejected trial in result.fun. The
    # callback's last accepted parameter vector is the prespecified estimator.
    final = accepted_theta
    iterations = len(history) - 1
    save_checkpoint("final", iterations, final)
    checkpoints[f"{key}_accepted_train_es"] = np.asarray(history)
    value, gradient = train.value_gradient(final, width, cost)
    validation_es = policy.es95(validation.losses(validation.forward(final, width), cost))
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise FloatingPointError(f"No finite final evaluation for {key}")
    row = dict(fee_level=level, cost=cost, width=width, init_index=init_index,
               init_seed=int(seed), weight_key=key, initial_train_es=history[0],
               train_es=value, validation_es=validation_es,
               grad_inf_norm=float(np.max(np.abs(gradient))),
               status=int(result.status), success=bool(result.success),
               message=str(result.message), iterations=iterations,
               function_evaluations=int(result.nfev),
               elapsed_seconds=time.perf_counter()-start, checkpoints="|".join(labels))
    print(json.dumps(row), flush=True)
    return row, final


def benchmark_validation(spots, level, cost):
    rows = []
    selected = {}
    for name, grid, generate in (("schedule", SPACINGS, market.schedule),
                                  ("band", BANDS, market.band)):
        scores = []
        for candidate in grid:
            ledger = market.account(spots, generate(spots, candidate), cost)
            scores.append(dict(fee_level=level, cost=cost, policy=name, candidate=candidate,
                               validation_es=policy.es95(ledger["loss"]),
                               validation_mean_loss=float(ledger["loss"].mean()),
                               validation_mean_fees=float(ledger["fees"].mean()),
                               validation_mean_turnover=float(ledger["turnover"].mean())))
        winner = min(scores, key=lambda row: (row["validation_es"], row["candidate"]))
        for row in scores:
            row["selected"] = row is winner
        rows.extend(scores)
        selected["schedule_spacing" if name == "schedule" else "band_width"] = winner["candidate"]
    return rows, selected


def run(config, output):
    """Use only development streams and save the material needed for a freeze."""
    if config["train_n"] != 8000 or config["validation_n"] != 8000:
        raise ValueError("The locked design requires 8000 training and 8000 validation paths.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_spots = market.simulate(config["train_n"], config["train_seed"])
    val_spots = market.simulate(config["validation_n"], config["validation_seed"])
    train = policy.EpisodeBatch(train_spots)
    validation = policy.EpisodeBatch(val_spots)
    val_ids = np.arange(1024)
    checkpoint_paths = policy.EpisodeBatch(val_spots[val_ids])
    checkpoints = dict(validation_ids=val_ids)
    weights = {}
    fits = []
    benchmark_rows = []
    width_medians = {}

    def train_one(width, init_index, level, cost):
        seed = initialization_seed(config["init_seeds"], width, init_index)
        row, theta = fit(train, validation, checkpoint_paths, width, seed, init_index,
                         level, cost, checkpoints)
        weights[row["weight_key"]] = theta
        fits.append(row)
        return row

    for width in WIDTHS:
        scores = [train_one(width, i, "fee", market.COST)["validation_es"] for i in range(3)]
        width_medians[width] = float(np.median(scores))
    chosen = min(WIDTHS, key=lambda width: (width_medians[width], width))
    train_one(chosen, PRIMARY, "zero", 0.0)
    largest_move = np.max(np.abs(np.diff(np.log(val_spots), axis=1)), axis=1)
    selection = dict(primary_width=chosen, primary_init_index=PRIMARY,
                     subgroup_cutoff=float(np.quantile(largest_move, 0.90, method="linear")),
                     subgroup_quantile=0.90, width_medians=width_medians, fees={})
    for level, cost in (("fee", market.COST), ("zero", 0.0)):
        rows, selected = benchmark_validation(val_spots, level, cost)
        benchmark_rows.extend(rows)
        selection["fees"][level] = dict(cost=cost, weight_key=f"{level}_w{chosen}_i{PRIMARY}",
                                         **selected)
    write_csv(output / "fit_results.csv", fits)
    write_csv(output / "benchmark_validation.csv", benchmark_rows)
    np.savez_compressed(output / "weights.npz", **weights)
    np.savez_compressed(output / "checkpoints.npz", **checkpoints)
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2), flush=True)
    return selection


def initialization_seed(seeds, width, index):
    """Independent, reproducible width/initialisation streams; control reuses its seed."""
    child = np.random.SeedSequence([int(seeds[index]), width])
    return int(child.generate_state(1, dtype=np.uint64)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", help="development settings JSON")
    parser.add_argument("--output", default="results/development")
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text()), args.output)
