"""Replay the numerical studies against their published results."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"


def run(label, cwd, *args):
    print(label, flush=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    result = subprocess.run([sys.executable, *args], cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        sys.stderr.write(result.stdout)
        result.check_returncode()


def stage_models(work):
    """Restore the relative paths recorded in the three model and seed records."""
    folders = {"experiment": "daily_hedge", "replication": "independent_sample", "followup": "inventory"}
    staged = {}
    for original, current in folders.items():
        destination = work / original
        shutil.copytree(STUDIES / current, destination, ignore=shutil.ignore_patterns("__pycache__"))
        if current != "daily_hedge":
            (destination / "frozen_evaluation.py").rename(destination / "run.py")
        staged[current] = destination
    return staged


def compare_arrays(actual, expected):
    with np.load(actual, allow_pickle=False) as a, np.load(expected, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Different arrays in {actual.name}")
        for key in a.files:
            np.testing.assert_allclose(a[key], b[key], rtol=1e-10, atol=1e-10,
                                       err_msg=f"{actual.name}: {key}")


def compare_record(actual, expected, field):
    """Allow round-off in computed statistics while checking the record structure."""
    if isinstance(expected, dict):
        np.testing.assert_equal(set(actual), set(expected), err_msg=field)
        for key, value in expected.items():
            compare_record(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        for idx, (left, right) in enumerate(zip(actual, expected, strict=True)):
            compare_record(left, right, f"{field}[{idx}]")
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, err_msg=field)
    elif actual != expected:
        raise ValueError(f"{field}: {actual!r} differs from {expected!r}")


def compare_json(actual, expected):
    compare_record(json.loads(actual.read_text()), json.loads(expected.read_text()), actual.name)


def validation_rows(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.pop("elapsed_seconds", None)
        for key, value in row.items():
            try:
                row[key] = json.loads(value)  # Compare numbers at their recorded precision.
            except json.JSONDecodeError:
                pass  # Labels and optimiser status messages are compared as text.
    return rows


def refit_models(staged, refit):
    experiment = staged["daily_hedge"]
    run("Refitting the seven main neural policies", experiment, "train.py", "--output", str(refit))
    development = experiment / "results" / "development"
    compare_json(refit / "selection.json", development / "selection.json")
    for filename in ("fit_results.csv", "benchmark_validation.csv"):
        compare_record(validation_rows(refit / filename), validation_rows(development / filename), filename)
    for filename in ("weights.npz", "checkpoints.npz"):
        compare_arrays(refit / filename, development / filename)
    run("Refitting the six price-and-time policies and selecting the delta multiplier",
        staged["inventory"], "run.py", "refit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="also repeat training and validation")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="hedge-study-") as temporary:
        work = Path(temporary)
        staged = stage_models(work)
        experiment = staged["daily_hedge"]
        run("Testing market accounting and policy gradients", experiment,
            "-m", "unittest", "discover", "-p", "test_*.py")
        run("Reconstructing the published path records and paired bootstrap", experiment, "audit.py")
        run("Replaying the primary test sample", experiment, "evaluate.py", "--replay")
        regenerated = experiment / "results"
        published = STUDIES / "daily_hedge" / "results"
        compare_arrays(regenerated / "visuals.npz", published / "visuals.npz")
        np.testing.assert_allclose(np.load(regenerated / "bootstrap_es.npy"),
                                   np.load(published / "bootstrap_es.npy"), rtol=1e-10, atol=1e-10)
        run("Recomputing the validation market statistics", experiment, "eda.py")
        compare_json(regenerated / "eda.json", published / "eda.json")
        run("Replaying the second independent market sample", staged["independent_sample"], "run.py", "--check")
        run("Checking the inventory ablation gradient", staged["inventory"], "run.py", "gradient")
        run("Replaying the five-policy inventory comparison", staged["inventory"], "run.py", "check")
        if args.refit:
            refit_models(staged, work / "refit")

    run("Checking the policy behaviour and worst-loss paths", ROOT,
        "-m", "analysis.policy_behaviour", "--check")
    run("Replaying the 30-day trade-timing comparison", STUDIES / "trade_timing", "replay.py")
    print("All numerical checks passed.")


if __name__ == "__main__":
    main()
