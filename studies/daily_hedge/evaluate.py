"""Lock the numerical study, then release a fresh held-out stream exactly once."""
import argparse
import csv
import gzip
import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import market
import policy

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEV = RESULTS / "development"
FREEZE_FILES = ["Protocol.md", "config.json", "market.py", "policy.py", "train.py",
                "test_market.py", "test_policy.py", "evaluate.py",
                "results/development/selection.json", "results/development/weights.npz",
                "results/development/checkpoints.npz", "results/development/benchmark_validation.csv",
                "results/development/fit_results.csv"]
NAMES = ("neural", "schedule", "band")


def load_json(path):
    return json.loads(path.read_text())


def new_json(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    selection = load_json(DEV / "selection.json")
    assert set(selection["fees"]) == {"fee", "zero"}
    with np.load(DEV / "weights.npz") as w:
        for entry in selection["fees"].values():
            assert np.isfinite(w[entry["weight_key"]]).all()
    manifest = dict(recorded_utc=now(), estimand="own-tail ES(neural) - own-tail ES(comparator)",
                    test_seed_at_freeze=None, selection=selection,
                    sha256={p: digest(ROOT / p) for p in FREEZE_FILES})
    new_json(ROOT / "freeze.json", manifest)


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregates(book, mask):
    return dict(gross=float(book["gross"][mask].mean()), fees=float(book["fees"][mask].mean()),
                mean_loss=float(book["loss"][mask].mean()), turnover=float(book["turnover"][mask].mean()))


def evaluate(first):
    manifest = load_json(ROOT / "freeze.json")
    for name, expected in manifest["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    receipt_path = RESULTS / "test_stream.json"
    freeze_hash = digest(ROOT / "freeze.json")
    if first:
        new_json(receipt_path, dict(freeze_sha256=freeze_hash, issued_utc=now(),
                                   test_seed=secrets.randbits(128)))
    receipt = load_json(receipt_path)
    if receipt["freeze_sha256"] != freeze_hash:
        raise ValueError("Test stream belongs to a different freeze")
    cfg = load_json(ROOT / "config.json")
    settings = manifest["selection"]
    n = cfg["test_n"]
    spots = market.simulate(n, receipt["test_seed"])
    validation = market.simulate(cfg["validation_n"], cfg["validation_seed"])
    move = np.max(np.abs(np.diff(np.log(spots), axis=1)), axis=1)
    large = move > settings["subgroup_cutoff"]
    summaries, groups, contrasts, overlaps = [], [], [], []
    vis = {"validation_spots": validation, "path_spots": spots[:4]}
    blocks = []
    k = n // 20
    with np.load(DEV / "weights.npz") as weights, np.load(DEV / "checkpoints.npz") as checkpoints, \
         gzip.open(RESULTS / "path_records.csv.gz", "wt", newline="") as records:
        writer = csv.writer(records)
        writer.writerow(["path_id","fee","policy","loss","gross","fees","turnover","max_move"])
        for level, setting in settings["fees"].items():
            c, key = setting["cost"], setting["weight_key"]
            holdings = [policy.holdings(spots, weights[key], settings["primary_width"]),
                        market.schedule(spots, setting["schedule_spacing"]),
                        market.band(spots, setting["band_width"])]
            books = [market.account(spots, h, c) for h in holdings]
            losses = np.array([b["loss"] for b in books])
            blocks.append(losses)
            tail_ids = [np.argsort(l, kind="stable")[-k:] for l in losses]
            for name, h, book, ids in zip(NAMES, holdings, books, tail_ids):
                ledger_loss = market.cash_ledger(spots, h, c)["loss"]
                np.testing.assert_allclose(book["loss"], ledger_loss, rtol=0, atol=2e-12)
                common = aggregates(book, slice(None))
                summaries.append(dict(fee=c, policy=name, es=float(book["loss"][ids].mean()),
                                    var=float(np.quantile(book["loss"],.95)), **common))
                for group, mask in (("large",large), ("other",~large), ("schedule_tail",tail_ids[1])):
                    sample = book["loss"][mask]
                    groups.append(dict(fee=c, group=group, policy=name, n=len(sample),
                                       **aggregates(book,mask)))
                overlaps.append(dict(fee=c,policy=name,own_tail_n=len(ids),
                                     overlap_schedule=int(len(np.intersect1d(ids,tail_ids[1]))),
                                     large_in_own_tail=int(large[ids].sum())))
                writer.writerows(zip(range(n), [c]*n, [name]*n, book["loss"], book["gross"],
                                     book["fees"], book["turnover"], move))
            if level == "fee":
                labs = ["init","iter1","iter10","iter30","final"]
                labs = [l for l in labs if f"{key}_{l}_loss" in checkpoints]
                subset = validation[checkpoints["validation_ids"]]
                ref = [market.schedule(subset,setting["schedule_spacing"]),market.band(subset,setting["band_width"])]
                vis.update(path_holdings=np.array([h[:4] for h in holdings]), test_losses=losses,
                           checkpoint_losses=np.array([checkpoints[f"{key}_{l}_loss"] for l in labs]),
                           checkpoint_steps=np.array([checkpoints[f"{key}_{l}_iteration"] for l in labs]),
                           validation_reference_losses=np.array([market.account(subset,h,c)["loss"] for h in ref]))
    # Every draw reuses full path IDs for all six models. Partition independently by row.
    boot_rng = np.random.default_rng(cfg["bootstrap_seed"])
    stacked = np.concatenate(blocks)
    boot = np.empty((cfg["bootstrap_n"], len(stacked)))
    for b in range(cfg["bootstrap_n"]):
        draw = boot_rng.integers(0,n,size=n)
        sample = stacked[:,draw]
        boot[b] = np.partition(sample,n-k,axis=1)[:,-k:].mean(axis=1)
    for fi, setting in enumerate(settings["fees"].values()):
        start = fi*len(NAMES)
        for j, comparator in enumerate(NAMES[1:],1):
            series = boot[:,start] - boot[:,start+j]
            lo, hi = np.quantile(series,[.025,.975])
            contrasts.append(dict(fee=setting["cost"], comparator=comparator,
                                  difference=summaries[start]["es"]-summaries[start+j]["es"], lo=lo, hi=hi))
    for name, rows in (("summary",summaries),("groups",groups),("contrasts",contrasts),("tail_overlap",overlaps)):
        write_table(RESULTS / f"{name}.csv", rows)
    np.savez_compressed(RESULTS / "visuals.npz", **vis)
    np.save(RESULTS / "bootstrap_es.npy", boot)
    print(json.dumps(contrasts,indent=2))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    mode = arg.add_mutually_exclusive_group(required=True)
    for flag in ("freeze","first","replay"):
        mode.add_argument("--"+flag,action="store_true")
    args = arg.parse_args()
    if args.freeze:
        freeze()
    else:
        evaluate(args.first)
