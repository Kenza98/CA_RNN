"""
Merge the per-run results of src/train/exp2_multiseed.py into one JSON of per-seed
test errors, ready for a Mann-Whitney U test between models.

Reads results/exp2_multiseed/<data-tag>/*.json and writes
results/exp2_multiseed_<data-tag>.json:

{
  "data_tag": "3y_tau6",
  "seeds": [0, ..., 19],
  "results": {
    "<dataset>": {
      "<model>": {
        "hyperparams": {...}, "n_params": ..., "seeds": [...],
        "test_mse": [...], "test_rmse": [...], "test_mae": [...],   # one value per seed, in seed order
        "test_mse_trimmed": [...], ...                              # same, without the 5% worst predictions
        "val_mse": [...], "train_seconds": [...]
      }, ...
    }, ...
  },
  "persistence_test": {"<dataset>": {"mse": ..., "rmse": ..., "mae": ...}},
  "neighbour_average_test": {"mse": ..., "rmse": ..., "mae": ...},   # same samples for both framings
  "missing": ["<model>_<dataset>_seed<NN>", ...]
}

Usage:
    python -m src.tests.exp2_collect_seeds --seeds 3 5 7 11 13 17 19 23 29 31 41 43 47 53 61 71 73 79 83 89
    python -m src.tests.exp2_collect_seeds --seeds 2 3 5 7 --data-tag 3y_tau6
"""

import argparse
import json
from pathlib import Path

import torch

from src.utils.error_summary import summarise

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS = ["ffnn", "rnn", "lstm", "gru"]
DATASETS = ["nca", "nn"]
NEIGHBOURS = [i for i in range(9) if i != 4]  # 3x3 neighbourhood, row-major, centre at 4


def neighbour_average_errors(data_tag):
    """Neighbour-average baseline on the test set: tomorrow's value of a cell is the mean of
    its 8 neighbours today (as get_baseline in src/utils/evaluate.py). Computed from the
    nca file, the only one holding the neighbours; both framings predict the same samples.
    The data files hold raw degC (normalisation happens when a script loads them), so the
    errors are already in degC."""
    test = torch.load(DATA_DIR / f"{data_tag}_nca_test.pt", map_location="cpu", weights_only=False)
    X, Y = test["X"], test["Y"]
    return summarise((X[:, -1, NEIGHBOURS].mean(dim=1) - Y.squeeze(-1)).abs())

parser = argparse.ArgumentParser()
parser.add_argument("--data-tag", default="3y_tau6")
parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Seeds expected, e.g. the first 20 regular primes")
args = parser.parse_args()

runs_dir = PROJECT_ROOT / "results" / "exp2_multiseed" / args.data_tag
seeds = sorted(set(args.seeds))
out = {"data_tag": args.data_tag, "seeds": seeds, "results": {}, "persistence_test": {}, "missing": []}

for dataset in DATASETS:
    for model in MODELS:
        runs = []
        for seed in seeds:
            f = runs_dir / f"{model}_{dataset}_seed{seed:02d}.json"
            if f.exists():
                runs.append(json.loads(f.read_text()))
            else:
                out["missing"].append(f.stem)
        if not runs:
            continue
        settings = {json.dumps(r["hyperparams"], sort_keys=True) for r in runs}
        if len(settings) > 1:
            raise SystemExit(f"{model}/{dataset}: runs were trained with different hyperparameters: {settings}")
        out["results"].setdefault(dataset, {})[model] = {
            "hyperparams": runs[0]["hyperparams"],
            "hyperparams_origin": runs[0]["hyperparams_origin"],
            "n_params": runs[0]["n_params"],
            "seeds": [r["seed"] for r in runs],
            "test_mse": [r["test"]["mse"] for r in runs],
            "test_rmse": [r["test"]["rmse"] for r in runs],
            "test_mae": [r["test"]["mae"] for r in runs],
            # without the 5% worst individual predictions
            "test_mse_trimmed": [r["test"]["trimmed"]["mse"] for r in runs],
            "test_rmse_trimmed": [r["test"]["trimmed"]["rmse"] for r in runs],
            "test_mae_trimmed": [r["test"]["trimmed"]["mae"] for r in runs],
            "test_abs_err_quantiles": [r["test"]["abs_err_quantiles"] for r in runs],
            "val_mse": [r["val"]["mse"] for r in runs],
            "train_seconds": [r["train_seconds"] for r in runs],
        }
        out["persistence_test"][dataset] = runs[0]["persistence_test"]

out["neighbour_average_test"] = neighbour_average_errors(args.data_tag)

out_file = PROJECT_ROOT / "results" / f"exp2_multiseed_{args.data_tag}.json"
with open(out_file, "w") as f:
    json.dump(out, f, indent=2)

for dataset, models in out["results"].items():
    print(f"\n{dataset}  (persistence RMSE {out['persistence_test'][dataset]['rmse']:.4f} °C, "
          f"neighbour average RMSE {out['neighbour_average_test']['rmse']:.4f} °C)")
    for model, r in models.items():
        rmse = r["test_rmse"]
        mean = sum(rmse) / len(rmse)
        print(f"  {model:<5} {len(rmse):>2} seeds | RMSE mean {mean:.4f} °C, min {min(rmse):.4f}, "
              f"max {max(rmse):.4f} | {r['n_params']} params")
if out["missing"]:
    print(f"\n{len(out['missing'])} runs missing, e.g. {out['missing'][:5]}")
print(f"\nSaved {out_file}")
