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
  "missing": ["<model>_<dataset>_seed<NN>", ...]
}

Usage:
    python -m src.tests.exp2_collect_seeds --seeds 3 5 7 11 13 17 19 23 29 31 41 43 47 53 61 71 73 79 83 89
    python -m src.tests.exp2_collect_seeds --seeds 2 3 5 7 --data-tag 3y_tau6
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS = ["ffnn", "rnn", "lstm", "gru"]
DATASETS = ["nca", "nn"]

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

out_file = PROJECT_ROOT / "results" / f"exp2_multiseed_{args.data_tag}.json"
with open(out_file, "w") as f:
    json.dump(out, f, indent=2)

for dataset, models in out["results"].items():
    print(f"\n{dataset}  (persistence RMSE {out['persistence_test'][dataset]['rmse']:.4f} °C)")
    for model, r in models.items():
        rmse = r["test_rmse"]
        mean = sum(rmse) / len(rmse)
        print(f"  {model:<5} {len(rmse):>2} seeds | RMSE mean {mean:.4f} °C, min {min(rmse):.4f}, "
              f"max {max(rmse):.4f} | {r['n_params']} params")
if out["missing"]:
    print(f"\n{len(out['missing'])} runs missing, e.g. {out['missing'][:5]}")
print(f"\nSaved {out_file}")
