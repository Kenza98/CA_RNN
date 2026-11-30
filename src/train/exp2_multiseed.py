"""
Experiment 2, multi-seed runs: train one model with its best Optuna hyperparameters
under one seed, then score it on the held-out test set.

One call = one (model, dataset, seed). Run it for every seed (20 by default, see
src/train/slurm/exp2_multiseed.slurm), then merge the per-run files with
src/tests/exp2_collect_seeds.py into one JSON of per-seed errors for the U test.

Hyperparameters: best trial of the model's Optuna study, read from optuna/<study>.db
  - ffnn: ffnn_<data-tag>_<dataset>  (exp2_ffnn.py: width, num_layers, batch_size, lr)
  - gru / lstm / rnn: <model>_<data-tag>_<dataset>  (exp1_*.py: hidden_dim, num_layers,
    batch_size; lr was fixed at 1e-4 in those searches)
Number of epochs: the one each search trained every trial for (ffnn 5, gru 5, lstm 5,
rnn 10), so the best setting is reproduced as it was scored. --num-epochs overrides it.
--hparams FILE replaces the Optuna lookup (see src/train/exp2_best_hparams.json):
    {"gru/nca": {"hidden_dim": 64, "num_layers": 1, "batch_size": 256, "lr": 1e-4, "num_epochs": 25}, ...}
An entry's "num_epochs" overrides the search's epoch count; "_note" is copied to the result.

The seed sets weight initialisation and batch order; data, hyperparameters and epochs
are the same for every seed. Errors are computed on the test split, in degC, on all
predictions and without the 5% worst ones (largest absolute errors).

Outputs (a run whose result file exists is skipped, unless --overwrite):
  results/exp2_multiseed/<data-tag>/<model>_<dataset>_seed<NN>.json
  models/exp2_multiseed/<data-tag>/<model>_<dataset>_seed<NN>.pt

Usage:
    python -m src.train.exp2_multiseed --model gru --dataset nca --seed 0
    python -m src.train.exp2_multiseed --model ffnn --dataset nn --seed 3 --no-use-gpu
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.models.ffnn import FeedForwardNN
from src.models.gru import GRU
from src.models.lstm import LSTM
from src.models.VanillaRNN import VanillaRNN
from src.tests.exp2_plots import plot_training_run
from src.utils.normalize import normalize
from src.utils.seed import set_seed
from src.utils.train_loop import train_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OPTUNA_DIR = PROJECT_ROOT / "optuna"

MODEL_CLASSES = {"ffnn": FeedForwardNN, "rnn": VanillaRNN, "lstm": LSTM, "gru": GRU}
# epochs per trial and fixed lr of each Optuna search (exp2_ffnn.py, exp1_{gru,lstm,rnn}.py)
SEARCH_EPOCHS = {"ffnn": 5, "gru": 5, "lstm": 5, "rnn": 10}
SEARCH_FIXED_LR = 1e-4
# index of the cell's own value in the feature axis (3x3 neighbourhood is row-major)
CENTRE_FEATURE = {"nca": 4, "nn": 0}

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=list(MODEL_CLASSES), required=True)
parser.add_argument("--dataset", choices=["nca", "nn"], required=True)
parser.add_argument("--seed", type=int, required=True, help="Training seed of this run")
parser.add_argument("--data-tag", default="3y_tau6", help="Data-file prefix, <data-tag>_<dataset>_<split>.pt")
parser.add_argument("--study-name", default=None,
                    help="Optuna study to take the best trial from (default <model>_<data-tag>_<dataset>)")
parser.add_argument("--hparams", type=Path, default=None,
                    help='JSON {"<model>/<dataset>": {...}} used instead of the Optuna study')
parser.add_argument("--num-epochs", type=int, default=None, help="Override the search's epoch count")
parser.add_argument("--use-gpu", action=argparse.BooleanOptionalAction, default=True,
                    help="Use GPU if CUDA available (--no-use-gpu to force CPU)")
parser.add_argument("--num-workers", type=int, default=4)
# hyperparameters given directly (all four), instead of --hparams or the Optuna study
parser.add_argument("--width", type=int, help="Hidden width (hidden_dim for the RNNs)")
parser.add_argument("--num-layers", type=int)
parser.add_argument("--batch-size", type=int)
parser.add_argument("--lr", type=float)
parser.add_argument("--overwrite", action="store_true", help="Rerun even if the result file exists")
args = parser.parse_args()

run_name = f"{args.model}_{args.dataset}_seed{args.seed:02d}"
results_dir = PROJECT_ROOT / "results" / "exp2_multiseed" / args.data_tag
models_dir = PROJECT_ROOT / "models" / "exp2_multiseed" / args.data_tag
result_file = results_dir / f"{run_name}.json"
if result_file.exists() and not args.overwrite:
    print(f"{result_file} exists, skipping (--overwrite to rerun)")
    raise SystemExit(0)
results_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if (args.use_gpu and torch.cuda.is_available()) else "cpu")
prefix = f"{args.data_tag}_{args.dataset}"


def best_hparams():
    """Best hyperparameters of this model/dataset, and where they come from."""
    if args.hparams:
        table = json.loads(args.hparams.read_text())
        key = f"{args.model}/{args.dataset}"
        if key not in table:
            raise SystemExit(f"No '{key}' entry in {args.hparams}")
        entry = dict(table[key])
        origin = {"source": str(args.hparams)}
        if "_note" in entry:
            origin["note"] = entry.pop("_note")
            print(f"Note on {key}: {origin['note']}", flush=True)
        return entry, origin
    study_name = args.study_name or f"{args.model}_{prefix}"
    db = OPTUNA_DIR / f"{study_name}.db"
    if not db.exists():
        raise SystemExit(f"No Optuna study at {db}: copy it here or pass --hparams")
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{db}")
    best = study.best_trial
    return dict(best.params), {"source": str(db), "study": study_name, "trial": best.number,
                               "val_mse": best.value}


if args.width is not None:
    hparams = {"width": args.width, "num_layers": args.num_layers, "batch_size": args.batch_size, "lr": args.lr}
    origin = {"source": "command line"}
else:
    hparams, origin = best_hparams()
width = hparams.get("width", hparams.get("hidden_dim"))
num_layers = hparams["num_layers"]
batch_size = hparams["batch_size"]
lr = hparams.get("lr", SEARCH_FIXED_LR)
# priority: --num-epochs, then "num_epochs" in the --hparams entry, then the search's epoch count
num_epochs = args.num_epochs or hparams.get("num_epochs") or SEARCH_EPOCHS[args.model]


def load_split(split):
    return torch.load(DATA_DIR / f"{prefix}_{split}.pt", map_location="cpu", weights_only=False)


# every split normalised with the training statistics
train_data = load_split("train")
mean, std = float(train_data["config"]["global_mean"]), float(train_data["config"]["global_std"])
X, Y = normalize(train_data["X"], train_data["Y"], mean, std)
del train_data
splits = {}
for split in ("val", "test"):
    d = load_split(split)
    splits[split] = normalize(d["X"], d["Y"], mean, std)
    del d
input_dim, seq_length = X.shape[-1], X.shape[1]

set_seed(args.seed)
extra = {"seq_length": seq_length} if args.model == "ffnn" else {}
model = MODEL_CLASSES[args.model](input_dim, width, 1, num_layers=num_layers, **extra)
model_type = model.__class__.__name__
n_params = sum(p.numel() for p in model.parameters())
print(
    f"{run_name} | {model_type} | data={prefix} | width={width} | layers={num_layers} | bs={batch_size} "
    f"| lr={lr:.1e} | epochs={num_epochs} | params={n_params} | device={device}",
    flush=True,
)

train_loader = DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=True,
                          num_workers=args.num_workers)
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.MSELoss()

start = time.time()
train_loss, grad_history = train_model(model, train_loader, optimizer, criterion, num_epochs, device)
train_seconds = time.time() - start

# training curves of this run: outputs/exp2_ffnn/runs/<data-tag>/<run>/
run_plot_dir = PROJECT_ROOT / "outputs" / "exp2_ffnn" / "runs" / args.data_tag / run_name
loss_c = [loss * std**2 for loss in train_loss]  # degC²
names = list(grad_history)
grad_norm = [sum(grad_history[n][i] ** 2 for n in names) ** 0.5 for i in range(len(train_loss))]
run_plot_dir.mkdir(parents=True, exist_ok=True)
torch.save({"train_loss": loss_c, "grad_norm": grad_norm, "steps_per_epoch": len(train_loader)},
           run_plot_dir / "curves.pt")
plot_training_run(loss_c, grad_norm, len(train_loader), args.model, run_plot_dir)


TRIM = 0.05  # share of worst predictions left out in the "trimmed" errors
QUANTILES = [0.5, 0.9, 0.95, 0.99]


def summarise(abs_err):
    """Errors of one model on one split, from its absolute errors in degC:
    MSE (degC²), RMSE, MAE (degC) on all samples and without the 5% largest absolute
    errors (individual predictions), plus absolute-error quantiles."""
    abs_err = abs_err.double()
    kept = torch.sort(abs_err).values[: int(round((1 - TRIM) * len(abs_err)))]
    mse, mse_t = (abs_err**2).mean().item(), (kept**2).mean().item()
    return {
        "mse": mse, "rmse": mse**0.5, "mae": abs_err.mean().item(),
        "trimmed": {"mse": mse_t, "rmse": mse_t**0.5, "mae": kept.mean().item(), "share_removed": TRIM},
        "abs_err_quantiles": {str(q): v.item() for q, v in zip(QUANTILES, torch.quantile(abs_err, torch.tensor(QUANTILES, dtype=torch.double)))},
    }


@torch.no_grad()
def abs_errors(Xs, Ys):
    """Absolute error of every prediction on (Xs, Ys) (normalised inputs), in degC."""
    model.eval()
    out = []
    for xb, yb in DataLoader(TensorDataset(Xs, Ys), batch_size=4096, shuffle=False):
        out.append((model(xb.to(device)) - yb.to(device)).abs().flatten().cpu())
    return torch.cat(out) * std


val = summarise(abs_errors(*splits["val"]))
test = summarise(abs_errors(*splits["test"]))

# persistence (tomorrow = today) on the same test samples, for reference: identical for every seed
X_test, Y_test = splits["test"]
persistence = summarise((X_test[:, -1, CENTRE_FEATURE[args.dataset]] - Y_test.squeeze(-1)).abs() * std)

print(
    f"test  MSE={test['mse']:.6f} °C² | RMSE={test['rmse']:.6f} °C | MAE={test['mae']:.6f} °C "
    f"| trimmed RMSE={test['trimmed']['rmse']:.6f} "
    f"(persistence RMSE={persistence['rmse']:.6f}) | val MSE={val['mse']:.6f} | {train_seconds / 60:.1f} min",
    flush=True,
)

checkpoint_file = models_dir / f"{run_name}.pt"
torch.save(
    {
        f"{model_type}StateDict": model.state_dict(),
        "model_type": model_type,
        "dataset": args.dataset,
        "hidden_dim": width,
        "num_layers": num_layers,
        "lr": lr,
        "seed": args.seed,
        "seq_length": seq_length,
        "n_params": n_params,
        "global_mean": mean,
        "global_std": std,
        "test_errors": test,  # this seed's aggregate test errors, for the U test
        "val_errors": val,
    },
    checkpoint_file,
)

result = {
    "model": args.model,
    "model_type": model_type,
    "dataset": args.dataset,
    "data_tag": args.data_tag,
    "seed": args.seed,
    "hyperparams": {"width": width, "num_layers": num_layers, "batch_size": batch_size, "lr": lr,
                    "num_epochs": num_epochs},
    "hyperparams_origin": origin,
    "n_params": n_params,
    "seq_length": seq_length,
    "n_test_samples": len(Y_test),
    "test": test,
    "val": val,
    "persistence_test": persistence,
    "train_loss_last_epoch": sum(train_loss[-len(train_loader):]) / len(train_loader) * std**2,
    "train_seconds": train_seconds,
    "device": str(device),
    "slurm_job": os.environ.get("SLURM_JOB_ID"),
    "finished": datetime.now().isoformat(timespec="seconds"),
    "checkpoint": str(checkpoint_file.relative_to(PROJECT_ROOT)),
}
with open(result_file, "w") as f:
    json.dump(result, f, indent=2)
MAGENTA, RESET = "\033[95m", "\033[0m"  # terminal colour codes
print(f"{MAGENTA}Saved {result_file}\nSaved {checkpoint_file}{RESET}", flush=True)
