"""
LaTeX tables of the experiment-2 multi-seed results, from the JSON written by
src/tests/exp2_collect_seeds.py (results/exp2_multiseed_<data-tag>.json).

Errors are averaged twice: over the test set for each seed (done by exp2_multiseed.py),
then over the seeds: each cell is mean $\\pm$ standard deviation over seeds.
In each framing the lowest mean of each column is in bold; persistence is given for reference.

Writes, in outputs/exp2_ffnn/tex/:
  exp2_errors.tex          test errors on all predictions
  exp2_errors_trimmed.tex  test errors without the 5% worst predictions (only with --trimmed)
  exp2_setup.tex           hyperparameters, epochs, parameter count and training time per model

Needs \\usepackage{booktabs} and \\usepackage{multirow} in the manuscript.

Usage:
    python -m src.tests.exp2_tables
    python -m src.tests.exp2_tables --results results/exp2_multiseed_3y_tau6.json --out-dir outputs/exp2_ffnn/tex
"""

import argparse
import json
import math
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_ORDER = ["ffnn", "rnn", "lstm", "gru"]
MODEL_NAMES = {"ffnn": "FFNN", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}
FRAMING_ORDER = ["nca", "nn"]
FRAMING_NAMES = {"nca": "Neighbourhood data", "nn": "One cell data"}
METRICS = [("mse", r"MSE (\textdegree C$^2$)"), ("rmse", r"RMSE (\textdegree C)"), ("mae", r"MAE (\textdegree C)")]


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt(x, digits=4):
    return f"{x:.{digits}f}"


def errors_table(data, suffix, caption, label):
    n_seeds = max(len(m["seeds"]) for d in data["results"].values() for m in d.values())
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\begin{tabular}{ll" + "r" * len(METRICS) + "}",
        r"\toprule",
        "Framing & Model & " + " & ".join(h for _, h in METRICS) + r" \\",
    ]
    for framing in FRAMING_ORDER:
        models = data["results"].get(framing)
        if not models:
            continue
        present = [m for m in MODEL_ORDER if m in models]
        stats = {m: {k: mean_std(models[m][f"test_{k}{suffix}"]) for k, _ in METRICS} for m in present}
        best = {k: min(present, key=lambda m: stats[m][k][0]) for k, _ in METRICS}
        persistence = data["persistence_test"][framing]
        if suffix:
            persistence = persistence["trimmed"]

        lines.append(r"\midrule")
        n_rows = len(present) + 1
        for i, m in enumerate(present):
            cells = []
            for k, _ in METRICS:
                mu, sd = stats[m][k]
                value = fmt(mu)
                if best[k] == m:
                    value = rf"\textbf{{{value}}}"
                cells.append(rf"{value} $\pm$ {fmt(sd)}")
            first = rf"\multirow{{{n_rows}}}{{*}}{{{FRAMING_NAMES[framing]}}}" if i == 0 else ""
            lines.append(f"{first} & {MODEL_NAMES[m]} & " + " & ".join(cells) + r" \\")
        lines.append(r" & \textit{Persistence} & " + " & ".join(rf"\textit{{{fmt(persistence[k])}}}" for k, _ in METRICS) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption} Mean $\pm$ standard deviation over {n_seeds} seeds; lowest mean of each framing in bold.}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def setup_table(data):
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Framing & Model & Width & Layers & Batch & LR & Epochs & Parameters & Time (min) \\",
    ]
    for framing in FRAMING_ORDER:
        models = data["results"].get(framing)
        if not models:
            continue
        present = [m for m in MODEL_ORDER if m in models]
        lines.append(r"\midrule")
        for i, m in enumerate(present):
            r = models[m]
            hp = r["hyperparams"]
            minutes_mu, minutes_sd = mean_std([s / 60 for s in r["train_seconds"]])
            lr = rf"$10^{{{round(math.log10(hp['lr']))}}}$" if math.log10(hp["lr"]).is_integer() else f"{hp['lr']:.1e}"
            first = rf"\multirow{{{len(present)}}}{{*}}{{{FRAMING_NAMES[framing]}}}" if i == 0 else ""
            lines.append(
                f"{first} & {MODEL_NAMES[m]} & {hp['width']} & {hp['num_layers']} & {hp['batch_size']} & {lr} "
                f"& {hp['num_epochs']} & {r['n_params']:,} & {minutes_mu:.1f} $\\pm$ {minutes_sd:.1f}".replace(",", "{,}")
                + r" \\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Experiment 2: hyperparameters of each model (best Optuna trial): hidden width, "
        r"hidden layers, batch size, learning rate (LR) and epochs; number of trainable parameters, "
        r"and training time per seed (mean $\pm$ standard deviation).}",
        r"\label{tab:exp2-setup}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results" / "exp2_multiseed_3y_tau6.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "exp2_ffnn" / "tex")
    parser.add_argument("--trimmed", action="store_true",
                        help="Also write exp2_errors_trimmed.tex (without the 5%% worst predictions)")
    args = parser.parse_args()

    data = json.loads(args.results.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "exp2_errors.tex": errors_table(
            data, "", "Experiment 2: test-set errors of the feed-forward and recurrent models.", "tab:exp2-errors"),
        "exp2_setup.tex": setup_table(data),
    }
    if args.trimmed:
        tables["exp2_errors_trimmed.tex"] = errors_table(
            data, "_trimmed",
            r"Experiment 2: test-set errors without the 5\,\% worst predictions (largest absolute errors) of each seed.",
            "tab:exp2-errors-trimmed")
    for name, tex in tables.items():
        (args.out_dir / name).write_text(tex)
        print(f"Saved {args.out_dir / name}")
    if data.get("missing"):
        print(f"Warning: {len(data['missing'])} runs missing from {args.results}, tables use the seeds available")


if __name__ == "__main__":
    main()
