"""Plot an experiment-2 Optuna study for the thesis, from the summary JSON written by
``src/train/exp2_ffnn.py`` (``results/exp2_optuna_<study>.json``).

Five figures, same style as ``plot_rollout.py`` (Computer Modern, no title: the caption
is written in LaTeX, legend inside the axes), saved as .png:
- ``optimization_history``: validation MSE of every trial, with the best value so far,
- ``intermediate_values``: validation MSE after each epoch, for every trial,
- ``param_importances``: PED-ANOVA importance of each hyperparameter,
- ``slice``: validation MSE against each hyperparameter,
- ``parallel_coordinate``: every trial's setting and validation MSE on parallel axes.

Only trials that were actually trained are plotted: skipped duplicates (FAIL) and
completed copies of an earlier trial (``duplicate_of``) are left out.

Usage:
    python -m src.tests.plot_optuna results/exp2_optuna_ffnn_3y_tau6_nca.json
    python -m src.tests.plot_optuna results/exp2_optuna_ffnn_3y_tau6_nca.json --out-dir figures/
"""

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, e.g. on the cluster
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, ScalarFormatter

from src.tests.plot_rollout import FIGSIZE, GRID, INK, MODEL_COLORS, THESIS_STYLE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "exp2_ffnn" / "optuna"

FFNN_COLOR = MODEL_COLORS["turquoise"]  # the colour no RNN uses in the rollout plots
TRIAL_COLOR = "#b4b2a9"  # grey for the other trials
VAL_LABEL = r"Validation MSE ($^{\circ}$C$^{2}$)"
LABEL_BOX = dict(facecolor="white", edgecolor="none", pad=0.6)  # keeps value labels readable over lines

PARAM_LABELS = {
    "width": "Width",
    "num_layers": "Hidden layers",
    "batch_size": "Batch size",
    "lr": "Learning rate",
}


def fmt_value(param, value):
    """Tick label of a hyperparameter value: learning rates as powers of ten."""
    if param == "lr":
        exponent = round(math.log10(value))
        return rf"$10^{{{exponent}}}$"
    return str(value)


def trained_trials(summary):
    """Completed trials that were actually trained, in trial order."""
    return [
        t for t in summary["trials"]
        if t["state"] == "COMPLETE" and "duplicate_of" not in t["user_attrs"]
    ]


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def best_marker_label(summary):
    return f"Best trial ({summary['best_trial']})"


def plot_optimization_history(summary):
    trials = trained_trials(summary)
    numbers = [t["number"] for t in trials]
    values = [t["value"] for t in trials]
    best_so_far = [min(values[: i + 1]) for i in range(len(values))]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(numbers, values, s=14, color=TRIAL_COLOR, zorder=2, label="Trial")
    ax.step(numbers, best_so_far, where="post", color=FFNN_COLOR, linewidth=1.6, zorder=3, label="Best so far")
    ax.scatter([summary["best_trial"]], [summary["best_val_mse"]], s=40, color=FFNN_COLOR,
               edgecolor=INK, linewidth=0.6, zorder=4, label=best_marker_label(summary))
    ax.set_xlabel("Trial")
    ax.set_ylabel(VAL_LABEL)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_axes(ax)
    ax.legend(frameon=False, loc="best")
    return fig


def plot_intermediate_values(summary):
    trials = trained_trials(summary)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for t in trials:
        if t["number"] == summary["best_trial"]:
            continue
        epochs = sorted(int(e) for e in t["intermediate_values"])
        ax.plot(epochs, [t["intermediate_values"][str(e)] for e in epochs],
                color=TRIAL_COLOR, linewidth=0.9, alpha=0.8, marker="o", markersize=2.5, zorder=2)
    best = next(t for t in trials if t["number"] == summary["best_trial"])
    epochs = sorted(int(e) for e in best["intermediate_values"])
    ax.plot(epochs, [best["intermediate_values"][str(e)] for e in epochs],
            color=FFNN_COLOR, linewidth=1.8, marker="o", markersize=3.5, zorder=3)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(VAL_LABEL)
    # log scale: slow trials start several times higher and would squash the others
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(1, summary["num_epochs"] + 1))
    ax.set_xlim(0.8, summary["num_epochs"] + 0.2)
    style_axes(ax)
    handles = [Line2D([], [], color=TRIAL_COLOR, linewidth=0.9, marker="o", markersize=2.5),
               Line2D([], [], color=FFNN_COLOR, linewidth=1.8, marker="o", markersize=3.5)]
    ax.legend(handles, ["Trial", best_marker_label(summary)], frameon=False, loc="best")
    return fig


def plot_param_importances(summary):
    importances = summary.get("param_importances")
    if not importances:
        return None
    items = sorted(importances.items(), key=lambda kv: kv[1])  # largest on top
    labels = [PARAM_LABELS.get(k, k) for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(FIGSIZE[0], 0.45 * len(items) + 0.8))
    bars = ax.barh(labels, values, color=FFNN_COLOR, height=0.6, zorder=2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                va="center", ha="left", fontsize=9, color=INK)
    ax.set_xlabel("Importance (PED-ANOVA)")
    ax.set_xlim(0, max(values) * 1.15)
    style_axes(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    return fig


def plot_slice(summary):
    trials = trained_trials(summary)
    params = list(PARAM_LABELS)
    rng = random.Random(0)  # fixed jitter, so the figure is identical on every run

    fig, axes = plt.subplots(1, len(params), figsize=(FIGSIZE[0], 2.6), sharey=True)
    for ax, param in zip(axes, params):
        choices = sorted({t["params"][param] for t in trials})
        for t in trials:
            is_best = t["number"] == summary["best_trial"]
            x = choices.index(t["params"][param]) + (0 if is_best else rng.uniform(-0.15, 0.15))
            ax.scatter(x, t["value"], s=30 if is_best else 12, zorder=3 if is_best else 2,
                       color=FFNN_COLOR if is_best else TRIAL_COLOR,
                       edgecolor=INK if is_best else "none", linewidth=0.6)
        ax.set_xticks(range(len(choices)))
        ax.set_xticklabels([fmt_value(param, c) for c in choices], fontsize=8)
        ax.set_xlim(-0.5, len(choices) - 0.5)
        ax.set_xlabel(PARAM_LABELS[param])
        style_axes(ax)
    axes[0].set_ylabel(VAL_LABEL)
    handles = [Line2D([], [], linestyle="", marker="o", markersize=3.5, color=TRIAL_COLOR),
               Line2D([], [], linestyle="", marker="o", markersize=5, color=FFNN_COLOR,
                      markeredgecolor=INK, markeredgewidth=0.6)]
    axes[-1].legend(handles, ["Trial", best_marker_label(summary)], frameon=False, loc="best",
                    fontsize=8, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.4)
    return fig


def plot_parallel_coordinate(summary):
    trials = trained_trials(summary)
    params = list(PARAM_LABELS)
    choices = {p: sorted({t["params"][p] for t in trials}) for p in params}
    values = [t["value"] for t in trials]
    vmin, vmax = min(values), max(values)

    def position(t):
        """Each axis runs from 0 (bottom) to 1 (top)."""
        ys = []
        for p in params:
            n = len(choices[p])
            ys.append(choices[p].index(t["params"][p]) / (n - 1) if n > 1 else 0.5)
        ys.append((t["value"] - vmin) / (vmax - vmin) if vmax > vmin else 0.5)
        return ys

    xs = list(range(len(params) + 1))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for t in trials:
        if t["number"] != summary["best_trial"]:
            ax.plot(xs, position(t), color=TRIAL_COLOR, linewidth=0.9, alpha=0.8, zorder=2)
    best = next(t for t in trials if t["number"] == summary["best_trial"])
    ax.plot(xs, position(best), color=FFNN_COLOR, linewidth=1.8, zorder=3)

    # one vertical axis per hyperparameter, labelled with its values, then val MSE
    for x, p in zip(xs, params):
        ax.vlines(x, 0, 1, color=INK, linewidth=0.8, zorder=1)
        n = len(choices[p])
        for i, c in enumerate(choices[p]):
            y = i / (n - 1) if n > 1 else 0.5
            ax.text(x - 0.05, y, fmt_value(p, c), ha="right", va="center", fontsize=8, color=INK,
                    bbox=LABEL_BOX, zorder=4)
    ax.vlines(xs[-1], 0, 1, color=INK, linewidth=0.8, zorder=1)
    for i in range(4):
        frac = i / 3
        ax.text(xs[-1] + 0.05, frac, f"{vmin + frac * (vmax - vmin):.3f}", ha="left", va="center",
                fontsize=8, color=INK, bbox=LABEL_BOX, zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels([PARAM_LABELS[p] for p in params] + ["Validation MSE\n" + r"($^{\circ}$C$^{2}$)"])
    ax.set_xlim(-0.45, xs[-1] + 0.45)
    ax.set_ylim(-0.06, 1.22)  # room above the axes for the legend
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0)
    handles = [Line2D([], [], color=TRIAL_COLOR, linewidth=0.9), Line2D([], [], color=FFNN_COLOR, linewidth=1.8)]
    ax.legend(handles, ["Trial", best_marker_label(summary)], frameon=False, loc="upper center", ncol=2)
    return fig


PLOTS = {
    "optimization_history": plot_optimization_history,
    "intermediate_values": plot_intermediate_values,
    "param_importances": plot_param_importances,
    "slice": plot_slice,
    "parallel_coordinate": plot_parallel_coordinate,
}


def plot_all(summary, out_dir, writer=None):
    """Draw every plot of ``summary`` into ``out_dir`` as .png; with a TensorBoard
    ``writer``, also log them as images. Returns the saved paths."""
    plt.rcParams.update(THESIS_STYLE)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    if not trained_trials(summary):
        print("No completed trial to plot.")
        return saved
    for name, fn in PLOTS.items():
        fig = fn(summary)
        if fig is None:
            print(f"Skipped {name}: no data in the summary")
            continue
        path = out_dir / f"{name}.png"
        fig.savefig(path)
        saved.append(path)
        if writer is not None:
            writer.add_figure(f"optuna/{name}", fig, global_step=len(summary["trials"]))  # closes fig
        else:
            plt.close(fig)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path, help="results/exp2_optuna_<study>.json")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Where to save the .png files (default outputs/exp2_ffnn/optuna/<study>/)")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text())
    if "trials" not in summary:
        raise SystemExit(
            f"{args.summary} has no per-trial data (written by an older exp2_ffnn.py). "
            "Rewrite it from the study with: python -m src.train.exp2_ffnn --dataset <dataset> "
            f"--n-trials 0 --no-use-gpu --study-name {summary['study_name']}"
        )
    out_dir = args.out_dir or DEFAULT_OUT_DIR / summary["study_name"]
    for path in plot_all(summary, out_dir):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
