"""
Figures of the experiment-2 multi-seed results, from the JSON written by src/tests/exp2_collect_seeds.py (results/exp2_multiseed_<data-tag>.json).

Same style as plot_rollout.py: Computer Modern, no title (the caption is written in LaTeX), legend inside the axes, one colour per model (as in the rollout plots), grey for
persistence. Saved as .png in outputs/exp2_ffnn/figures/:

  seeds_<metric>.png           per-seed test error of each model (box + one dot per seed),
                               one panel per framing, neighbour average (solid) and
                               persistence (dotted) as in the rollout plots;
                               the distributions the U test compares
  seeds_<metric>_trimmed.png   same, without the 5% worst predictions of each seed (only with --trimmed)
  params_vs_rmse.png           mean test RMSE (± sd over seeds) against the number of
                               trainable parameters, both framings
  framing_rmse.png             per model, mean test RMSE with and without the neighbourhood
  error_quantiles.png          quantiles of the absolute error (50, 90, 95, 99 %), mean over
                               seeds: where the large errors are, and why the 5% are trimmed
  val_vs_test.png              validation against test MSE of every seed
  train_time.png               training time per seed of each model

Usage:
    python -m src.tests.exp2_plots
    python -m src.tests.exp2_plots --results results/exp2_multiseed_3y_tau6.json --out-dir outputs/exp2_ffnn/figures
"""

import argparse
import json
import math
import random
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, e.g. on the cluster
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.tests.plot_rollout import BASELINE_COLOR, BASELINES, FIGSIZE, GRID, INK, MODEL_COLORS, THESIS_STYLE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_ORDER = ["ffnn", "rnn", "lstm", "gru"]
MODEL_NAMES = {"ffnn": "FFNN", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}
# same colours as the rollout plots (src/tests/slurm/rollout.slurm); turquoise is free for the FFNN
COLORS = {"ffnn": MODEL_COLORS["turquoise"], "rnn": MODEL_COLORS["yellow"],
          "lstm": MODEL_COLORS["duck"], "gru": MODEL_COLORS["pink"]}
FRAMING_ORDER = ["nca", "nn"]
FRAMING_NAMES = {"nca": "Neighbourhood data", "nn": "One cell data"}
# params_vs_rmse.png: min gap between x labels, in log10 units; closer counts get an unlabelled tick
MIN_TICK_GAP = 0.03
Y_LABELS = {"mse":r"Test MSE ($^{\circ}$C$^{2}$)", "rmse": r"Test RMSE ($^{\circ}$C)", "mae": r"Test MAE ($^{\circ}$C)"}


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def models_of(data, framing):
    return [m for m in MODEL_ORDER if m in data["results"].get(framing, {})]


def framings_of(data):
    return [f for f in FRAMING_ORDER if f in data["results"]]


def baselines_of(data, framing, suffix):
    """(name, errors) of the naive baselines of one framing, in BASELINES order (rollout plots);
    the neighbour average is missing from results collected before it was added."""
    found = {"average": data.get("neighbour_average_test"), "persistence": data["persistence_test"][framing]}
    return [(n, found[n]["trimmed"] if suffix else found[n]) for n in BASELINES if found.get(n)]


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"\033[36mSaved {path}\033[0m")


def plot_seeds(data, metric, suffix, path):
    framings = framings_of(data)
    fig, axes = plt.subplots(1, len(framings), figsize=FIGSIZE, sharey=True, squeeze=False)
    rng = random.Random(0)  # fixed jitter, identical figure on every run
    for ax, framing in zip(axes[0], framings):
        models = models_of(data, framing)
        values = [data["results"][framing][m][f"test_{metric}{suffix}"] for m in models]
        box = ax.boxplot(values, positions=range(len(models)), widths=0.5, showfliers=False,
                         patch_artist=True, medianprops=dict(color=INK, linewidth=1.0),
                         whiskerprops=dict(color=INK, linewidth=0.8), capprops=dict(color=INK, linewidth=0.8))
        for patch, m in zip(box["boxes"], models):
            patch.set(facecolor=COLORS[m], alpha=0.25, edgecolor=INK, linewidth=0.8)
        for i, (m, vals) in enumerate(zip(models, values)):
            ax.scatter([i + rng.uniform(-0.12, 0.12) for _ in vals], vals, s=10, color=COLORS[m], zorder=3,
                       edgecolor="none")
        for name, value in baselines_of(data, framing, suffix):
            ax.axhline(value[metric], color=BASELINE_COLOR, linestyle=BASELINES[name][2], linewidth=1.2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_NAMES[m] for m in models])
        ax.set_xlabel(FRAMING_NAMES[framing])
        style_axes(ax)
    axes[0][0].set_ylabel(Y_LABELS[metric])
    names = [name for name, _ in baselines_of(data, framings[-1], suffix)]
    handles = [Line2D([], [], linestyle="", marker="o", markersize=3.5, color=INK)]
    handles += [Line2D([], [], color=BASELINE_COLOR, linestyle=BASELINES[n][2], linewidth=1.2) for n in names]
    axes[0][-1].legend(handles, ["One seed"] + [BASELINES[n][1] for n in names], frameon=False, loc="best")
    fig.tight_layout(w_pad=0.8)
    save(fig, path)


def plot_params_vs_rmse(data, path):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    markers = {"nca": "o", "nn": "s"}
    for framing in framings_of(data):
        for m in models_of(data, framing):
            r = data["results"][framing][m]
            mu, sd = statistics.mean(r["test_rmse"]), statistics.pstdev(r["test_rmse"])
            filled = framing == "nca"
            ax.errorbar(r["n_params"], mu, yerr=sd, fmt=markers[framing], markersize=6, capsize=2.5,
                        color=COLORS[m], markerfacecolor=COLORS[m] if filled else "white",
                        markeredgecolor=COLORS[m], elinewidth=0.9, zorder=3)
    ax.set_xscale("log")
    # one tick per model at its exact parameter count, instead of the powers of ten
    counts = set()  # a set, so a count shared by two models gets a single tick
    for framing in framings_of(data):  # "nca", then "nn"
        for model in models_of(data, framing):  # "ffnn", "rnn", "lstm", "gru"
            counts.add(data["results"][framing][model]["n_params"])
    counts = sorted(counts)  # ticks from left to right

    # keep a label only if it is far enough from the previous kept one, so labels never overlap;
    # the distance is measured on the log axis, in decades (log10 units)
    labelled = [counts[0]]
    for count in counts[1:]:
        gap = math.log10(count) - math.log10(labelled[-1])
        if gap >= MIN_TICK_GAP:
            labelled.append(count)
    unlabelled = [c for c in counts if c not in labelled]

    ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator(unlabelled))  # tick marks without labels
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(labelled)
    ax.set_xticklabels([f"{c:,}" for c in labelled], rotation=90)
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel(Y_LABELS["rmse"])
    style_axes(ax, grid_axis="both")
    handles = [Patch(color=COLORS[m]) for m in MODEL_ORDER if any(m in data["results"][f] for f in framings_of(data))]
    labels = [MODEL_NAMES[m] for m in MODEL_ORDER if any(m in data["results"][f] for f in framings_of(data))]
    handles += [Line2D([], [], linestyle="", marker="o", color=INK, markersize=5),
                Line2D([], [], linestyle="", marker="s", color=INK, markerfacecolor="white", markersize=5)]
    labels += [FRAMING_NAMES["nca"], FRAMING_NAMES["nn"]]
    ax.legend(handles, labels, frameon=False, loc="best", ncol=2)
    save(fig, path)


def plot_framing(data, path):
    """Per model, mean RMSE with and without the neighbourhood, linked by a line."""
    framings = framings_of(data)
    if len(framings) < 2:
        return
    fig, ax = plt.subplots(figsize=FIGSIZE)
    models = [m for m in MODEL_ORDER if all(m in data["results"][f] for f in framings)]
    for i, m in enumerate(models):
        means, sds = [], []
        for framing in framings:
            v = data["results"][framing][m]["test_rmse"]
            means.append(statistics.mean(v))
            sds.append(statistics.pstdev(v))
        xs = [i - 0.15, i + 0.15]
        ax.plot(xs, means, color=COLORS[m], linewidth=1.0, zorder=2)
        for x, mu, sd, framing in zip(xs, means, sds, framings):
            ax.errorbar(x, mu, yerr=sd, fmt="o" if framing == "nca" else "s", markersize=6, capsize=2.5,
                        color=COLORS[m], markerfacecolor=COLORS[m] if framing == "nca" else "white",
                        markeredgecolor=COLORS[m], elinewidth=0.9, zorder=3)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_NAMES[m] for m in models])
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylabel(Y_LABELS["rmse"])
    style_axes(ax)
    handles = [Line2D([], [], linestyle="", marker="o", color=INK, markersize=5),
               Line2D([], [], linestyle="", marker="s", color=INK, markerfacecolor="white", markersize=5)]
    ax.legend(handles, [FRAMING_NAMES[f] for f in framings], frameon=False, loc="best")
    save(fig, path)


def plot_quantiles(data, path):
    framings = framings_of(data)
    fig, axes = plt.subplots(1, len(framings), figsize=FIGSIZE, sharey=True, squeeze=False)
    for ax, framing in zip(axes[0], framings):
        qs = None
        for m in models_of(data, framing):
            per_seed = data["results"][framing][m]["test_abs_err_quantiles"]
            qs = list(per_seed[0])
            means = [statistics.mean(s[q] for s in per_seed) for q in qs]
            ax.plot([float(q) * 100 for q in qs], means, marker="o", markersize=3.5, linewidth=1.3,
                    color=COLORS[m], label=MODEL_NAMES[m])
        p = data["persistence_test"][framing]["abs_err_quantiles"]
        ax.plot([float(q) * 100 for q in p], list(p.values()), marker="o", markersize=3.5, linewidth=1.2,
                color=BASELINE_COLOR, linestyle="--", label="Persistence")
        ax.set_xticks([float(q) * 100 for q in qs])
        ax.set_xlabel(f"Quantile (%)\n{FRAMING_NAMES[framing]}")
        style_axes(ax)
    axes[0][0].set_ylabel(r"Absolute error ($^{\circ}$C)")
    axes[0][0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=0.8)
    save(fig, path)


def plot_val_vs_test(data, path):
    framings = framings_of(data)
    fig, axes = plt.subplots(1, len(framings), figsize=FIGSIZE, squeeze=False)
    for ax, framing in zip(axes[0], framings):
        for m in models_of(data, framing):
            r = data["results"][framing][m]
            ax.scatter(r["val_mse"], r["test_mse"], s=12, color=COLORS[m], label=MODEL_NAMES[m], edgecolor="none")
        ax.set_xlabel(r"Validation MSE ($^{\circ}$C$^{2}$)" + f"\n{FRAMING_NAMES[framing]}")
        style_axes(ax, grid_axis="both")
    axes[0][0].set_ylabel(r"Test MSE ($^{\circ}$C$^{2}$)")
    axes[0][0].legend(frameon=False, loc="best")
    fig.tight_layout(w_pad=0.8)
    save(fig, path)


def plot_train_time(data, path):
    framings = framings_of(data)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    width = 0.8 / max(len(framings), 1)
    models = [m for m in MODEL_ORDER if any(m in data["results"][f] for f in framings)]
    for j, framing in enumerate(framings):
        for i, m in enumerate(models):
            if m not in data["results"][framing]:
                continue
            minutes = [s / 60 for s in data["results"][framing][m]["train_seconds"]]
            x = i + (j - (len(framings) - 1) / 2) * width
            ax.bar(x, statistics.mean(minutes), width=width * 0.9, yerr=statistics.pstdev(minutes),
                   color=COLORS[m] if framing == "nca" else "white", edgecolor=COLORS[m], linewidth=1.2,
                   capsize=2.5, error_kw=dict(elinewidth=0.8, ecolor=INK), zorder=2)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_NAMES[m] for m in models])
    ax.set_ylabel("Training time per seed (min)")
    style_axes(ax)
    handles = [Patch(facecolor=INK, edgecolor=INK), Patch(facecolor="white", edgecolor=INK)]
    ax.legend(handles, [FRAMING_NAMES[f] for f in framings], frameon=False, loc="upper left")
    save(fig, path)


def moving_average(values, window):
    """Mean over the last ``window`` steps (shorter at the start), same length as ``values``."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def plot_training_run(train_loss, grad_norm, steps_per_epoch, model, out_dir):
    """Training curves of one run (src/train/exp2_multiseed.py): per-step training MSE (degC²)
    and total gradient norm, on a log scale so the large drop of the first epoch does not
    flatten the rest, raw steps in light colour with a moving average on top, epoch
    boundaries dotted. Saves train_loss.png and grad_norm.png in ``out_dir``."""
    plt.rcParams.update(THESIS_STYLE)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    window = max(steps_per_epoch // 50, 1)  # ~2% of an epoch
    n_epochs = len(train_loss) // steps_per_epoch
    for values, ylabel, name in (
        (train_loss, r"Training MSE ($^{\circ}$C$^{2}$)", "train_loss.png"),
        (grad_norm, "Gradient norm (after clipping)", "grad_norm.png"),
    ):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        steps = range(1, len(values) + 1)
        ax.plot(steps, values, color=COLORS[model], alpha=0.25 if window > 1 else 1.0,
                linewidth=0.5 if window > 1 else 1.2)
        if window > 1:
            ax.plot(steps, moving_average(values, window), color=COLORS[model], linewidth=1.4)
        for e in range(1, n_epochs):
            ax.axvline(e * steps_per_epoch, color=INK, linestyle=":", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_xlim(1, len(values))
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        top = ax.secondary_xaxis("top")
        top.set_xticks([(e + 0.5) * steps_per_epoch for e in range(n_epochs)])
        top.set_xticklabels([str(e + 1) for e in range(n_epochs)])
        top.set_xlabel("Epoch")
        top.tick_params(length=0)
        style_axes(ax)
        ax.spines["top"].set_visible(False)
        if window > 1:
            handles = [Line2D([], [], color=COLORS[model], alpha=0.35, linewidth=0.8),
                       Line2D([], [], color=COLORS[model], linewidth=1.4)]
            ax.legend(handles, ["Each step", f"Mean over {window} steps"], frameon=False, loc="upper right")
        save(fig, out_dir / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results" / "exp2_multiseed_3y_tau6.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "exp2_ffnn" / "figures")
    parser.add_argument("--trimmed", action="store_true",
                        help="Also plot the errors without the 5%% worst predictions (seeds_<metric>_trimmed.png)")
    args = parser.parse_args()

    data = json.loads(args.results.read_text())
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(THESIS_STYLE)

    for metric in ("rmse", "mae", "mse"):
        plot_seeds(data, metric, "", out / f"seeds_{metric}.png")
        if args.trimmed:
            plot_seeds(data, metric, "_trimmed", out / f"seeds_{metric}_trimmed.png")
    plot_params_vs_rmse(data, out / "params_vs_rmse.png")
    plot_framing(data, out / "framing_rmse.png")
    plot_quantiles(data, out / "error_quantiles.png")
    plot_val_vs_test(data, out / "val_vs_test.png")
    plot_train_time(data, out / "train_time.png")


if __name__ == "__main__":
    main()
