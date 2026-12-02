"""What the SST data of the experiments looks like: seasonality, distributions, memory.

Reads the raw netCDF files (data/raw/sst_*.nc), which keep the dates, restricted to the
cells the models see (interior cells whose full 3x3 neighbourhood is sea), and the sample
counts of the prepared .pt files. Same style as the other thesis figures
(src/tests/plot_rollout.py): Computer Modern, no title, legend inside the axes.

Figures, saved as .png in outputs/data_distrib/:
  timeline.png        domain-mean SST from 2019 to 2026, 10-90 % spatial range, splits shaded
  monthly_cycle.png   monthly domain-mean SST, one line per year, coloured by split
  sst_hist.png        distribution of the SST values of each split
  daily_change.png    distribution of the day-to-day change (the persistence error), per split
  autocorrelation.png autocorrelation of the SST anomaly (seasonal cycle removed) against the
                      lag, with tau = 6, 12 and 23 marked: how much memory the inputs can use
  maps.png            mean SST and std of the anomaly per cell, on the training years

Printed (and saved to summary.txt): dates, days, cells, SST stats, persistence MSE of each
split, and the number of samples and X shape of every prepared .pt file.

Usage:
    python -m src.data.experiments_data_distrib
    python -m src.data.experiments_data_distrib --out-dir outputs/data_distrib --max-lag 40
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, e.g. on the cluster
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.tests.plot_rollout import FIGSIZE, GRID, INK, MODEL_COLORS, THESIS_STYLE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

# split -> (raw file, legend label, colour); pink is left to the GRU
SPLITS = {
    "train": ("sst_train_5y", "Training", MODEL_COLORS["duck"]),
    "val": ("sst_val", "Validation", MODEL_COLORS["yellow"]),
    "test": ("sst_test", "Test", MODEL_COLORS["turquoise"]),
}
TRAIN_3Y_START = pd.Timestamp("2021-01-01")  # the 3-year training set is the end of the 5-year one
TAUS = [6, 12, 23]
DATA_TAGS = ["3y_tau6", "3y_tau12", "3y_tau23", "5y_tau12", "5y_tau23"]
FEATURES = {"nca": "Neighbourhood data", "nn": "One cell data"}
DEG = r"$^{\circ}$C"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "data_distrib")
    p.add_argument("--max-lag", type=int, default=40, help="Largest lag (days) of the autocorrelation")
    return p.parse_args()


#data

def load_sst(raw_name):
    """(time, lat, lon) surface SST of one raw file, as a DataArray."""
    sst = xr.open_dataset(RAW_DIR / f"{raw_name}.nc")["thetao"]
    if "depth" in sst.dims:
        sst = sst.isel(depth=0)
    return sst.load()


def model_cells(sst):
    """(lat, lon) mask of the cells the models see: interior cells whose full 3x3
    neighbourhood is sea, as in prep.py (the land mask does not change with time)."""
    sea = np.isfinite(sst.isel(time=0).values)
    full = np.ones((sea.shape[0] - 2, sea.shape[1] - 2), dtype=bool)
    for di in range(3):
        for dj in range(3):
            full &= sea[di : di + full.shape[0], dj : dj + full.shape[1]]
    mask = np.zeros_like(sea)
    mask[1:-1, 1:-1] = full
    return mask


def seasonal_fit(sst, mask):
    """Per-cell annual + semi-annual harmonics fitted by least squares on the training
    years: (lat, lon, 5) coefficients, applied to any split by ``seasonal_cycle``."""
    y = sst.values[:, mask]  # (time, cells)
    coefs = np.linalg.lstsq(harmonics(sst.time), y, rcond=None)[0]  # (5, cells)
    return coefs


def harmonics(time):
    day = pd.DatetimeIndex(time.values).dayofyear.values
    w = 2 * np.pi * day / 365.25
    return np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], axis=1)


def seasonal_cycle(sst, coefs):
    return harmonics(sst.time) @ coefs  # (time, cells)


def autocorrelation(anom, max_lag):
    """Mean over cells of the lag-k autocorrelation of each cell's anomaly series."""
    a = anom - anom.mean(axis=0)
    var = (a**2).mean(axis=0)
    return np.array(
        [1.0] + [((a[:-k] * a[k:]).mean(axis=0) / var).mean() for k in range(1, max_lag + 1)]
    )


def sample_counts():
    """(tag, features, split) -> X shape of every prepared .pt file found in data/."""
    counts = {}
    for tag in DATA_TAGS:
        for features in FEATURES:
            for split in SPLITS:
                path = DATA_DIR / f"{tag}_{features}_{split}.pt"
                if path.exists():
                    # mmap: only the shape is read, not the GB of samples
                    data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                    counts[tag, features, split] = tuple(data["X"].shape)
    return counts


# ---------------------------------------------------------------- figures


def new_figure(**kwargs):
    plt.rcParams.update(THESIS_STYLE)
    return plt.subplots(figsize=kwargs.pop("figsize", FIGSIZE), **kwargs)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}", flush=True)


def plot_timeline(data, out):
    fig, ax = new_figure()
    for split, (_, label, color) in SPLITS.items():
        t = pd.DatetimeIndex(data[split]["time"])
        cells = data[split]["cells"]
        ax.fill_between(t, np.percentile(cells, 10, axis=1), np.percentile(cells, 90, axis=1),
                        color=color, alpha=0.2, linewidth=0)
        ax.plot(t, cells.mean(axis=1), color=color, linewidth=1.2, label=label)
    # the years only in the 5-year training set
    ax.axvspan(data["train"]["time"][0], TRAIN_3Y_START, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    ax.text(pd.Timestamp("2020-01-01"), 0.97, "5-year set only", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=INK)
    ax.set_ylabel(f"SST ({DEG})")
    style(ax)
    handles = [Line2D([], [], color=c, linewidth=1.2) for _, _, c in SPLITS.values()]
    handles.append(Patch(color="#999999", alpha=0.3, linewidth=0))
    labels = [l for _, l, _ in SPLITS.values()] + ["10 to 90 % of cells"]
    ax.set_ylim(top=36)  # room for the legend above the summers
    ax.legend(handles, labels, loc="upper right", frameon=False, ncol=2, columnspacing=1.2, handlelength=1.5)
    save(fig, out / "timeline.png")


def plot_monthly_cycle(data, out):
    fig, ax = new_figure()
    for split, (_, _, color) in SPLITS.items():
        mean = pd.Series(data[split]["cells"].mean(axis=1), index=pd.DatetimeIndex(data[split]["time"]))
        for _, s in mean.groupby(mean.index.year):  # one line per year
            monthly = s.groupby(s.index.month).mean()
            ax.plot(monthly.index, monthly.values, color=color, linewidth=1, marker="o", markersize=3)
    ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Mean SST ({DEG})")
    style(ax)
    handles = [Line2D([], [], color=c, linewidth=1, marker="o", markersize=3) for _, _, c in SPLITS.values()]
    ax.legend(handles, [l for _, l, _ in SPLITS.values()], loc="upper left", frameon=False)
    save(fig, out / "monthly_cycle.png")


def plot_hist(data, key, xlabel, bins, out_name, out, log=False, legend_loc="upper right"):
    fig, ax = new_figure()
    for split, (_, label, color) in SPLITS.items():
        values = data[split][key].ravel()
        ax.hist(values, bins=bins, density=True, histtype="step", color=color, linewidth=1.3, label=label)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    style(ax)
    ax.legend(loc=legend_loc, frameon=False)
    save(fig, out / out_name)


def plot_autocorrelation(acfs, out):
    fig, ax = new_figure()
    lags = np.arange(len(next(iter(acfs.values()))))
    for split, (_, label, color) in SPLITS.items():
        ax.plot(lags, acfs[split], color=color, linewidth=1.4, label=label)
    for tau in TAUS:
        ax.axvline(tau, color=INK, linestyle=":", linewidth=0.8)
        ax.text(tau, 1.0, rf" $\tau={tau}$", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.axhline(0, color=INK, linewidth=0.6)
    ax.set_xlim(0, lags[-1])
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation of the anomaly")
    style(ax)
    ax.legend(loc="upper right", frameon=False, bbox_to_anchor=(1, 0.93))
    save(fig, out / "autocorrelation.png")


def plot_maps(sst, mask, anom_std, out):
    lon, lat = sst.longitude.values, sst.latitude.values
    mean = sst.mean("time").values
    std = np.full(mask.shape, np.nan)
    std[mask] = anom_std
    fig, axes = new_figure(nrows=2, figsize=(FIGSIZE[0], 3.6), sharex=True)
    for ax, field, label, cmap in [
        (axes[0], np.where(mask, mean, np.nan), f"Mean SST ({DEG})", "viridis"),
        (axes[1], std, f"Std of the anomaly ({DEG})", "magma"),
    ]:
        im = ax.pcolormesh(lon, lat, field, cmap=cmap, shading="nearest")
        ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean())))
        ax.set_ylabel(r"Latitude ($^{\circ}$N)")
        ax.set_facecolor(GRID)  # land and border cells
        fig.colorbar(im, ax=ax, label=label, fraction=0.025, pad=0.02)
    # crop the empty land east of the model cells
    cols = np.where(mask.any(axis=0))[0]
    step = lon[1] - lon[0]
    axes[1].set_xlim(lon[cols[0]] - 2 * step, lon[cols[-1]] + 2 * step)
    axes[1].set_xlabel(r"Longitude ($^{\circ}$E)")
    save(fig, out / "maps.png")


# ---------------------------------------------------------------- main


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = {split: load_sst(name) for split, (name, _, _) in SPLITS.items()}
    mask = model_cells(raw["train"])
    coefs = seasonal_fit(raw["train"], mask)

    data, acfs, lines = {}, {}, []
    lines.append(f"Model cells: {mask.sum()} of {mask.size} grid points "
                 f"({np.isfinite(raw['train'].isel(time=0).values).sum()} sea)\n")
    lines.append(f"{'split':<6} {'from':<11} {'to':<11} {'days':>5} {'mean':>6} {'std':>5} "
                 f"{'min':>6} {'max':>6} {'anom std':>8} {'persist. MSE':>12} {'lag-1 acf':>9}")
    for split, sst in raw.items():
        cells = sst.values[:, mask]  # (time, cells)
        anom = cells - seasonal_cycle(sst, coefs)
        change = np.diff(cells, axis=0)
        acfs[split] = autocorrelation(anom, args.max_lag)
        data[split] = {"time": sst.time.values, "cells": cells, "change": change}
        t = pd.DatetimeIndex(sst.time.values)
        lines.append(f"{split:<6} {t[0].date()!s:<11} {t[-1].date()!s:<11} {len(t):>5} {cells.mean():>6.2f} "
                     f"{cells.std():>5.2f} {cells.min():>6.2f} {cells.max():>6.2f} {anom.std():>8.3f} "
                     f"{(change**2).mean():>12.4f} {acfs[split][1]:>9.3f}")
        if split == "train":
            anom_std = anom.std(axis=0)
    lines.append("(SST in degC; persistence MSE = mean squared day-to-day change, in degC²;"
                 " anomaly = SST minus the annual + semi-annual cycle fitted on the training years)")
    lines.append(f"\nAnomaly autocorrelation at tau = {', '.join(map(str, TAUS))}:")
    for split in SPLITS:
        lines.append(f"  {split:<6} " + "  ".join(f"{acfs[split][t]:.3f}" for t in TAUS))

    lines.append("\nPrepared files (samples, X shape):")
    for (tag, features, split), shape in sample_counts().items():
        lines.append(f"  {tag:<9} {features:<4} {split:<6} {shape[0]:>10,}  {shape}")

    summary = "\n".join(lines)
    print(summary)
    (args.out_dir / "summary.txt").write_text(summary + "\n")

    plot_timeline(data, args.out_dir)
    plot_monthly_cycle(data, args.out_dir)
    lo, hi = min(d["cells"].min() for d in data.values()), max(d["cells"].max() for d in data.values())
    plot_hist(data, "cells", f"SST ({DEG})", np.linspace(np.floor(lo), np.ceil(hi), 80), "sst_hist.png",
              args.out_dir, legend_loc="upper center")
    # whole range, no clipped tail
    lo = np.floor(min(d["change"].min() for d in data.values()))
    hi = np.ceil(max(d["change"].max() for d in data.values()))
    plot_hist(data, "change", f"Day-to-day change ({DEG})", np.arange(lo, hi + 0.05, 0.05), "daily_change.png",
              args.out_dir, log=True)
    plot_autocorrelation(acfs, args.out_dir)
    plot_maps(raw["train"], mask, anom_std, args.out_dir)


if __name__ == "__main__":
    main()
