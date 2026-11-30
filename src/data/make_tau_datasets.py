"""Datasets for the final Optuna launch: tau = 12 and 23, 3-year and 5-year training sets.

Reuses download.py and prep.py as they are. Val and test keep the experiment-1 dates;
the 5-year training set extends the 3-year one backward (2019-2023 instead of 2021-2023).
Val and test only depend on tau and the framing, so they are built once and saved under
both training spans, so each data tag has its own three files.

Output: data/<span>_tau<tau>_<features>_<split>.pt, e.g. data/5y_tau23_nca_train.pt,
loaded by the training scripts with --data-tag 5y_tau23.
Finished files are skipped, so it can be stopped and relaunched.

Usage (from the project root):
    python -m src.data.make_tau_datasets
"""

import os
from datetime import date

import torch

from .download import BBOX, DATASET_ID, SPLITS, download_split
from .extractors import EXTRACTORS
from .prep import OUT_DIR, build_learning_set, load_dataset

TAUS = [6, 12, 23]
FEATURES = ["nca", "nn"]
TRAIN_SPANS = {  # span tag -> (raw file name used by raw_path, start, end)
    "3y": ("train", *SPLITS["train"]),
    "5y": ("train_5y", date(2019, 1, 1), date(2023, 12, 31)),
}
CHUNK_SIZE = 200
SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID", "local")


def out_path(span, tau, features, split):
    return OUT_DIR / f"{span}_tau{tau}_{features}_{split}.pt"


def build(raw_name, features, tau):
    """X, Y and the stats of one raw netCDF file, with the shared prep.py pipeline."""
    ds, sst = load_dataset(raw_name, chunk_size=CHUNK_SIZE)
    X, Y, mean, std = build_learning_set(sst, EXTRACTORS[features], seq_length=tau, chunk_size=CHUNK_SIZE)
    ds.close()
    print(f"X: {tuple(X.shape)}  Y: {tuple(Y.shape)}", flush=True)
    return X, Y, mean, std


def save(X, Y, mean, std, span, tau, features, split, start, end):
    out = out_path(span, tau, features, split)
    torch.save(
        {
            "X": X,
            "Y": Y,
            "config": {  # same keys as prep.py, plus the training span
                "experiment": f"{span}_tau{tau}",
                "features": features,
                "seq_length": tau,
                "split": split,
                "train_span": span,
                "start_time": start,
                "end_time": end,
                "dataset_id": DATASET_ID,
                "bbox": BBOX,
                "global_mean": mean,
                "global_std": std,
                "slurm_job_id": SLURM_JOB_ID,
            },
        },
        out,
    )
    print(f"Saved: {out}", flush=True)


def main():
    # raw training files; val, test and the 3-year train are already in data/raw
    for raw_name, start, end in TRAIN_SPANS.values():
        download_split(raw_name, start, end)

    for tau in TAUS:
        for features in FEATURES:
            # val and test: built once, saved under both spans
            for split in ["val", "test"]:
                todo = [s for s in TRAIN_SPANS if not out_path(s, tau, features, split).exists()]
                if not todo:
                    print(f"[skip] tau{tau} {features} {split}", flush=True)
                    continue
                print(f"\n------ tau{tau} {features} {split}: {SPLITS[split][0]} -> {SPLITS[split][1]} ------", flush=True)
                X, Y, mean, std = build(split, features, tau)
                for span in todo:
                    save(X, Y, mean, std, span, tau, features, split, *SPLITS[split])
                del X, Y

            for span, (raw_name, start, end) in TRAIN_SPANS.items():
                if out_path(span, tau, features, "train").exists():
                    print(f"[skip] {span} tau{tau} {features} train", flush=True)
                    continue
                print(f"\n------ {span} tau{tau} {features} train: {start} -> {end} ------", flush=True)
                X, Y, mean, std = build(raw_name, features, tau)
                save(X, Y, mean, std, span, tau, features, "train", start, end)
                del X, Y


if __name__ == "__main__":
    main()
