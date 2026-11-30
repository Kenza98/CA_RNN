#!/usr/bin/env bash
# Experiment 2: multi-seed training, then tables (.tex) and figures (.png).
# Launch from the project root: bash src/train/exp2_pipeline.sh
# Finished runs are skipped, so it can be stopped and relaunched.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate carnn_venv
set -e

EXP2="src.train.exp2_multiseed"
SEEDS="3 5 7 11 13 17 19 23 29 31 41 43 47 53 61 71 73 79 83 89"   # the first 20 regular primes (Kummer)

for s in $SEEDS; do
    python -m $EXP2 --seed $s --model ffnn --dataset nca --width 256 --num-layers 1 --batch-size 128 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model ffnn --dataset nn  --width 256 --num-layers 2 --batch-size 512 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model rnn  --dataset nca --width 64  --num-layers 1 --batch-size 512 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model rnn  --dataset nn  --width 256 --num-layers 1 --batch-size 512 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model lstm --dataset nca --width 64  --num-layers 1 --batch-size 512 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model lstm --dataset nn  --width 64  --num-layers 1 --batch-size 256 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model gru  --dataset nca --width 128 --num-layers 1 --batch-size 512 --lr 1e-4 --num-epochs 3
    python -m $EXP2 --seed $s --model gru  --dataset nn  --width 64  --num-layers 1 --batch-size 128 --lr 1e-4 --num-epochs 3

    # report on the seeds done so far (|| true: a report error doesn't stop the trainings)
    python -m src.tests.exp2_collect_seeds --seeds $SEEDS || true
    python -m src.tests.exp2_tables || true     # add --trimmed for the table without the 5% worst predictions
    python -m src.tests.exp2_plots || true      # add --trimmed for the matching figures

done
