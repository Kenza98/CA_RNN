#!/bin/bash
#SBATCH --job-name=exp2_multiseed
#SBATCH --array=0-159%20
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=lovelace
#SBATCH --gres=gpu:1
#SBATCH --output=src/train/slurm/runs/exp2_multiseed_%A_%a.out
#SBATCH --error=src/train/slurm/runs/exp2_multiseed_%A_%a.err

# Experiment 2, multi-seed runs: 4 models x 2 datasets x 20 seeds = 160 array tasks
# (at most 20 at a time), each training one model with its best Optuna hyperparameters
# and scoring it on the test set. Submit from the repo root:
#   mkdir -p src/train/slurm/runs && sbatch src/train/slurm/exp2_multiseed.slurm

# Hyperparameters and epochs: src/train/exp2_best_hparams.json. Finished runs are skipped,
# so resubmitting the same array only redoes the ones that failed or timed out.

# Afterwards, merge the per-seed results:
#   python -m src.tests.exp2_collect_seeds --data-tag 3y_tau6 --seeds 3 5 7 11 13 17 19 23 29 31 41 43 47 53 61 71 73 79 83 89

source ~/.bashrc
conda activate carnn_venv
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

MODELS=(ffnn rnn lstm gru)
DATASETS=(nca nn)
SEEDS=(3 5 7 11 13 17 19 23 29 31 41 43 47 53 61 71 73 79 83 89)   # the first 20 regular primes (Kummer)
N_SEEDS=${#SEEDS[@]}   #number of seeds in the array
DATA_TAG=3y_tau6        #plain string, experiment-1 data (3 years of training data, tau=6)

i=$SLURM_ARRAY_TASK_ID  #shorter name
SEED=${SEEDS[$(( i % N_SEEDS ))]}
COMBO=$(( i / N_SEEDS ))                      # 0..7
MODEL=${MODELS[$(( COMBO / ${#DATASETS[@]} ))]}
DATASET=${DATASETS[$(( COMBO % ${#DATASETS[@]} ))]}

echo "Job $SLURM_ARRAY_JOB_ID task $i | model=$MODEL | dataset=$DATASET | seed=$SEED | data=$DATA_TAG"

python -m src.train.exp2_multiseed \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --seed "$SEED" \
    --data-tag "$DATA_TAG" \
    --hparams src/train/exp2_best_hparams.json \
    --num-workers 4 \
    --use-gpu
