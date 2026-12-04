#!/bin/bash -l
# One HPC session on one Zenith node (8 x AMD MI355X, 128 cores): experiments/sat/hpc/launch.py with 3 runs per GPU.
#
#   sbatch --export=SESSION=hpc1,RUN=<session root>,CODE=<code dir> --time=03:00:00 \
#          --output=<project dir>/logs/%x-%j.out experiments/sat/hpc/zenith.sbatch
#
# Optional: PER_GPU (default 3), ONLY (run labels joined by "+": sbatch --export splits its own list at commas),
# TUNED_FROM (hpc2: root of the hpc1 session),
# PREVIOUS (root of an earlier session whose runs this one repeats; the report compares them), W, ENV, CACHE.
# A smaller pre-flight on one GPU: sbatch --gres=gpu:1 -c 16 --export=...,ONLY=<labels> ... (the options override
# the lines below). Charge: GPUs x wall time. Ask the research lead before a job of more than 4 GPU-hours on Zenith;
# the launcher's "plan" command prints the estimate.
#SBATCH -J rho-fft-hpc
#SBATCH -A CAM-P2-ZENITH-GPU
#SBATCH -p mi355x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH --gres=gpu:8
#SBATCH --time=03:00:00
#SBATCH --mail-type=NONE
set -u
module purge 2>/dev/null || true
W=${W:-/rds/project/rds-w5du0T8znkc/hc663/rho-fft}
CODE=${CODE:-$W/code}
ENV=${ENV:-$W/envs/rho-fft-rocm}
CACHE=${CACHE:-$W/cache}
: "${SESSION:?SESSION is not set}" "${RUN:?RUN is not set}"
# Every cache a run may write stays in the project directory, never in home.
export HF_HOME="$W/tools/hf-home" TORCH_HOME="$W/tools/torch-home" XDG_CACHE_HOME="$W/tools/xdg-cache" \
       MIOPEN_USER_DB_PATH="$W/tools/miopen" MIOPEN_CUSTOM_CACHE_DIR="$W/tools/miopen" TRITON_CACHE_DIR="$W/tools/triton"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$RUN"
cd "$CODE"
echo "job ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); code $(git rev-parse --short HEAD 2>/dev/null); session $SESSION -> $RUN; gpus ${SLURM_GPUS_ON_NODE:-?}"
# 1. The Python environment and the data cache go into node memory first: one parallel pass over the project
#    storage instead of every worker reading torch's libraries from it at about 67 MB/s (see stage.py).
STAGE=/dev/shm/rho-fft-${SLURM_JOB_ID:-$$}
trap 'rm -rf "$STAGE"' EXIT
/usr/bin/python3.11 experiments/sat/hpc/stage.py --threads 32 "$ENV" "$STAGE/env" "$CACHE" "$STAGE/cache" || { echo "staging failed"; exit 1; }
# 2. The session.
"$STAGE/env/bin/python" experiments/sat/hpc/launch.py run --session "$SESSION" --root "$RUN" --cache-dir "$STAGE/cache" \
      --gpus "${SLURM_GPUS_ON_NODE:-8}" --per-gpu "${PER_GPU:-3}" ${TUNED_FROM:+--tuned-from "$TUNED_FROM"} \
      ${PREVIOUS:+--previous-root "$PREVIOUS"} ${ONLY:+--only "${ONLY//+/,}"}
code=$?
# 3. Files the runs created in the cache (partitions, token caches) go back to the project storage for later jobs.
rsync -a "$STAGE/cache/sat/" "$CACHE/sat/" && echo "cache files created in this job copied back"
echo "launcher exit code: $code at $(date -Is)"
exit $code
