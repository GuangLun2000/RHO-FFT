#!/bin/bash -l
# One HPC session on one Zenith node (8 x AMD MI355X, 128 cores): experiments/sat/hpc/launch.py with 3 runs per GPU.
#
#   sbatch --export=SESSION=hpc1,RUN=<session root>,CODE=<code dir> --time=02:00:00 \
#          --output=<project dir>/logs/%x-%j.out experiments/sat/hpc/zenith.sbatch
#
# Optional: PER_GPU (default 3), TUNED_FROM (hpc2: root of the hpc1 session), PREVIOUS (root of an earlier session
# whose runs this one repeats; the report compares them), W, PY, CACHE (paths below).
# Charge: 8 GPUs for the wall time of the job (the node is taken whole). Ask the research lead before a job of more
# than 4 GPU-hours on Zenith; the launcher's "plan" command prints the estimate.
#SBATCH -J rho-fft-hpc
#SBATCH -A CAM-P2-ZENITH-GPU
#SBATCH -p mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
set -u
module purge 2>/dev/null || true
W=${W:-/rds/project/rds-w5du0T8znkc/hc663/rho-fft}
CODE=${CODE:-$W/code}
PY=${PY:-$W/envs/rho-fft-rocm/bin/python}
CACHE=${CACHE:-$W/cache}
: "${SESSION:?SESSION is not set}" "${RUN:?RUN is not set}"
# Every cache a run may write stays in the project directory, never in home.
export HF_HOME="$W/tools/hf-home" TORCH_HOME="$W/tools/torch-home" XDG_CACHE_HOME="$W/tools/xdg-cache" \
       MIOPEN_USER_DB_PATH="$W/tools/miopen" MIOPEN_CUSTOM_CACHE_DIR="$W/tools/miopen" TRITON_CACHE_DIR="$W/tools/triton"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$RUN"
cd "$CODE"
echo "job ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); code $(git rev-parse --short HEAD 2>/dev/null); session $SESSION -> $RUN"
"$PY" experiments/sat/hpc/launch.py run --session "$SESSION" --root "$RUN" --cache-dir "$CACHE" \
      --gpus "${SLURM_GPUS_ON_NODE:-8}" --per-gpu "${PER_GPU:-3}" ${TUNED_FROM:+--tuned-from "$TUNED_FROM"} \
      ${PREVIOUS:+--previous-root "$PREVIOUS"}
echo "launcher exit code: $? at $(date -Is)"
