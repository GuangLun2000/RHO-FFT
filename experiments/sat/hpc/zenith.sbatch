#!/bin/bash -l
# One HPC session on one Zenith node (8 x AMD MI355X, 128 cores): experiments/sat/hpc/launch.py with 3 runs per GPU.
#
#   sbatch --export=SESSION=hpc1,RUN=<session root>,BUNDLE=<git bundle of the code> --time=03:00:00 \
#          --output=<project dir>/logs/%x-%j.out experiments/sat/hpc/zenith.sbatch
#
# Several nodes: sbatch --array=0-<n-1> --export=...,SHARDS=<n> (one node per shard; the shards split the runs).
# Optional: PER_GPU (default 3), ONLY (run labels joined by "+": sbatch --export splits its own list at commas),
# TUNED_FROM (hpc2: root of the hpc1 session), PREVIOUS (root of an earlier session whose runs this one repeats; the
# report compares them), W, WHEELS, UV, CACHE. A pre-flight on one GPU: sbatch --gres=gpu:1 -c 16 --export=...,ONLY=...
# (the options override the lines below). Charge: GPUs x wall time; ask the research lead before a job of more than
# 4 GPU-hours on Zenith (the launcher's "plan" command prints the estimate).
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
BUNDLE=${BUNDLE:-$W/code.bundle}
WHEELS=${WHEELS:-$W/wheels}
UV=${UV:-$W/tools/uv}
CACHE=${CACHE:-$W/cache}
: "${SESSION:?SESSION is not set}" "${RUN:?RUN is not set}"
# Every cache a run may write stays in the project directory, never in home.
export HF_HOME="$W/tools/hf-home" TORCH_HOME="$W/tools/torch-home" XDG_CACHE_HOME="$W/tools/xdg-cache" \
       MIOPEN_USER_DB_PATH="$W/tools/miopen" MIOPEN_CUSTOM_CACHE_DIR="$W/tools/miopen" TRITON_CACHE_DIR="$W/tools/triton"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$RUN"
echo "job ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); session $SESSION -> $RUN; gpus ${SLURM_GPUS_ON_NODE:-?}"
# 1. Code, Python environment and data cache go into node memory first. On the project storage every file lookup
#    is slow (about 150 ms per file on 2026-12-04; importing torch from an environment there took minutes per
#    process, and three processes at once did not finish in twelve minutes). So nothing with many small files is
#    read from it: the code comes from one git bundle, the environment is installed from a folder of wheels (one
#    large file per package, the exact versions of the environment of 2026-12-04), and the cache, which has few
#    and large files, is copied in parallel (stage.py).
STAGE=/dev/shm/rho-fft-${SLURM_JOB_ID:-$$}
mkdir -p "$STAGE"
trap 'rm -rf "$STAGE"' EXIT
started=$(date +%s)
git clone -q "$BUNDLE" "$STAGE/code" || { echo "cloning $BUNDLE failed"; exit 1; }
cd "$STAGE/code"
echo "code $(git rev-parse --short HEAD) from $BUNDLE ($(( $(date +%s) - started )) s)"
"$UV" venv -q "$STAGE/env" --python /usr/bin/python3.11 \
  && UV_CACHE_DIR="$STAGE/uv-cache" UV_LINK_MODE=copy "$UV" pip install -q --python "$STAGE/env/bin/python" --offline --no-index --no-deps \
       --find-links "$WHEELS" -r "$WHEELS/requirements.txt" || { echo "installing the environment from $WHEELS failed"; exit 1; }
echo "environment installed from $WHEELS ($(( $(date +%s) - started )) s)"
/usr/bin/python3.11 experiments/sat/hpc/stage.py --threads 32 "$CACHE" "$STAGE/cache" || { echo "staging the cache failed"; exit 1; }
rm -rf "$STAGE/uv-cache"
echo "code, environment and cache in memory after $(( $(date +%s) - started )) s"
# 2. The session. SESSION=selfcheck runs the correctness checks on the real models instead (gate G0, brief E0-a
#    items 2 to 5: experiments/sat/e0/e0.py, stage selfcheck); one GPU is enough for it.
if [ "$SESSION" = "selfcheck" ]; then
  "$STAGE/env/bin/python" experiments/sat/e0/e0.py selfcheck --root "$RUN" --cache-dir "$STAGE/cache" --device cuda
  code=$?
  rsync -a "$STAGE/cache/sat/" "$CACHE/sat/"
  echo "self-check exit code: $code at $(date -Is)"
  exit $code
fi
# SESSION=bench measures the cost of one participation of every kind (ho_fl.sat.bench): one task per GPU, each alone
# on its GPU, outputs under $RUN/<task>. BENCH_TASKS picks the tasks ("t1+t3"; default all three); give the job one
# GPU and 16 cores per task.
if [ "$SESSION" = "bench" ]; then
  tasks=${BENCH_TASKS:-t1+t2+t3}
  pids=() index=0
  for task in ${tasks//+/ }; do
    "$STAGE/env/bin/python" -m ho_fl.sat.bench --task "$task" --cache-dir "$STAGE/cache" --device "cuda:$index" \
        --output "$RUN/$task" > "$RUN/$task.log" 2>&1 &
    pids+=($!)
    echo "bench of $task on GPU $index (pid $!)"
    index=$((index + 1))
  done
  code=0
  for pid in "${pids[@]}"; do wait "$pid" || code=1; done
  for task in ${tasks//+/ }; do tail -3 "$RUN/$task.log"; done
  echo "bench exit code: $code at $(date -Is)"
  exit $code
fi
"$STAGE/env/bin/python" experiments/sat/hpc/launch.py run --session "$SESSION" --root "$RUN" --cache-dir "$STAGE/cache" \
      --gpus "${SLURM_GPUS_ON_NODE:-8}" --per-gpu "${PER_GPU:-3}" ${TUNED_FROM:+--tuned-from "$TUNED_FROM"} \
      ${PREVIOUS:+--previous-root "$PREVIOUS"} ${ONLY:+--only "${ONLY//+/,}"} \
      ${SHARDS:+--shard "${SLURM_ARRAY_TASK_ID:-0}/$SHARDS"}
code=$?
# 3. Files the runs created in the cache (partitions, token caches) go back to the project storage for later jobs.
rsync -a "$STAGE/cache/sat/" "$CACHE/sat/" && echo "cache files created in this job copied back"
echo "launcher exit code: $code at $(date -Is)"
exit $code
