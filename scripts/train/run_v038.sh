#!/usr/bin/env bash
set -euo pipefail
stage=${1:-3-pilot}
run_id=${2:-E01-R01-26-11-30}
iterations=${3:-3000}
num_envs=${4:-256}
run_dir="logs/rsl_rl/pikachu_v038/tracking-flat/gmr-two-clips-e01/${stage}/${run_id}"
if [[ -e "$run_dir/config/run.json" ]]; then
  printf 'Run exists: %s\n' "$run_dir" >&2
  exit 1
fi
mkdir -p "$run_dir/tensorboard"
export WANDB_MODE=offline MUJOCO_GL=egl PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
uv run --frozen python src/supermimic/scripts/train.py \
  Mjlab-Tracking-Flat-Pikachu-V038-SuperMimic-GenCoord \
  --motion-file 'data/pikachu_v038/walk1_subject1.npz,data/pikachu_v038/dance1_subject1.npz' \
  --run-dir "$run_dir" --base-commit 5fb92297ab4fe3d86629d9f0c635334791bb0d5f \
  --spec-read "('spec/agent-defaults.md','spec/git-management.md','spec/model-import.md','spec/training-task.md','spec/training-environment.md','spec/experiment-logging.md','spec/evaluation-report.md','spec/video-recording.md','spec/templates/experiment-readme.md','spec/templates/run-readme.md')" \
  --env.seed 42 --num-envs "$num_envs" \
  --runner.actor-obs proprio --runner.history-length 1 --runner.buffer-size 256 \
  --runner.wm.batch-size 128 --runner.wm.num-batches 1 --runner.wm.horizon 8 \
  --runner.policy.batch-size 128 --runner.policy.horizon 32 \
  --runner.dynamics-hidden-dims '(256,256,256)' --runner.actor-hidden-dims '(256,128,64)' \
  --runner.replay-ratio 2 --runner.max-iterations "$iterations" \
  --runner.save-interval 500 --runner.log-interval 20 \
  --runner.wandb-project pikachu-v038-supermimic --runner.run-name "$run_id" \
  > "$run_dir/tensorboard/train.log" 2>&1 &
train_pid=$!
printf '%s\n' "$train_pid" > "$run_dir/config_process.pid"
set +e
wait "$train_pid"
train_status=$?
printf '%s\n' "$train_status" > "$run_dir/exit_code.txt"
exit "$train_status"
