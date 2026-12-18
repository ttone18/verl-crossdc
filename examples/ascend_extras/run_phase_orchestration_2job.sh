#!/usr/bin/env bash
# Plan A: 2-Job Step/Phase-level interleaving verification on a single 8-NPU node.
#
# - Starts NexScheduler API server with NEXSCHEDULER_USE_SHAREGROUP=1 and
#   NEXSCHEDULER_PHASE_POOL_GPUS=4 (logical shared 4-NPU phase budget).
# - Launches TWO real verl V1 GRPO training jobs concurrently:
#     * job-a: physical NPUs 0,1,2,3 (4 cards), 3 steps, Qwen3-0.6B
#     * job-b: physical NPUs 4,5,6,7 (4 cards), 3 steps, Qwen3-0.6B
# - Because each job requests gpu_count=4 per Phase (rollout / train / weight_sync)
#   and the shared pool budget is 4, NexScheduler arbitrates every single Phase
#   via ShareGroup + HRRS + JobTrace, allowing job-a and job-b to interleave at
#   Step/Phase boundaries instead of waiting for an entire job to finish.
# - Exports the complete Phase timeline JSON to ${OUT_DIR}/phase_timeline.json.

set -euo pipefail

VERL_DIR="${VERL_DIR:-/root/work/wxt/verl-crossdc}"
SCHED_DIR="${SCHED_DIR:-/root/work/wxt/nexscheduler-crossdc}"
MODEL_PATH="${MODEL_PATH:-/root/work/models/Qwen3-0.6B}"
TRAIN_FILE="${TRAIN_FILE:-/root/work/data/gsm8k_train_verl.parquet}"
VAL_FILE="${VAL_FILE:-/root/work/data/gsm8k_test_verl.parquet}"
STEPS="${STEPS:-3}"
SCHED_PORT="${SCHED_PORT:-8091}"
POOL_GPUS="${POOL_GPUS:-4}"
SWITCH_COST_WEIGHT="${SWITCH_COST_WEIGHT:-0.05}"
OUT_DIR="${OUT_DIR:-/root/work/exp/verl_phase_2job_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${OUT_DIR}"

export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=disabled

echo "[phase-demo] OUT_DIR=${OUT_DIR}"
echo "[phase-demo] Starting NexScheduler on :${SCHED_PORT} (pool=${POOL_GPUS} GPUs, switch_cost_weight=${SWITCH_COST_WEIGHT})"

(
  cd "${SCHED_DIR}"
  NEXSCHEDULER_USE_SHAREGROUP=1 \
  NEXSCHEDULER_PHASE_POOL_GPUS="${POOL_GPUS}" \
  NEXSCHEDULER_HRRS_SWITCH_COST_WEIGHT="${SWITCH_COST_WEIGHT}" \
  python3 -m src.api.api_server --host 127.0.0.1 --port "${SCHED_PORT}" --log-level INFO
) > "${OUT_DIR}/scheduler.log" 2>&1 &
SCHED_PID=$!

cleanup() {
  echo "[phase-demo] Stopping NexScheduler (pid=${SCHED_PID})"
  kill "${SCHED_PID}" 2>/dev/null || true
  wait "${SCHED_PID}" 2>/dev/null || true
}
trap cleanup EXIT

  # Wait for NexScheduler /health
for i in $(seq 1 60); do
  if curl -fsS --noproxy '*' "http://127.0.0.1:${SCHED_PORT}/health" >/dev/null 2>&1; then
    echo "[phase-demo] NexScheduler healthy after ${i}s"
    break
  fi
  if ! kill -0 "${SCHED_PID}" 2>/dev/null; then
    echo "[phase-demo][FATAL] NexScheduler exited early; tail scheduler.log:" >&2
    tail -40 "${OUT_DIR}/scheduler.log" >&2
    exit 1
  fi
  sleep 1
done

# Start ONE shared local Ray head across all 8 NPUs; each job connects to it in
# its own Ray namespace so placement groups partition the 8 NPUs cleanly (4+4)
# without two local ray.init() calls racing on the same dashboard/GCS ports or
# double-booking physical NPUs.
ray stop --force >/dev/null 2>&1 || true
RAY_PORT="${RAY_PORT:-6399}"
echo "[phase-demo] Starting shared Ray head on :${RAY_PORT} (8 NPUs)"
ray start --head --port="${RAY_PORT}" --include-dashboard=false --num-cpus=32 >/dev/null

cleanup() {
  echo "[phase-demo] Stopping NexScheduler (pid=${SCHED_PID}) and shared Ray"
  kill "${SCHED_PID}" 2>/dev/null || true
  wait "${SCHED_PID}" 2>/dev/null || true
  ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

launch_job() {
  local job_id="$1"
  echo "[phase-demo] Launching ${job_id} on shared Ray :${RAY_PORT} (4 NPUs, steps=${STEPS})"
  (
    cd "${VERL_DIR}"
    RAY_ADDRESS="127.0.0.1:${RAY_PORT}" \
    NEXSCHEDULER_URL="http://127.0.0.1:${SCHED_PORT}" \
    NEXSCHEDULER_JOB_ID="${job_id}" \
    NEXSCHEDULER_PHASE_GPUS=4 \
    NEXSCHEDULER_WINDOW_POLICY=on_policy \
    PYTHONPATH="${VERL_DIR}:${PYTHONPATH:-}" \
    python3 -m verl.trainer.main_ppo \
      trainer.v1.trainer_mode=nexscheduler_sync \
      +ray_kwargs.ray_init.address="127.0.0.1:${RAY_PORT}" \
      +ray_kwargs.ray_init.namespace="${job_id}" \
      algorithm.adv_estimator=grpo \
      algorithm.use_kl_in_reward=False \
      data.train_files="${TRAIN_FILE}" \
      data.val_files="${VAL_FILE}" \
      data.train_batch_size=16 \
      data.max_prompt_length=512 \
      data.max_response_length=512 \
      data.filter_overlong_prompts=True \
      data.truncation=error \
      actor_rollout_ref.model.path="${MODEL_PATH}" \
      actor_rollout_ref.model.enable_gradient_checkpointing=True \
      actor_rollout_ref.actor.optim.lr=1e-6 \
      actor_rollout_ref.actor.ppo_mini_batch_size=8 \
      actor_rollout_ref.actor.use_dynamic_bsz=True \
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
      actor_rollout_ref.actor.use_kl_loss=True \
      actor_rollout_ref.actor.kl_loss_coef=0.001 \
      actor_rollout_ref.actor.kl_loss_type=low_var_kl \
      actor_rollout_ref.actor.entropy_coeff=0 \
      actor_rollout_ref.actor.fsdp_config.param_offload=True \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
      actor_rollout_ref.rollout.n=4 \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
      actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
      actor_rollout_ref.ref.fsdp_config.param_offload=True \
      trainer.balance_batch=True \
      trainer.logger='["console"]' \
      trainer.project_name=verl_phase_orchestration \
      trainer.experiment_name="${job_id}" \
      trainer.n_gpus_per_node=4 \
      trainer.nnodes=1 \
      trainer.val_before_train=False \
      trainer.save_freq=-1 \
      trainer.test_freq=-1 \
      trainer.total_epochs=1 \
      trainer.total_training_steps="${STEPS}"
  ) > "${OUT_DIR}/${job_id}.log" 2>&1 &
  eval "${job_id//-/_}_PID=$!"
}

launch_job "job-a"
sleep 3
launch_job "job-b"

RC_A=0
RC_B=0
wait "${job_a_PID}" || RC_A=$?
wait "${job_b_PID}" || RC_B=$?

echo "[phase-demo] job-a exit=${RC_A}, job-b exit=${RC_B}"

# Export and summarize Phase timeline
curl -fsS --noproxy '*' "http://127.0.0.1:${SCHED_PORT}/phase/timeline" > "${OUT_DIR}/phase_timeline.json"

python3 - "${OUT_DIR}/phase_timeline.json" <<'PY'
import json, sys
tl = json.load(open(sys.argv[1]))
print("\n=== ShareGroups ===", tl["groups"])
print("=== JobTraces ===", json.dumps(tl["job_traces"], indent=2))
print("\n=== Phase Grant Sequence ===")
grants = [e for e in tl["events"] if e["event"] == "PHASE_GRANTED"]
for i, g in enumerate(grants, 1):
    print(
        f"{i:2d}. t={g['rel_s']:6.1f}s  {g['job_id']}  step={g['step']}  "
        f"phase={g['phase']:11s}  wait={g['wait_s']:6.2f}s  hrrs={g['hrrs_score']:7.3f}  "
        f"svc={g['service_time_s']:5.2f}s  sw={g['switch_cost']:4.1f}"
    )
queued = [e for e in tl["events"] if e["event"] == "PHASE_QUEUED"]
print(f"\nTotal grants={len(grants)}, queued_events={len(queued)}")
PY

if [[ "${RC_A}" -ne 0 || "${RC_B}" -ne 0 ]]; then
  echo "[phase-demo][FAIL] One or more jobs failed (job-a=${RC_A}, job-b=${RC_B})" >&2
  exit 1
fi
echo "[phase-demo][PASS] Both jobs completed with Phase-level orchestration! Logs in ${OUT_DIR}"
