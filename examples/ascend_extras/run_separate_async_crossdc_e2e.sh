#!/usr/bin/env bash
# End-to-end disaggregated Cross-DC GRPO verification on a single 8-NPU node:
#   - NexScheduler multi-pool PhaseCoordinator (train=4 NPUs, wan=1 link slot)
#   - verl V1 trainer_mode=nexscheduler_separate_async (hybrid_engine=False)
#   - 4 NPUs FSDP training + 4 NPUs standalone vLLM rollout (TP=2, 2 replicas)
#   - Zero-disk CrossDCHttpCheckpointEngine (backend=crossdc_http, forward_mode=tree)
#
# Optional env overrides:
#   ENABLE_DELTA=True DELTA_CODEC=sparse_element BW_MBPS=0 STEPS=5 bash ...
set -euo pipefail

VERL_DIR="${VERL_DIR:-/root/work/wxt/verl-crossdc}"
SCHED_DIR="${SCHED_DIR:-/root/work/wxt/nexscheduler-crossdc}"
MODEL_PATH="${MODEL_PATH:-/root/work/models/Qwen3-0.6B}"
TRAIN_FILE="${TRAIN_FILE:-/root/work/data/gsm8k_train_verl.parquet}"
VAL_FILE="${VAL_FILE:-/root/work/data/gsm8k_test_verl.parquet}"
STEPS="${STEPS:-5}"
SCHED_PORT="${SCHED_PORT:-8092}"
FORWARD_MODE="${FORWARD_MODE:-tree}"
ENABLE_DELTA="${ENABLE_DELTA:-False}"
DELTA_CODEC="${DELTA_CODEC:-overwrite_zlib}"
BW_MBPS="${BW_MBPS:-0.0}"
CROSSDC_PROFILE="${CROSSDC_PROFILE:-False}"
OUT_DIR="${OUT_DIR:-/root/work/exp/verl_sep_async_crossdc_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${OUT_DIR}"

export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=disabled

echo "[sep-async-e2e] OUT_DIR=${OUT_DIR}"
echo "[sep-async-e2e] backend=crossdc_http forward=${FORWARD_MODE} delta=${ENABLE_DELTA} codec=${DELTA_CODEC} bw=${BW_MBPS}Mbps steps=${STEPS}"

# 1) Start NexScheduler with multi-pool PhaseCoordinator
pkill -f "src\.api\.api_server.*--port ${SCHED_PORT}" 2>/dev/null || true
sleep 1
(
  cd "${SCHED_DIR}"
  exec env \
    NEXSCHEDULER_USE_SHAREGROUP=1 \
    NEXSCHEDULER_PHASE_POOL_GPUS=4 \
    NEXSCHEDULER_HRRS_SWITCH_COST_WEIGHT=1.0 \
    python3 -m src.api.api_server --host 127.0.0.1 --port "${SCHED_PORT}"
) > "${OUT_DIR}/scheduler.log" 2>&1 &
SCHED_PID=$!

cleanup() {
  echo "[sep-async-e2e] Stopping NexScheduler (pid=${SCHED_PID}) and Ray"
  kill "${SCHED_PID}" 2>/dev/null || true
  ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

for i in $(seq 1 60); do
  if curl -fsS --noproxy '*' "http://127.0.0.1:${SCHED_PORT}/health" >/dev/null 2>&1; then
    echo "[sep-async-e2e] NexScheduler healthy after ${i}s"
    break
  fi
  sleep 1
done

# Configure explicit multi-pool capacities: train=4 NPUs, wan=1 cross-DC link slot
curl -fsS --noproxy '*' -X POST "http://127.0.0.1:${SCHED_PORT}/phase/configure" \
  -H "Content-Type: application/json" \
  -d '{"total_gpus": 4, "pools": {"train": 4, "wan": 1}, "switch_cost_weight": 1.0, "reset": true}' \
  | tee "${OUT_DIR}/configure.json"
echo ""

# 2) Run disaggregated 4-NPU trainer + 4-NPU standalone rollout
ray stop --force >/dev/null 2>&1 || true
cd "${VERL_DIR}"

NEXSCHEDULER_URL="http://127.0.0.1:${SCHED_PORT}" \
NEXSCHEDULER_JOB_ID="crossdc-sep-async-06b" \
NEXSCHEDULER_PHASE_GPUS=4 \
NEXSCHEDULER_TRAIN_POOL="train" \
NEXSCHEDULER_WAN_POOL="wan" \
NEXSCHEDULER_WAN_SLOTS=1 \
NEXSCHEDULER_WINDOW_POLICY="off_policy" \
NEXSCHEDULER_MODEL_HINT="Qwen3-0.6B" \
python3 -m verl.trainer.main_ppo \
  trainer.use_v1=True \
  trainer.v1.trainer_mode=nexscheduler_separate_async \
  actor_rollout_ref.hybrid_engine=False \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  actor_rollout_ref.rollout.n_gpus_per_node=4 \
  actor_rollout_ref.rollout.nnodes=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.checkpoint_engine.backend=crossdc_http \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.forward_mode="${FORWARD_MODE}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.enable_delta="${ENABLE_DELTA}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.delta_codec="${DELTA_CODEC}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.profile="${CROSSDC_PROFILE}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.count_changes="${CROSSDC_COUNT_CHANGES:-False}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.encode_workers="${CROSSDC_ENCODE_WORKERS:-1}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.decode_workers="${CROSSDC_DECODE_WORKERS:-1}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.profile_csv="${OUT_DIR}/sync.csv" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.bandwidth_limit_mbps="${BW_MBPS}" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_batch_size=16 \
  data.max_prompt_length=512 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.v1.separate_async.parameter_sync_step=1 \
  trainer.v1.separate_async.num_warmup_batches=1 \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
  trainer.logger='["console"]' \
  trainer.project_name='verl_crossdc_sep_async' \
  trainer.experiment_name='qwen3_06b_crossdc_http' \
  trainer.val_before_train=False \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${STEPS}" \
  trainer.device=npu \
  2>&1 | tee "${OUT_DIR}/train.log"

# 3) Dump NexScheduler multi-pool timeline
curl -fsS --noproxy '*' "http://127.0.0.1:${SCHED_PORT}/phase/timeline" > "${OUT_DIR}/phase_timeline.json"
python3 - "${OUT_DIR}/phase_timeline.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("\n=== Multi-Pool Status ===", d.get("pools"), "free=", d.get("free_pools"))
print("=== JobTraces ===", json.dumps(d.get("job_traces", {}), indent=2))
grants = [e for e in d.get("events", []) if e.get("event") == "PHASE_GRANTED"]
print(f"\n=== Phase Grant Sequence ({len(grants)} grants) ===")
for i, e in enumerate(grants, 1):
    print(f"{i:2d}. t={e['rel_s']:6.1f}s  pool={e.get('pool','default'):6s}  {e['job_id']}  step={e['step']}  phase={e['phase']:11s}  wait={e['wait_s']:5.2f}s  hrrs={e['hrrs_score']:6.3f}")
PY
