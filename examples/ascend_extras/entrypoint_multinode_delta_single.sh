#!/usr/bin/env bash
# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Single-command Volcano/k8s multi-node entrypoint for pure single-job
# disaggregated Delta-Sync experiments on Ascend 910B (NO NexScheduler).
#
# Every pod runs the EXACT SAME command.
# Default topology (3 nodes x 8 NPUs = 24 cards, Qwen3-30B-A3B):
#   - Node 0..TRAIN_NODES-1 : FSDP2 training (`verl_train`, default 2 nodes = 16 NPUs)
#   - Node TRAIN_NODES..    : standalone vLLM-Ascend rollout (`verl_rollout`, default 1 node = 8 NPUs)
#
# Example (3 nodes x 8 NPUs):
#   ENABLE_DELTA=False BW_MBPS=0 STEPS=5 OUT_DIR=/root/work/exp/delta_30b_full_10g \
#     bash /root/work/wxt/verl-delta/examples/ascend_extras/entrypoint_multinode_delta_single.sh
#
#   ENABLE_DELTA=True DELTA_CODEC=tile_uint16 CROSSDC_ENCODE_WORKERS=2 CROSSDC_DECODE_WORKERS=2 \
#     BW_MBPS=0 STEPS=5 OUT_DIR=/root/work/exp/delta_30b_tile16_10g \
#     bash /root/work/wxt/verl-delta/examples/ascend_extras/entrypoint_multinode_delta_single.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_DIR="${VERL_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_BASE="${MODEL_BASE:-/root/work}"
DATA_BASE="${DATA_BASE:-/root/work/JinLiangyao}"
MODEL_PATH="${MODEL_PATH:-${MODEL_BASE}/models/Qwen3-30B-A3B}"
TRAIN_FILE="${TRAIN_FILE:-${DATA_BASE}/datas/DAPO-Math-17k-Processed/processed/train-00000-of-00001.parquet}"
VAL_FILE="${VAL_FILE:-${DATA_BASE}/datas/M2PO-main/data/math500/test.parquet}"

# Fallback dataset paths if DATA_BASE path is absent on some host
if [[ ! -e "${TRAIN_FILE}" ]]; then
  for _cand in \
    "${MODEL_BASE}/datas/DAPO-Math-17k-Processed/processed/train-00000-of-00001.parquet" \
    "${MODEL_BASE}/data/math/train.parquet" \
    "${MODEL_BASE}/data/gsm8k_train_verl.parquet"; do
    if [[ -e "${_cand}" ]]; then
      TRAIN_FILE="${_cand}"
      break
    fi
  done
fi
if [[ ! -e "${VAL_FILE}" ]]; then
  for _cand in \
    "${MODEL_BASE}/datas/M2PO-main/data/math500/test.parquet" \
    "${MODEL_BASE}/data/gsm8k_test_verl.parquet"; do
    if [[ -e "${_cand}" ]]; then
      VAL_FILE="${_cand}"
      break
    fi
  done
fi

# Topology & training knobs
NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
ROLLOUT_NPUS_PER_NODE="${ROLLOUT_NPUS_PER_NODE:-${NPUS_PER_NODE}}"
TRAIN_NODES="${TRAIN_NODES:-2}"
ROLLOUT_NODES="${ROLLOUT_NODES:-1}"
ROLLOUT_TP="${ROLLOUT_TP:-4}"
STEPS="${STEPS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MICRO_BSZ="${MICRO_BSZ:-2}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESP="${MAX_RESP:-4096}"
ROLLOUT_N="${ROLLOUT_N:-8}"
ENABLE_THINKING="${ENABLE_THINKING:-False}"
PPO_MAX_TOKEN_LEN="${PPO_MAX_TOKEN_LEN:-16384}"
CPUS_PER_RAY="${CPUS_PER_RAY:-48}"
RAY_PORT="${RAY_PORT:-6401}"

# Cross-DC HTTP & Delta-Sync knobs
FORWARD_MODE="${FORWARD_MODE:-tree}"
ENABLE_DELTA="${ENABLE_DELTA:-False}"
DELTA_CODEC="${DELTA_CODEC:-tile_uint16}"
NUM_SENDERS="${NUM_SENDERS:-1}"
BW_MBPS="${BW_MBPS:-0.0}"
BUCKET_MB="${BUCKET_MB:-256}"
CROSSDC_PROFILE="${CROSSDC_PROFILE:-True}"
CROSSDC_COUNT_CHANGES="${CROSSDC_COUNT_CHANGES:-False}"
if [[ "${ENABLE_DELTA}" == "True" && "${DELTA_CODEC}" == "tile_uint16" ]]; then
  CROSSDC_ENCODE_WORKERS="${CROSSDC_ENCODE_WORKERS:-2}"
  CROSSDC_DECODE_WORKERS="${CROSSDC_DECODE_WORKERS:-2}"
else
  CROSSDC_ENCODE_WORKERS=1
  CROSSDC_DECODE_WORKERS=1
fi

TAG_MODE="$([[ "${ENABLE_DELTA}" == "True" ]] && echo "delta_${DELTA_CODEC}" || echo "full")"
EXP_TAG="${EXP_TAG:-single_30b_${TAG_MODE}_bw${BW_MBPS}_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-/root/work/exp/${EXP_TAG}}"

export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=disabled
export NO_PROXY="localhost,127.0.0.1,${MASTER_ADDR:-},${NO_PROXY:-}"
export no_proxy="localhost,127.0.0.1,${MASTER_ADDR:-},${no_proxy:-}"

HOST="$(hostname)"
NODE_RANK_GLOBAL="${RANK:-0}"

discover_worker_hosts() {
  local key val
  for key in $(compgen -v | grep -E '^VC_WORKER_.*_HOSTS$' | sort || true); do
    val="${!key:-}"
    if [[ -n "${val}" ]]; then
      tr ',' '\n' <<< "${val}" | sed '/^[[:space:]]*$/d'
      return
    fi
  done
}

WORKER_HOSTS=()
while IFS= read -r _h; do
  [[ -n "${_h}" ]] && WORKER_HOSTS+=("${_h}")
done < <(discover_worker_hosts || true)

NODES=( "${MASTER_ADDR:-${HOST}}" "${WORKER_HOSTS[@]}" )
TOTAL_NODES="${#NODES[@]}"
NEEDED_NODES=$(( TRAIN_NODES + ROLLOUT_NODES ))
if [[ "${TOTAL_NODES}" -lt "${NEEDED_NODES}" ]]; then
  echo "[delta-single][FATAL] Need ${NEEDED_NODES} nodes (train=${TRAIN_NODES}+rollout=${ROLLOUT_NODES}), got ${TOTAL_NODES}: ${NODES[*]}" >&2
  exit 1
fi

for _n in "${NODES[@]}"; do
  export NO_PROXY="${_n},${NO_PROXY}" no_proxy="${_n},${no_proxy}"
  _ip="$(python3 -c "import socket,sys; print(socket.gethostbyname(sys.argv[1]))" "${_n}" 2>/dev/null || true)"
  if [[ -n "${_ip}" ]]; then
    export NO_PROXY="${_ip},${NO_PROXY}" no_proxy="${_ip},${no_proxy}"
  fi
done

NODE_INDEX="${NODE_RANK_GLOBAL}"
if [[ "${HOST}" == "${NODES[0]}" || "${HOST}." == "${NODES[0]}."* || "${NODES[0]}" == "${HOST}."* ]]; then
  NODE_INDEX=0
else
  for _i in "${!NODES[@]}"; do
    _cand="${NODES[${_i}]}"
    if [[ "${_cand}" == "${HOST}" || "${_cand}" == "${HOST}."* ]]; then
      NODE_INDEX="${_i}"
      break
    fi
  done
fi

if [[ "${NODE_INDEX}" -eq 0 ]]; then
  MY_ROLE="train:head"
elif [[ "${NODE_INDEX}" -lt "${TRAIN_NODES}" ]]; then
  MY_ROLE="train:worker"
elif [[ "${NODE_INDEX}" -lt "${NEEDED_NODES}" ]]; then
  MY_ROLE="rollout:worker"
else
  echo "[delta-single] Node ${NODE_INDEX} (${HOST}) idle (NEEDED_NODES=${NEEDED_NODES}); exiting 0."
  exit 0
fi

is_ipv4() {
  [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]
}

get_self_ip() {
  python3 - "${1:-}" <<'PY' 2>/dev/null || true
import socket, subprocess, sys
peer = sys.argv[1]
try:
    hn = socket.gethostname()
    for cand in (hn, hn.split(".", 1)[0]):
        ip = socket.gethostbyname(cand)
        if ip and not ip.startswith("127."):
            print(ip)
            raise SystemExit(0)
except SystemExit:
    raise
except Exception:
    pass
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = peer if (peer and all(ch.isdigit() or ch == "." for ch in peer)) else "10.0.0.1"
    s.connect((target, 80))
    ip = s.getsockname()[0]
    s.close()
    if ip and not ip.startswith("127."):
        print(ip)
        raise SystemExit(0)
except SystemExit:
    raise
except Exception:
    pass
try:
    for ip in subprocess.check_output(["hostname", "-I"], text=True).strip().split():
        if "." in ip and not ip.startswith("127."):
            print(ip)
            raise SystemExit(0)
except Exception:
    pass
PY
}

resolve_ip() {
  python3 - "$1" <<'PY' 2>/dev/null || echo "$1"
import socket, sys, time
h = sys.argv[1]
cands = [h] + ([h.split(".", 1)[0]] if "." in h else [])
for i in range(5):
    for c in cands:
        try:
            ip = socket.gethostbyname(c)
            if ip:
                print(ip)
                raise SystemExit(0)
        except Exception:
            pass
    if i < 4:
        time.sleep(1)
print(h)
PY
}

HEAD_IP="$(resolve_ip "${NODES[0]}")"
MY_IP="$(resolve_ip "${HOST}")"
if ! is_ipv4 "${MY_IP}"; then
  _self_fb="$(get_self_ip "${HEAD_IP}")"
  [[ -n "${_self_fb}" ]] && MY_IP="${_self_fb}"
fi
if ! is_ipv4 "${HEAD_IP}" && [[ "${NODE_INDEX}" -eq 0 ]] && is_ipv4 "${MY_IP}"; then
  HEAD_IP="${MY_IP}"
fi
export NO_PROXY="${MY_IP},${HEAD_IP},${NO_PROXY}" no_proxy="${MY_IP},${HEAD_IP},${no_proxy}"

echo "[delta-single] host=${HOST} idx=${NODE_INDEX}/${TOTAL_NODES} role=${MY_ROLE} ip=${MY_IP} head=${HEAD_IP}:${RAY_PORT}"
echo "[delta-single] verl=${VERL_DIR} model=${MODEL_PATH} train=${TRAIN_NODES}x${NPUS_PER_NODE} rollout=${ROLLOUT_NODES}x${NPUS_PER_NODE} tp=${ROLLOUT_TP}"
echo "[delta-single] delta=${ENABLE_DELTA} codec=${DELTA_CODEC} workers=${CROSSDC_ENCODE_WORKERS}:${CROSSDC_DECODE_WORKERS} bw=${BW_MBPS} bucket=${BUCKET_MB}MB count_changes=${CROSSDC_COUNT_CHANGES} steps=${STEPS} OUT_DIR=${OUT_DIR}"

# Switch into VERL_DIR before starting Ray so actors do not inherit `/` as cwd.
cd "${VERL_DIR}"
python3 - <<'PY'
import importlib.util, os, sys
spec = importlib.util.find_spec("vllm")
if spec is None or spec.origin is None:
    print(
        f"[delta-single][FATAL] vllm resolved to invalid/namespace package: "
        f"spec={spec!r} cwd={os.getcwd()!r}",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"[delta-single] vllm check ok: origin={spec.origin} cwd={os.getcwd()}")
PY

RAY_ENV=(
  env
  "PYTHONPATH=${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  "MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}"
)
if [[ -n "${MALLOC_MMAP_THRESHOLD_:-}" ]]; then
  RAY_ENV+=("MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_}")
fi
RAY_TMP="/tmp/ray_delta_single_$$"
mkdir -p "${RAY_TMP}"
ray stop --force >/dev/null 2>&1 || true

wait_for_port() {
  local host="$1" port="$2" timeout="${3:-600}" waited=0
  while true; do
    if python3 -c "import socket,sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=2); s.close()" "${host}" "${port}" 2>/dev/null; then
      return 0
    fi
    if (( waited >= timeout )); then
      echo "[delta-single][FATAL] Timed out waiting for ${host}:${port}" >&2
      exit 1
    fi
    sleep 3
    waited=$((waited + 3))
  done
}

run_ray_block() {
  local t0 rc elapsed
  t0=$(date +%s)
  trap 'echo "[delta-single] role=${MY_ROLE} caught signal; stopping Ray and exiting 0"; ray stop --force >/dev/null 2>&1 || true; exit 0' TERM INT
  rc=0
  "$@" || rc=$?
  elapsed=$(( $(date +%s) - t0 ))
  if [[ "${rc}" -eq 0 || "${elapsed}" -ge 30 ]]; then
    exit 0
  fi
  echo "[delta-single][FATAL] role=${MY_ROLE} ray exited rc=${rc} after ${elapsed}s" >&2
  exit "${rc}"
}

if [[ "${MY_ROLE}" == "train:worker" ]]; then
  wait_for_port "${HEAD_IP}" "${RAY_PORT}" 600
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_IP}:${RAY_PORT}" --node-ip-address="${MY_IP}" \
    --temp-dir="${RAY_TMP}" --num-cpus="${CPUS_PER_RAY}" \
    --resources="{\"verl_train\": ${NPUS_PER_NODE}}" --block
fi

if [[ "${MY_ROLE}" == "rollout:worker" ]]; then
  wait_for_port "${HEAD_IP}" "${RAY_PORT}" 600
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_IP}:${RAY_PORT}" --node-ip-address="${MY_IP}" \
    --temp-dir="${RAY_TMP}" --num-cpus="${CPUS_PER_RAY}" \
    --resources="{\"verl_rollout\": ${NPUS_PER_NODE}}" --block
fi

# Master (Node 0): start Ray head, wait for all nodes, run pure verl separate_async
mkdir -p "${OUT_DIR}"
for _path_spec in "TRAIN_FILE:${TRAIN_FILE}" "VAL_FILE:${VAL_FILE}"; do
  _name="${_path_spec%%:*}"
  _path="${_path_spec#*:}"
  if [[ ! -e "${_path}" ]]; then
    echo "[delta-single][FATAL] Missing ${_name}: ${_path}" >&2
    exit 1
  fi
done

trap 'echo "[delta-single] Stopping Ray ..."; ray stop --force >/dev/null 2>&1 || true' EXIT

"${RAY_ENV[@]}" ray start --head --node-ip-address="${MY_IP}" --port="${RAY_PORT}" \
  --temp-dir="${RAY_TMP}" --include-dashboard=false --num-cpus="${CPUS_PER_RAY}" \
  --resources="{\"verl_train\": ${NPUS_PER_NODE}}" >/dev/null

NEED_TRAIN=$(( TRAIN_NODES * NPUS_PER_NODE ))
NEED_ROLLOUT=$(( ROLLOUT_NODES * NPUS_PER_NODE ))
waited=0
while true; do
  status="$(RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}" python3 - "${HEAD_IP}:${RAY_PORT}" "${NEEDED_NODES}" "${NEED_TRAIN}" "${NEED_ROLLOUT}" <<'PY' 2>&1 || true
import sys, ray
addr, nn, nt, nr = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
ray.init(address=addr, ignore_reinit_error=True)
try:
    alive = sum(1 for n in ray.nodes() if n.get("Alive"))
    res = ray.cluster_resources()
    ok = alive >= nn and res.get("verl_train", 0) >= nt and res.get("verl_rollout", 0) >= nr
    print(f"OK:{alive}" if ok else f"WAIT:nodes={alive}/{nn},train={res.get('verl_train',0)}/{nt},rollout={res.get('verl_rollout',0)}/{nr}")
finally:
    ray.shutdown()
PY
)"
  last="$(printf '%s\n' "${status}" | tail -n1)"
  if [[ "${last}" == OK:* ]]; then
    echo "[delta-single] Ray ready: ${last}"
    break
  fi
  if (( waited % 15 == 0 )); then
    echo "[delta-single] Waiting for Ray: ${last}"
  fi
  if (( waited >= 600 )); then
    echo "[delta-single][FATAL] Ray not ready after 600s: ${status}" >&2
    exit 1
  fi
  sleep 3
  waited=$((waited + 3))
done

RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}" \
VERL_TRAIN_NODE_RESOURCE="verl_train" \
VERL_ROLLOUT_NODE_RESOURCE="verl_rollout" \
PYTHONPATH="${VERL_DIR}:${PYTHONPATH:-}" \
python3 -m verl.trainer.main_ppo \
  trainer.use_v1=True \
  trainer.v1.trainer_mode=separate_async \
  actor_rollout_ref.hybrid_engine=False \
  trainer.n_gpus_per_node="${NPUS_PER_NODE}" \
  trainer.nnodes="${TRAIN_NODES}" \
  actor_rollout_ref.rollout.n_gpus_per_node="${ROLLOUT_NPUS_PER_NODE}" \
  actor_rollout_ref.rollout.nnodes="${ROLLOUT_NODES}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.checkpoint_engine.backend=crossdc_http \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${BUCKET_MB}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.forward_mode="${FORWARD_MODE}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.enable_delta="${ENABLE_DELTA}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.delta_codec="${DELTA_CODEC}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.profile="${CROSSDC_PROFILE}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.count_changes="${CROSSDC_COUNT_CHANGES}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.encode_workers="${CROSSDC_ENCODE_WORKERS}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.decode_workers="${CROSSDC_DECODE_WORKERS}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.num_senders="${NUM_SENDERS}" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.profile_csv="${OUT_DIR}/sync.csv" \
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.bandwidth_limit_mbps="${BW_MBPS}" \
  ray_kwargs.ray_init.address="${HEAD_IP}:${RAY_PORT}" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_batch_size="${BATCH_SIZE}" \
  data.max_prompt_length="${MAX_PROMPT_LEN}" \
  data.max_response_length="${MAX_RESP}" \
  +data.apply_chat_template_kwargs.enable_thinking="${ENABLE_THINKING}" \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=bf16 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=bf16 \
  +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="${BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BSZ}" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN}" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.strategy=fsdp2 \
  actor_rollout_ref.ref.use_torch_compile=False \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.v1.separate_async.parameter_sync_step=1 \
  trainer.v1.separate_async.num_warmup_batches=1 \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
  trainer.logger='["console"]' \
  trainer.project_name="verl_delta_single" \
  trainer.experiment_name="${EXP_TAG}" \
  trainer.val_before_train=False \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${STEPS}" \
  trainer.device=npu \
  2>&1 | tee "${OUT_DIR}/train.log"
