#!/usr/bin/env bash
# Single-command Volcano/k8s multi-node entrypoint for Qwen3-30B-A3B cross-DC
# scheduling experiments on Ascend 910B (16/24/32+ cards, 8 cards per node).
#
# Every pod runs the EXACT SAME command; this script detects the platform node
# topology from MASTER_ADDR + VC_WORKER_*_HOSTS + RANK (same pattern as
# NexRL-ascend's launch_crossnode.sh) and launches:
#
#   RANK=0 (master):
#     1) Starts NexScheduler with multi-pool PhaseCoordinator + selected policy
#        (hrrs | fcfs | srpt) on :${SCHED_PORT}, waiting for /health and calling
#        /phase/configure.
#     2) Starts Ray cluster(s) or joins worker nodes and launches the concurrent
#        Qwen3-30B-A3B verl GRPO jobs according to EXP_MODE:
#
#   EXP_MODE:
#     - "shared" (Ours, default):
#         Two concurrent disaggregated jobs sharing the training pool & WAN link
#         slot via NexScheduler PhaseCoordinator:
#           * Job A (heavy math, DAPO-Math-17k, max_resp=4096, n=8)
#           * Job B (light/medium math, GSM8K, max_resp=2048, n=4)
#         Each job has its own standalone rollout Ray cluster (disjoint worker
#         nodes) and competes on NexScheduler's `train` + `wan` pools under
#         `SCHED_POLICY` (hrrs | fcfs | srpt).
#     - "split_exclusive" (TaaS §6.2 Split-Async baseline):
#         Each job exclusively occupies its own dedicated Ray cluster + nodes,
#         no cross-job training pool sharing (NEXSCHEDULER_URL unset).
#     - "job_serial" (Baseline: old job-level coarse queuing):
#         Runs Job A completely to exit before starting Job B on the same cluster.
#
#   RANK>=1 (workers):
#     Starts `ray start --address=...` joining the assigned Ray head for its
#     job/cluster and blocks until the head finishes (or Ray stops).
#
# Default 4-node TaaS-style shared-training-pool topology (SHARED_TRAIN_POOL=1):
#   - RANK 0,1 = Job A AND Job B training pool (16 cards total, both Ray-A and Ray-B)
#   - RANK 2   = Job A standalone vLLM rollout (8 cards, Ray-A only)
#   - RANK 3   = Job B standalone vLLM rollout (8 cards, Ray-B only)
#   Both jobs request TRAIN_GPUS_PER_JOB=16 against the same physical 16-card pool;
#   NexScheduler arbitrates train-phase leases so A/B alternate per step.
#
# Exclusive mode (SHARED_TRAIN_POOL=0) or EXP_MODE!=shared keeps one dedicated
# trainer node set per job: default is still 2 train + 1 rollout per job (6 nodes).
# Set TRAIN_NODES_PER_JOB=1 for a 4-node exclusive run.

set -euo pipefail

VERL_DIR="${VERL_DIR:-/root/work/wxt/verl-crossdc}"
SCHED_DIR="${SCHED_DIR:-/root/work/wxt/nexscheduler-crossdc}"
MODEL_BASE="${MODEL_BASE:-/root/work}"
DATA_BASE="${DATA_BASE:-/root/work/JinLiangyao}"
MODEL_PATH="${MODEL_PATH:-${MODEL_BASE}/models/Qwen3-30B-A3B}"

# Datasets: default to homogeneous DAPO-Math-17k for TaaS §6.2; set HOMOGENEOUS_WORKLOAD=0
# for asymmetric workload (Job A = DAPO-Math-17k long-tail, Job B = GSM8K/light math).
# Note on reward scales:
#   - train-00000-of-00001.parquet uses reward in {-1, 1} (matches math_dapo.py default).
#   - train-math-verify.parquet uses reward in {0, 1}; override TRAIN_FILE_A if desired
#     and confirm math_verify is enabled/installed in verl/utils/reward_score/__init__.py.
USER_TRAIN_FILE_B="${TRAIN_FILE_B:-}"
USER_VAL_FILE_B="${VAL_FILE_B:-}"
USER_MAX_RESP_B="${MAX_RESP_B:-}"
USER_ROLLOUT_N_B="${ROLLOUT_N_B:-}"
USER_TRAIN_FILE_C="${TRAIN_FILE_C:-}"
USER_VAL_FILE_C="${VAL_FILE_C:-}"
USER_MAX_RESP_C="${MAX_RESP_C:-}"
USER_ROLLOUT_N_C="${ROLLOUT_N_C:-}"
TRAIN_FILE_A="${TRAIN_FILE_A:-${DATA_BASE}/datas/DAPO-Math-17k-Processed/processed/train-00000-of-00001.parquet}"
VAL_FILE_A="${VAL_FILE_A:-${DATA_BASE}/datas/M2PO-main/data/math500/test.parquet}"
# Fallback dataset checks if DATA_BASE path is absent on some host
if [[ ! -e "${TRAIN_FILE_A}" ]]; then
  for _cand in \
    "${MODEL_BASE}/datas/DAPO-Math-17k-Processed/processed/train-00000-of-00001.parquet" \
    "${MODEL_BASE}/data/math/train.parquet"; do
    if [[ -e "${_cand}" ]]; then
      TRAIN_FILE_A="${_cand}"
      break
    fi
  done
fi
if [[ ! -e "${VAL_FILE_A}" ]]; then
  for _cand in \
    "${MODEL_BASE}/datas/M2PO-main/data/math500/test.parquet" \
    "${MODEL_BASE}/data/gsm8k_test_verl.parquet"; do
    if [[ -e "${_cand}" ]]; then
      VAL_FILE_A="${_cand}"
      break
    fi
  done
fi

# Experiment & scheduling knobs
EXP_MODE="${EXP_MODE:-shared}"                # shared | split_exclusive | job_serial
NUM_JOBS="${NUM_JOBS:-2}"                     # 2 (default 4-node shared / 6-node excl) or 3 (5-node shared)
SCHED_POLICY="${SCHED_POLICY:-hrrs}"          # hrrs | fcfs | srpt
SWITCH_COST_WEIGHT="${SWITCH_COST_WEIGHT:-1.0}"
STEPS_A="${STEPS_A:-20}"
STEPS_B="${STEPS_B:-20}"
STEPS_C="${STEPS_C:-20}"
SCHED_PORT="${SCHED_PORT:-8095}"
NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
if [[ "${NUM_JOBS}" != "2" && "${NUM_JOBS}" != "3" ]]; then
  echo "[multinode-30b][FATAL] NUM_JOBS must be 2 or 3, got ${NUM_JOBS}" >&2
  exit 1
fi

# Sync options (keep delta=False when benchmarking scheduling alone)
FORWARD_MODE="${FORWARD_MODE:-tree}"
ENABLE_DELTA="${ENABLE_DELTA:-False}"
DELTA_CODEC="${DELTA_CODEC:-overwrite_zlib}"
BW_MBPS="${BW_MBPS:-0.0}"

# Default 4-node TaaS §6.2 faithful shared-training-pool layout (SHARED_TRAIN_POOL=1):
#   - RANK 0..T-1: shared physical training pool (both Ray-A and Ray-B join with
#     resource `verl_train: 1`, total TRAIN_NODES_PER_JOB*8 cards).
#   - RANK T..T+R-1: Job A standalone vLLM rollout (Ray-A only, `verl_rollout: 1`).
#   - RANK T+R..T+2R-1: Job B standalone vLLM rollout (Ray-B only, `verl_rollout: 1`).
#   Default disables separate `wan` pool gating (WAN_POOL_SLOTS=0) and delta sync
#   (ENABLE_DELTA=False) and enables SYNC_HOLDS_TRAIN=1 so train/weight_sync/init
#   hand over the shared NPUs safely with explicit offload + empty_cache.
#
# Exclusive mode (SHARED_TRAIN_POOL=0 or EXP_MODE!=shared) keeps dedicated
# trainer nodes per job (6 nodes when T=2, R=1; 4 nodes when T=1, R=1).

# Default TaaS-faithful shared mode uses 4 nodes (2 shared train + 2 rollout).
if [[ "${EXP_MODE}" == "shared" ]]; then
  SHARED_TRAIN_POOL="${SHARED_TRAIN_POOL:-1}"
else
  SHARED_TRAIN_POOL="${SHARED_TRAIN_POOL:-0}"
fi
TRAIN_NODES_PER_JOB="${TRAIN_NODES_PER_JOB:-2}"
ROLLOUT_NODES_PER_JOB="${ROLLOUT_NODES_PER_JOB:-1}"
TRAIN_POOL_GPUS="${TRAIN_POOL_GPUS:-$((TRAIN_NODES_PER_JOB * NPUS_PER_NODE))}"
# Default 0 disables separate cross-DC WAN link gating (pure TaaS train-pool MVP);
# set WAN_POOL_SLOTS=1 to re-enable WAN link serialization.
WAN_POOL_SLOTS="${WAN_POOL_SLOTS:-0}"
if [[ "${WAN_POOL_SLOTS}" -gt 0 ]]; then
  WAN_POOL_NAME="wan"
else
  WAN_POOL_NAME="none"
fi
SYNC_HOLDS_TRAIN="${SYNC_HOLDS_TRAIN:-${SHARED_TRAIN_POOL}}"
OFFLOAD_POLICY="${OFFLOAD_POLICY:-False}"
# Default to homogeneous workload (same dataset/length/n) for apples-to-apples TaaS §6.2
# Split vs Shared comparison; set HOMOGENEOUS_WORKLOAD=0 (or override *_B) for §6.3 ablations.
HOMOGENEOUS_WORKLOAD="${HOMOGENEOUS_WORKLOAD:-1}"

# Response lengths & thinking mode:
#   Qwen3-30B-A3B defaults to thinking mode (<think>...</think> often uses 1k-8k+
#   tokens on DAPO math). math_dapo.py and gsm8k.py only inspect the trailing 300
#   chars for the final answer (`\boxed{...}` / `#### ...`), so truncating
#   mid-thinking yields -1 (math_dapo) or 0 (gsm8k) reward.
#   Default ENABLE_THINKING=False avoids runaway thinking truncation while keeping
#   fast scheduling runs (MAX_RESP_A=4096).
#   If running thinking mode, override with:
#     ENABLE_THINKING=True MAX_RESP_A=8192 MAX_RESP_B=4096
#   (matches official run_qwen3_30b_a3b_megatron.sh / sapo_trainer 30B defaults;
#   still monitor `response_length/clip_ratio` in logs/TensorBoard).
ENABLE_THINKING="${ENABLE_THINKING:-False}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESP_A="${MAX_RESP_A:-4096}"
ROLLOUT_N_A="${ROLLOUT_N_A:-8}"
if [[ "${HOMOGENEOUS_WORKLOAD}" == "1" ]]; then
  TRAIN_FILE_B="${USER_TRAIN_FILE_B:-${TRAIN_FILE_A}}"
  VAL_FILE_B="${USER_VAL_FILE_B:-${VAL_FILE_A}}"
  MAX_RESP_B="${USER_MAX_RESP_B:-${MAX_RESP_A}}"
  ROLLOUT_N_B="${USER_ROLLOUT_N_B:-${ROLLOUT_N_A}}"
  TRAIN_FILE_C="${USER_TRAIN_FILE_C:-${TRAIN_FILE_A}}"
  VAL_FILE_C="${USER_VAL_FILE_C:-${VAL_FILE_A}}"
  MAX_RESP_C="${USER_MAX_RESP_C:-${MAX_RESP_A}}"
  ROLLOUT_N_C="${USER_ROLLOUT_N_C:-${ROLLOUT_N_A}}"
else
  # Asymmetric 2-job (A=heavy DAPO, B=light GSM8K) or 3-job (A=heavy DAPO, B=medium DAPO, C=light GSM8K)
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    TRAIN_FILE_B="${USER_TRAIN_FILE_B:-${TRAIN_FILE_A}}"
    VAL_FILE_B="${USER_VAL_FILE_B:-${VAL_FILE_A}}"
    MAX_RESP_B="${USER_MAX_RESP_B:-2048}"
    ROLLOUT_N_B="${USER_ROLLOUT_N_B:-4}"
    TRAIN_FILE_C="${USER_TRAIN_FILE_C:-${MODEL_BASE}/data/gsm8k_train_verl.parquet}"
    VAL_FILE_C="${USER_VAL_FILE_C:-${MODEL_BASE}/data/gsm8k_test_verl.parquet}"
    MAX_RESP_C="${USER_MAX_RESP_C:-1024}"
    ROLLOUT_N_C="${USER_ROLLOUT_N_C:-4}"
  else
    TRAIN_FILE_B="${USER_TRAIN_FILE_B:-${MODEL_BASE}/data/gsm8k_train_verl.parquet}"
    VAL_FILE_B="${USER_VAL_FILE_B:-${MODEL_BASE}/data/gsm8k_test_verl.parquet}"
    MAX_RESP_B="${USER_MAX_RESP_B:-2048}"
    ROLLOUT_N_B="${USER_ROLLOUT_N_B:-4}"
    TRAIN_FILE_C="${USER_TRAIN_FILE_C:-${TRAIN_FILE_B}}"
    VAL_FILE_C="${USER_VAL_FILE_C:-${VAL_FILE_B}}"
    MAX_RESP_C="${USER_MAX_RESP_C:-${MAX_RESP_B}}"
    ROLLOUT_N_C="${USER_ROLLOUT_N_C:-${ROLLOUT_N_B}}"
  fi
fi
CPUS_PER_RAY="${CPUS_PER_RAY:-48}"
ROLLOUT_TP="${ROLLOUT_TP:-4}"
BATCH_SIZE_A="${BATCH_SIZE_A:-32}"
BATCH_SIZE_B="${BATCH_SIZE_B:-32}"
BATCH_SIZE_C="${BATCH_SIZE_C:-32}"
PARAM_SYNC_STEP="${PARAM_SYNC_STEP:-1}"
MINI_BATCH_SIZE_A="${MINI_BATCH_SIZE_A:-$((BATCH_SIZE_A / PARAM_SYNC_STEP))}"
MINI_BATCH_SIZE_B="${MINI_BATCH_SIZE_B:-$((BATCH_SIZE_B / PARAM_SYNC_STEP))}"
MINI_BATCH_SIZE_C="${MINI_BATCH_SIZE_C:-$((BATCH_SIZE_C / PARAM_SYNC_STEP))}"
MICRO_BSZ="${MICRO_BSZ:-2}"
PPO_MAX_TOKEN_LEN="${PPO_MAX_TOKEN_LEN:-16384}"
BUCKET_MB="${BUCKET_MB:-256}"

EXP_BASE_DIR="${EXP_BASE_DIR:-/root/work/exp}"
if [[ "${NUM_JOBS}" -ge 3 ]]; then
  EXP_TAG="${EXP_TAG:-qwen30b_${NUM_JOBS}job_${EXP_MODE}_${SCHED_POLICY}_$(date +%Y%m%d_%H%M%S)}"
else
  EXP_TAG="${EXP_TAG:-qwen30b_${EXP_MODE}_${SCHED_POLICY}_$(date +%Y%m%d_%H%M%S)}"
fi
OUT_DIR="${OUT_DIR:-${EXP_BASE_DIR}/${EXP_TAG}}"

export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=disabled
export NO_PROXY="localhost,127.0.0.1,${MASTER_ADDR:-},${NO_PROXY:-}"
export no_proxy="localhost,127.0.0.1,${MASTER_ADDR:-},${no_proxy:-}"

HOST="$(hostname)"
NODE_RANK_GLOBAL="${RANK:-0}"

discover_worker_hosts() {
  local key val
  # Prefer Volcano worker host list matching our pod/role, skipping unrelated BUSS_IGNORE entries.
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

# Build NO_PROXY covering every cluster hostname/FQDN AND resolved IP so HTTP/Ray traffic never hits proxy
for _n in "${NODES[@]}"; do
  export NO_PROXY="${_n},${NO_PROXY}"
  export no_proxy="${_n},${no_proxy}"
  _ip="$(python3 -c "import socket,sys; print(socket.gethostbyname(sys.argv[1]))" "${_n}" 2>/dev/null || true)"
  if [[ -n "${_ip}" ]]; then
    export NO_PROXY="${_ip},${NO_PROXY}"
    export no_proxy="${_ip},${no_proxy}"
  fi
done

# Detect own index in NODES by RANK or hostname fallback (critical on Volcano jobs where
# WORLD_SIZE includes auxiliary pods like VC_BUSS_IGNORE_HOSTS or non-head pods share RANK).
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
echo "[multinode-30b] resolved NODE_INDEX=${NODE_INDEX} (env RANK=${NODE_RANK_GLOBAL}, host=${HOST})"

# Partition nodes into Job A, Job B (and optional Job C when NUM_JOBS=3) clusters:
# SHARED_TRAIN_POOL=1 (TaaS §6.2/6.3 physical shared training pool):
#   4-node 2-job (T=2, R=1): [0,1]=shared train (Ray-A/B),     [2]=A-rollout, [3]=B-rollout
#   5-node 3-job (T=2, R=1): [0,1]=shared train (Ray-A/B/C),   [2]=A-rollout, [3]=B-rollout, [4]=C-rollout
#   3-node 2-job (T=1, R=1): [0]=shared train (Ray-A/B),       [1]=A-rollout, [2]=B-rollout
# SHARED_TRAIN_POOL=0 (exclusive trainer nodes per job, NUM_JOBS=2):
#   4-node layout (T=1, R=1): [0]=A-train(head-A), [1]=B-train(head-B), [2]=A-rollout, [3]=B-rollout
#   6-node layout (T=2, R=1): [0,1]=A-train(head-A=[0]), [2,3]=B-train(head-B=[2]), [4]=A-rollout, [5]=B-rollout
TRAIN_NODE_RES=""
ROLLOUT_NODE_RES=""
HEAD_C_IDX=0
if [[ "${SHARED_TRAIN_POOL}" == "1" ]]; then
  NEEDED_NODES=$(( TRAIN_NODES_PER_JOB + ROLLOUT_NODES_PER_JOB * NUM_JOBS ))
  if [[ "${TOTAL_NODES}" -lt "${NEEDED_NODES}" ]]; then
    echo "[multinode-30b][FATAL] Shared mode (${NUM_JOBS} jobs) needs ${NEEDED_NODES} nodes (${TRAIN_NODES_PER_JOB}+${NUM_JOBS}*${ROLLOUT_NODES_PER_JOB}), got ${TOTAL_NODES}: ${NODES[*]}" >&2
    exit 1
  fi
  HEAD_A_IDX=0
  HEAD_B_IDX=0
  HEAD_C_IDX=0
  TRAIN_NODE_RES="verl_train"
  ROLLOUT_NODE_RES="verl_rollout"
  B_ROLLOUT_START=$(( TRAIN_NODES_PER_JOB + ROLLOUT_NODES_PER_JOB ))
  C_ROLLOUT_START=$(( TRAIN_NODES_PER_JOB + ROLLOUT_NODES_PER_JOB * 2 ))
  ROLE_FOR_NODE() {
    local idx="$1"
    if [[ "${idx}" -eq 0 ]]; then echo "shared:head"
    elif [[ "${idx}" -lt "${TRAIN_NODES_PER_JOB}" ]]; then echo "shared:worker"
    elif [[ "${idx}" -lt "${B_ROLLOUT_START}" ]]; then echo "A:rollout"
    elif [[ "${idx}" -lt "${C_ROLLOUT_START}" ]]; then echo "B:rollout"
    elif [[ "${NUM_JOBS}" -ge 3 && "${idx}" -lt "${NEEDED_NODES}" ]]; then echo "C:rollout"
    else echo "idle"
    fi
  }
else
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    echo "[multinode-30b][FATAL] NUM_JOBS=3 requires SHARED_TRAIN_POOL=1" >&2
    exit 1
  fi
  NEEDED_NODES=$(( (TRAIN_NODES_PER_JOB + ROLLOUT_NODES_PER_JOB) * 2 ))
  if [[ "${TOTAL_NODES}" -lt "${NEEDED_NODES}" ]]; then
    echo "[multinode-30b][FATAL] Need ${NEEDED_NODES} nodes (2*(${TRAIN_NODES_PER_JOB}+${ROLLOUT_NODES_PER_JOB})), got ${TOTAL_NODES}: ${NODES[*]}" >&2
    exit 1
  fi
  if [[ "${TRAIN_NODES_PER_JOB}" -eq 1 && "${ROLLOUT_NODES_PER_JOB}" -eq 1 ]]; then
    HEAD_A_IDX=0
    HEAD_B_IDX=1
    ROLE_FOR_NODE() {
      case "$1" in
        0) echo "A:head" ;;
        1) echo "B:head" ;;
        2) echo "A:worker" ;;
        3) echo "B:worker" ;;
        *) echo "idle" ;;
      esac
    }
  else
    HEAD_A_IDX=0
    HEAD_B_IDX="${TRAIN_NODES_PER_JOB}"
    A_ROLLOUT_START=$(( TRAIN_NODES_PER_JOB * 2 ))
    B_ROLLOUT_START=$(( A_ROLLOUT_START + ROLLOUT_NODES_PER_JOB ))
    ROLE_FOR_NODE() {
      local idx="$1"
      if [[ "${idx}" -eq "${HEAD_A_IDX}" ]]; then echo "A:head"
      elif [[ "${idx}" -lt "${TRAIN_NODES_PER_JOB}" ]]; then echo "A:worker"
      elif [[ "${idx}" -eq "${HEAD_B_IDX}" ]]; then echo "B:head"
      elif [[ "${idx}" -lt "${A_ROLLOUT_START}" ]]; then echo "B:worker"
      elif [[ "${idx}" -lt "${B_ROLLOUT_START}" ]]; then echo "A:worker"
      elif [[ "${idx}" -lt "${NEEDED_NODES}" ]]; then echo "B:worker"
      else echo "idle"
      fi
    }
  fi
fi

HEAD_A_HOST="${NODES[${HEAD_A_IDX}]}"
HEAD_B_HOST="${NODES[${HEAD_B_IDX}]}"
HEAD_C_HOST="${NODES[${HEAD_C_IDX}]}"
SCHED_HOST="${NODES[0]}"
RAY_PORT_A="${RAY_PORT_A:-6401}"
RAY_PORT_B="${RAY_PORT_B:-6402}"
RAY_PORT_C="${RAY_PORT_C:-6403}"
RAY_TMP_A="/tmp/ra_$$"
RAY_TMP_B="/tmp/rb_$$"
RAY_TMP_C="/tmp/rc_$$"
MY_ROLE="$(ROLE_FOR_NODE "${NODE_INDEX}")"

# Only the orchestrator node creates OUT_DIR and preflight-checks dataset paths.
if [[ "${MY_ROLE}" == "shared:head" || "${MY_ROLE}" == "A:head" ]]; then
  mkdir -p "${OUT_DIR}"
  _path_specs=(
    "TRAIN_FILE_A:${TRAIN_FILE_A}"
    "VAL_FILE_A:${VAL_FILE_A}"
    "TRAIN_FILE_B:${TRAIN_FILE_B}"
    "VAL_FILE_B:${VAL_FILE_B}"
  )
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    _path_specs+=(
      "TRAIN_FILE_C:${TRAIN_FILE_C}"
      "VAL_FILE_C:${VAL_FILE_C}"
    )
  fi
  for _path_spec in "${_path_specs[@]}"; do
    _name="${_path_spec%%:*}"
    _path="${_path_spec#*:}"
    if [[ ! -e "${_path}" ]]; then
      echo "[multinode-30b][FATAL] Missing ${_name}: ${_path}" >&2
      exit 1
    fi
  done
fi

echo "[multinode-30b] host=${HOST} idx=${NODE_INDEX}/${TOTAL_NODES} (RANK=${NODE_RANK_GLOBAL}) role=${MY_ROLE} mode=${EXP_MODE} num_jobs=${NUM_JOBS} shared_pool=${SHARED_TRAIN_POOL} policy=${SCHED_POLICY}"
echo "[multinode-30b] nodes=${NODES[*]} needed=${NEEDED_NODES} homo=${HOMOGENEOUS_WORKLOAD}"
echo "[multinode-30b] sched=${SCHED_HOST}:${SCHED_PORT} headA=${HEAD_A_HOST}:${RAY_PORT_A} headB=${HEAD_B_HOST}:${RAY_PORT_B} headC=${HEAD_C_HOST}:${RAY_PORT_C} OUT_DIR=${OUT_DIR}"
echo "[multinode-30b] train_nodes_per_job=${TRAIN_NODES_PER_JOB} rollout_nodes_per_job=${ROLLOUT_NODES_PER_JOB} train_pool=${TRAIN_POOL_GPUS} wan_slots=${WAN_POOL_SLOTS} sync_holds_train=${SYNC_HOLDS_TRAIN} offload_policy=${OFFLOAD_POLICY} thinking=${ENABLE_THINKING} prompt=${MAX_PROMPT_LEN} respA=${MAX_RESP_A} respB=${MAX_RESP_B} respC=${MAX_RESP_C} nA=${ROLLOUT_N_A} nB=${ROLLOUT_N_B} nC=${ROLLOUT_N_C}"
echo "[multinode-30b] data: trainA=${TRAIN_FILE_A} valA=${VAL_FILE_A} trainB=${TRAIN_FILE_B} valB=${VAL_FILE_B} trainC=${TRAIN_FILE_C} valC=${VAL_FILE_C}"

is_ipv4() {
  [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]
}

# Rendezvous dir on shared FS for split_exclusive (where Ray-B head lives on a
# separate pod from master, so job-b's Ray driver must execute on B:head).
# Key strictly by DNS-independent strings (MASTER_ADDR, EXP_MODE, node indices)
# so A:head and B:head always agree even if DNS resolution behaves differently.
COORD_KEY="$(printf '%s_%s_h%s_b%s' "${MASTER_ADDR:-${HEAD_A_HOST}}" "${EXP_MODE}" "${HEAD_A_IDX}" "${HEAD_B_IDX}" | tr -c 'A-Za-z0-9._-' '_')"
COORD_DIR="${EXP_BASE_DIR}/.coord_${COORD_KEY}"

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
  local host="$1"
  python3 - "${host}" <<'PY' 2>/dev/null || echo "${host}"
import socket, sys, time
host = sys.argv[1]
cands = [host]
if "." in host:
    short = host.split(".", 1)[0]
    if short and short != host:
        cands.append(short)
for attempt in range(5):
    for cand in cands:
        try:
            ip = socket.gethostbyname(cand)
            if ip:
                print(ip)
                raise SystemExit(0)
        except Exception:
            pass
    if attempt < 4:
        time.sleep(1)
print(host)
PY
}

wait_for_tcp_port() {
  local host="$1" port="$2" timeout="${3:-600}" hint_file="${4:-}" waited=0
  local ip=""
  while true; do
    if [[ -n "${hint_file}" && -s "${hint_file}" ]]; then
      local _hint
      _hint="$(tr -d '[:space:]' < "${hint_file}" 2>/dev/null || true)"
      if is_ipv4 "${_hint}"; then
        ip="${_hint}"
      fi
    fi
    if ! is_ipv4 "${ip}"; then
      ip="$(resolve_ip "${host}")"
    fi
    if python3 -c "import socket,sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=2); s.close()" "${ip}" "${port}" 2>/dev/null; then
      return 0
    fi
    if (( waited >= timeout )); then
      echo "[multinode-30b][FATAL] Timed out waiting for ${host}(${ip}):${port}" >&2
      return 1
    fi
    sleep 3
    waited=$((waited + 3))
  done
}

HEAD_A_IP="$(resolve_ip "${HEAD_A_HOST}")"
HEAD_B_IP="$(resolve_ip "${HEAD_B_HOST}")"
HEAD_C_IP="$(resolve_ip "${HEAD_C_HOST}")"
MY_IP="$(resolve_ip "${HOST}")"
if ! is_ipv4 "${MY_IP}"; then
  _self_fb="$(get_self_ip "${HEAD_A_IP}")"
  [[ -n "${_self_fb}" ]] && MY_IP="${_self_fb}"
fi
if ! is_ipv4 "${HEAD_A_IP}" && [[ "${NODE_INDEX}" -eq "${HEAD_A_IDX}" ]] && is_ipv4 "${MY_IP}"; then
  HEAD_A_IP="${MY_IP}"
fi
if ! is_ipv4 "${HEAD_B_IP}" && [[ "${NODE_INDEX}" -eq "${HEAD_B_IDX}" ]] && is_ipv4 "${MY_IP}"; then
  HEAD_B_IP="${MY_IP}"
fi
if ! is_ipv4 "${HEAD_C_IP}" && [[ "${NODE_INDEX}" -eq "${HEAD_C_IDX}" ]] && is_ipv4 "${MY_IP}"; then
  HEAD_C_IP="${MY_IP}"
fi
for _nip in "${MY_IP}" "${HEAD_A_IP}" "${HEAD_B_IP}" "${HEAD_C_IP}"; do
  if is_ipv4 "${_nip}"; then
    case ",${NO_PROXY}," in
      *",${_nip},"*) ;;
      *) export NO_PROXY="${_nip},${NO_PROXY}" no_proxy="${_nip},${no_proxy}" ;;
    esac
  fi
done
echo "[multinode-30b] resolved IPs: self=${MY_IP} headA=${HEAD_A_IP} headB=${HEAD_B_IP} headC=${HEAD_C_IP}"
[[ "${HEAD_A_IDX}" -ne "${HEAD_B_IDX}" ]] && echo "[multinode-30b] COORD_DIR=${COORD_DIR}"

# ------------------------------------------------------------------ #
# Worker nodes and head Ray services
# ------------------------------------------------------------------ #
# Change to VERL_DIR BEFORE `ray start` so Ray daemons and spawned actors do not
# inherit `/` as cwd (a namespace dir like `/vllm` shadows site-packages `vllm`
# and breaks `from vllm import LLM` with "unknown location").
cd "${VERL_DIR}"
python3 - <<'PY'
import importlib.util, os, sys
spec = importlib.util.find_spec("vllm")
if spec is None or spec.origin is None:
    print(
        f"[multinode-30b][FATAL] vllm resolved to invalid/namespace package: "
        f"spec={spec!r} cwd={os.getcwd()!r} sys.path={sys.path!r}",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"[multinode-30b] vllm check ok: origin={spec.origin} cwd={os.getcwd()}")
PY
RAY_ENV=(env "PYTHONPATH=${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}")
ray stop --force >/dev/null 2>&1 || true
TRAIN_RES_JSON="{\"${TRAIN_NODE_RES}\": ${NPUS_PER_NODE}}"
ROLLOUT_RES_JSON="{\"${ROLLOUT_NODE_RES}\": ${NPUS_PER_NODE}}"

if [[ "${MY_ROLE}" == "idle" ]]; then
  echo "[multinode-30b] Node ${NODE_INDEX} (${HOST}) is idle for NEEDED_NODES=${NEEDED_NODES}; sleeping."
  exit 0
fi

run_ray_block() {
  local t0 rc elapsed
  t0=$(date +%s)
  trap 'echo "[multinode-30b] role=${MY_ROLE} caught signal; stopping Ray and exiting 0"; ray stop --force >/dev/null 2>&1 || true; exit 0' TERM INT
  rc=0
  "$@" || rc=$?
  elapsed=$(( $(date +%s) - t0 ))
  if [[ "${rc}" -eq 0 ]]; then
    exit 0
  fi
  # When master finishes and runs `ray stop --force`, workers' `ray start --block`
  # may exit non-zero on GCS disconnect; avoid flagging the multi-node job as Failed.
  if [[ "${elapsed}" -ge 30 ]]; then
    echo "[multinode-30b] role=${MY_ROLE} ray exited rc=${rc} after ${elapsed}s (cluster teardown); exiting 0"
    exit 0
  fi
  echo "[multinode-30b][FATAL] role=${MY_ROLE} ray exited rc=${rc} after ${elapsed}s" >&2
  exit "${rc}"
}

if [[ "${MY_ROLE}" == "shared:worker" ]]; then
  trap 'ray stop --force >/dev/null 2>&1 || true' EXIT
  trap 'echo "[multinode-30b] role=${MY_ROLE} caught signal; stopping Ray and exiting 0"; ray stop --force >/dev/null 2>&1 || true; exit 0' TERM INT
  mkdir -p "${RAY_TMP_A}" "${RAY_TMP_B}" "${RAY_TMP_C}"
  echo "[multinode-30b] Joining Ray-A (${HEAD_A_IP}:${RAY_PORT_A}), Ray-B (${HEAD_B_IP}:${RAY_PORT_B})$( [[ "${NUM_JOBS}" -ge 3 ]] && printf ', Ray-C (%s:%s)' "${HEAD_C_IP}" "${RAY_PORT_C}" ) as shared train worker ..."
  wait_for_tcp_port "${HEAD_A_IP}" "${RAY_PORT_A}" 600
  wait_for_tcp_port "${HEAD_B_IP}" "${RAY_PORT_B}" 600
  [[ "${NUM_JOBS}" -ge 3 ]] && wait_for_tcp_port "${HEAD_C_IP}" "${RAY_PORT_C}" 600
  T_WORKER_START=$(date +%s)
  "${RAY_ENV[@]}" ray start --address="${HEAD_A_IP}:${RAY_PORT_A}" --node-ip-address="${MY_IP}" --node-manager-port=6411 --object-manager-port=6421 \
    --min-worker-port=20000 --max-worker-port=20999 --temp-dir="${RAY_TMP_A}" \
    --num-cpus="${CPUS_PER_RAY}" --resources="${TRAIN_RES_JSON}" --block &
  WPID_A=$!
  "${RAY_ENV[@]}" ray start --address="${HEAD_B_IP}:${RAY_PORT_B}" --node-ip-address="${MY_IP}" --node-manager-port=6412 --object-manager-port=6422 \
    --min-worker-port=21000 --max-worker-port=21999 --temp-dir="${RAY_TMP_B}" \
    --num-cpus="${CPUS_PER_RAY}" --resources="${TRAIN_RES_JSON}" --block &
  WPID_B=$!
  WPID_C=""
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    "${RAY_ENV[@]}" ray start --address="${HEAD_C_IP}:${RAY_PORT_C}" --node-ip-address="${MY_IP}" --node-manager-port=6413 --object-manager-port=6423 \
      --min-worker-port=22000 --max-worker-port=22999 --temp-dir="${RAY_TMP_C}" \
      --num-cpus="${CPUS_PER_RAY}" --resources="${TRAIN_RES_JSON}" --block &
    WPID_C=$!
  fi
  RC_WA=0
  RC_WB=0
  RC_WC=0
  wait "${WPID_A}" || RC_WA=$?
  wait "${WPID_B}" || RC_WB=$?
  if [[ -n "${WPID_C}" ]]; then
    wait "${WPID_C}" || RC_WC=$?
  fi
  ELAPSED_W=$(( $(date +%s) - T_WORKER_START ))
  if [[ "${RC_WA}" -eq 0 && "${RC_WB}" -eq 0 && "${RC_WC}" -eq 0 ]]; then
    exit 0
  fi
  if [[ "${ELAPSED_W}" -ge 30 ]]; then
    echo "[multinode-30b] role=${MY_ROLE} Ray workers exited (rcA=${RC_WA}, rcB=${RC_WB}, rcC=${RC_WC}) after ${ELAPSED_W}s (cluster teardown); exiting 0"
    exit 0
  fi
  echo "[multinode-30b][FATAL] role=${MY_ROLE} Ray workers exited early (rcA=${RC_WA}, rcB=${RC_WB}, rcC=${RC_WC}) after ${ELAPSED_W}s" >&2
  exit 1
fi

if [[ "${MY_ROLE}" == "A:rollout" ]]; then
  mkdir -p "${RAY_TMP_A}"
  echo "[multinode-30b] Waiting for Ray-A head ${HEAD_A_IP}:${RAY_PORT_A} (rollout node) ..."
  wait_for_tcp_port "${HEAD_A_IP}" "${RAY_PORT_A}" 600
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_A_IP}:${RAY_PORT_A}" --node-ip-address="${MY_IP}" --temp-dir="${RAY_TMP_A}" \
    --num-cpus="${CPUS_PER_RAY}" --resources="${ROLLOUT_RES_JSON}" --block
fi

if [[ "${MY_ROLE}" == "B:rollout" ]]; then
  mkdir -p "${RAY_TMP_B}"
  echo "[multinode-30b] Waiting for Ray-B head ${HEAD_B_IP}:${RAY_PORT_B} (rollout node) ..."
  wait_for_tcp_port "${HEAD_B_HOST}" "${RAY_PORT_B}" 600 "${COORD_DIR}/head_b_ip"
  if ! is_ipv4 "${HEAD_B_IP}" && [[ -s "${COORD_DIR}/head_b_ip" ]]; then
    HEAD_B_IP="$(tr -d '[:space:]' < "${COORD_DIR}/head_b_ip")"
    export NO_PROXY="${HEAD_B_IP},${NO_PROXY}" no_proxy="${HEAD_B_IP},${no_proxy}"
  fi
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_B_IP}:${RAY_PORT_B}" --node-ip-address="${MY_IP}" --temp-dir="${RAY_TMP_B}" \
    --num-cpus="${CPUS_PER_RAY}" --resources="${ROLLOUT_RES_JSON}" --block
fi

if [[ "${MY_ROLE}" == "C:rollout" ]]; then
  mkdir -p "${RAY_TMP_C}"
  echo "[multinode-30b] Waiting for Ray-C head ${HEAD_C_IP}:${RAY_PORT_C} (rollout node) ..."
  wait_for_tcp_port "${HEAD_C_IP}" "${RAY_PORT_C}" 600
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_C_IP}:${RAY_PORT_C}" --node-ip-address="${MY_IP}" --temp-dir="${RAY_TMP_C}" \
    --num-cpus="${CPUS_PER_RAY}" --resources="${ROLLOUT_RES_JSON}" --block
fi

if [[ "${MY_ROLE}" == "A:worker" ]]; then
  echo "[multinode-30b] Waiting for Ray-A head ${HEAD_A_IP}:${RAY_PORT_A} ..."
  wait_for_tcp_port "${HEAD_A_HOST}" "${RAY_PORT_A}" 600
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_A_IP}:${RAY_PORT_A}" --node-ip-address="${MY_IP}" --num-cpus="${CPUS_PER_RAY}" --block
fi

if [[ "${MY_ROLE}" == "B:worker" ]]; then
  echo "[multinode-30b] Waiting for Ray-B head ${HEAD_B_IP}:${RAY_PORT_B} ..."
  wait_for_tcp_port "${HEAD_B_HOST}" "${RAY_PORT_B}" 600 "${COORD_DIR}/head_b_ip"
  if ! is_ipv4 "${HEAD_B_IP}" && [[ -s "${COORD_DIR}/head_b_ip" ]]; then
    HEAD_B_IP="$(tr -d '[:space:]' < "${COORD_DIR}/head_b_ip")"
    export NO_PROXY="${HEAD_B_IP},${NO_PROXY}" no_proxy="${HEAD_B_IP},${no_proxy}"
  fi
  run_ray_block "${RAY_ENV[@]}" ray start --address="${HEAD_B_IP}:${RAY_PORT_B}" --node-ip-address="${MY_IP}" --num-cpus="${CPUS_PER_RAY}" --block
fi

EXPECTED_NODES_PER_JOB=$((TRAIN_NODES_PER_JOB + ROLLOUT_NODES_PER_JOB))
NEED_TRAIN_RES=0
NEED_ROLLOUT_RES=0
if [[ "${SHARED_TRAIN_POOL}" == "1" ]]; then
  NEED_TRAIN_RES=$((TRAIN_NODES_PER_JOB * NPUS_PER_NODE))
  NEED_ROLLOUT_RES=$((ROLLOUT_NODES_PER_JOB * NPUS_PER_NODE))
fi
TRAIN_GPUS_PER_JOB=$((TRAIN_NODES_PER_JOB * NPUS_PER_NODE))
TRAINER_MODE="nexscheduler_separate_async"
if [[ "${EXP_MODE}" != "shared" ]]; then
  TRAINER_MODE="separate_async"
fi
SCHED_URL=""

wait_for_ray_nodes() {
  local addr="$1" need="$2" timeout="${3:-600}" waited=0
  while true; do
    local status
    status="$(RAY_ADDRESS="${addr}" python3 - "${addr}" "${TRAIN_NODE_RES}" "${NEED_TRAIN_RES}" "${ROLLOUT_NODE_RES}" "${NEED_ROLLOUT_RES}" <<'PY' 2>&1 || true
import sys, ray
addr, tres, tneed, rres, rneed = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], float(sys.argv[5])
ray.init(address=addr, ignore_reinit_error=True)
try:
    alive = sum(1 for n in ray.nodes() if n.get("Alive"))
    res = ray.cluster_resources()
    ok = True
    if tres and tneed > 0 and res.get(tres, 0) < tneed:
        ok = False
    if rres and rneed > 0 and res.get(rres, 0) < rneed:
        ok = False
    print(f"OK:{alive}" if ok else f"WAIT:{alive}:{res.get(tres,0)}/{tneed}:{res.get(rres,0)}/{rneed}")
finally:
    ray.shutdown()
PY
)"
    local last_line
    last_line="$(printf '%s\n' "${status}" | tail -n1)"
    if [[ "${last_line}" == OK:* ]]; then
      local alive="${last_line#OK:}"
      if [[ "${alive}" -ge "${need}" ]]; then
        echo "[multinode-30b] Ray ${addr} ready with ${alive}/${need} alive nodes"
        break
      fi
    fi
    if (( waited % 15 == 0 )); then
      echo "[multinode-30b] Waiting for Ray ${addr} (${need} nodes): ${last_line}" | tee -a "${OUT_DIR}/boot.log"
    fi
    if (( waited >= timeout )); then
      echo "[multinode-30b][FATAL] Ray ${addr} not ready after ${timeout}s: ${status}" | tee -a "${OUT_DIR}/boot.log" >&2
      exit 1
    fi
    sleep 3
    waited=$((waited + 3))
  done
}

run_job() {
  local job_id="$1"
  local ray_addr="$2"
  local train_file="$3"
  local val_file="$4"
  local steps="$5"
  local max_resp="$6"
  local rollout_n="$7"
  local bsz="$8"
  local mini_bsz="$9"
  local policy="${10}"

  local tb_dir="${OUT_DIR}/tb/${job_id}"
  mkdir -p "${tb_dir}"

  echo "[multinode-30b] Starting ${job_id}: ray=${ray_addr} steps=${steps} resp=${max_resp} n=${rollout_n} train_file=${train_file}"
  (
    cd "${VERL_DIR}"
    RAY_ADDRESS="${ray_addr}" \
    VERL_RAY_JOB_ID="${job_id}-${EXP_TAG}" \
    TENSORBOARD_DIR="${tb_dir}" \
    NEXSCHEDULER_URL="${SCHED_URL}" \
    NEXSCHEDULER_JOB_ID="${job_id}" \
    NEXSCHEDULER_PHASE_GPUS="${TRAIN_GPUS_PER_JOB}" \
    NEXSCHEDULER_TRAIN_POOL="train" \
    NEXSCHEDULER_WAN_POOL="${WAN_POOL_NAME}" \
    NEXSCHEDULER_WAN_SLOTS="${WAN_POOL_SLOTS}" \
    NEXSCHEDULER_SYNC_HOLDS_TRAIN="${SYNC_HOLDS_TRAIN}" \
    VERL_TRAIN_NODE_RESOURCE="${TRAIN_NODE_RES}" \
    VERL_ROLLOUT_NODE_RESOURCE="${ROLLOUT_NODE_RES}" \
    NEXSCHEDULER_WINDOW_POLICY="${policy}" \
    NEXSCHEDULER_MODEL_HINT="Qwen3-30B-A3B" \
    PYTHONPATH="${VERL_DIR}:${PYTHONPATH:-}" \
    python3 -m verl.trainer.main_ppo \
      trainer.use_v1=True \
      trainer.v1.trainer_mode="${TRAINER_MODE}" \
      actor_rollout_ref.hybrid_engine=False \
      trainer.n_gpus_per_node="${NPUS_PER_NODE}" \
      trainer.nnodes="${TRAIN_NODES_PER_JOB}" \
      actor_rollout_ref.rollout.n_gpus_per_node="${NPUS_PER_NODE}" \
      actor_rollout_ref.rollout.nnodes="${ROLLOUT_NODES_PER_JOB}" \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
      actor_rollout_ref.rollout.n="${rollout_n}" \
      actor_rollout_ref.rollout.enable_chunked_prefill=True \
      actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
      actor_rollout_ref.rollout.checkpoint_engine.backend=crossdc_http \
      actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${BUCKET_MB}" \
      +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.forward_mode="${FORWARD_MODE}" \
      +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.enable_delta="${ENABLE_DELTA}" \
      +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.delta_codec="${DELTA_CODEC}" \
      +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.crossdc_http.bandwidth_limit_mbps="${BW_MBPS}" \
      ray_kwargs.ray_init.address="${ray_addr}" \
      ray_kwargs.ray_init.namespace="${job_id}" \
      algorithm.adv_estimator=grpo \
      algorithm.use_kl_in_reward=False \
      data.train_files="${train_file}" \
      data.val_files="${val_file}" \
      data.train_batch_size="${bsz}" \
      data.max_prompt_length="${MAX_PROMPT_LEN}" \
      data.max_response_length="${max_resp}" \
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
      actor_rollout_ref.actor.ppo_mini_batch_size="${mini_bsz}" \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BSZ}" \
      actor_rollout_ref.actor.use_dynamic_bsz=True \
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN}" \
      actor_rollout_ref.actor.use_kl_loss=True \
      actor_rollout_ref.actor.kl_loss_coef=0.001 \
      actor_rollout_ref.actor.kl_loss_type=low_var_kl \
      actor_rollout_ref.actor.entropy_coeff=0 \
      actor_rollout_ref.actor.fsdp_config.param_offload=True \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
      actor_rollout_ref.actor.fsdp_config.offload_policy="${OFFLOAD_POLICY}" \
      actor_rollout_ref.ref.strategy=fsdp2 \
      actor_rollout_ref.ref.use_torch_compile=False \
      actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
      actor_rollout_ref.ref.fsdp_config.param_offload=True \
      trainer.v1.separate_async.parameter_sync_step="${PARAM_SYNC_STEP}" \
      trainer.v1.separate_async.num_warmup_batches=1 \
      trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
      trainer.logger='["console","tensorboard"]' \
      trainer.project_name="verl_30b_${EXP_MODE}" \
      trainer.experiment_name="${EXP_TAG}_${job_id}" \
      trainer.val_before_train=False \
      trainer.save_freq=-1 \
      trainer.test_freq=-1 \
      trainer.total_epochs=1 \
      trainer.total_training_steps="${steps}" \
      trainer.device=npu
  ) > "${OUT_DIR}/${job_id}.log" 2>&1
}

if [[ "${MY_ROLE}" == "B:head" ]]; then
  mkdir -p "${RAY_TMP_B}" "${COORD_DIR}"
  JOB_B_DONE_WRITTEN=0
  cleanup_b() {
    if [[ "${JOB_B_DONE_WRITTEN}" -eq 0 && -d "${COORD_DIR}" ]]; then
      printf 'RC_B=1\n' > "${COORD_DIR}/job_b_done.tmp" && mv -f "${COORD_DIR}/job_b_done.tmp" "${COORD_DIR}/job_b_done" || true
    fi
    echo "[multinode-30b] Cleaning up Ray-B head ..."
    ray stop --force >/dev/null 2>&1 || true
  }
  trap cleanup_b EXIT

  echo "[multinode-30b] Starting Ray-B head on ${HEAD_B_IP}:${RAY_PORT_B} ..."
  if is_ipv4 "${MY_IP}"; then
    printf '%s\n' "${MY_IP}" > "${COORD_DIR}/head_b_ip.tmp" && mv -f "${COORD_DIR}/head_b_ip.tmp" "${COORD_DIR}/head_b_ip"
  fi
  if ! "${RAY_ENV[@]}" ray start --head --node-ip-address="${MY_IP}" --port="${RAY_PORT_B}" --node-manager-port=6412 --object-manager-port=6422 \
    --min-worker-port=21000 --max-worker-port=21999 --temp-dir="${RAY_TMP_B}" \
    --include-dashboard=false --num-cpus="${CPUS_PER_RAY}" >"${COORD_DIR}/ray_b_head.log" 2>&1; then
    echo "[multinode-30b][FATAL] Ray-B ray start --head failed:" >&2
    cat "${COORD_DIR}/ray_b_head.log" >&2 || true
    exit 1
  fi

  # Sync OUT_DIR and EXP_TAG from A:head (master) via shared filesystem.
  waited=0
  while [[ ! -f "${COORD_DIR}/env.sh" ]]; do
    if [[ -f "${COORD_DIR}/abort" ]]; then
      echo "[multinode-30b][FATAL] B:head saw abort from A:head before env.sh" >&2
      exit 1
    fi
    if (( waited >= 600 )); then
      echo "[multinode-30b][FATAL] B:head timed out waiting for ${COORD_DIR}/env.sh" >&2
      exit 1
    fi
    sleep 2
    waited=$((waited + 2))
  done
  # shellcheck disable=SC1091
  source "${COORD_DIR}/env.sh"
  echo "[multinode-30b] B:head synced OUT_DIR=${OUT_DIR} EXP_TAG=${EXP_TAG}"

  # Wait locally for Ray-B nodes (driver runs on B:head, a member of Ray-B).
  wait_for_ray_nodes "${HEAD_B_IP}:${RAY_PORT_B}" "${EXPECTED_NODES_PER_JOB}" 600
  printf '%s:%s\n' "${MY_IP}" "${RAY_PORT_B}" > "${COORD_DIR}/ray_b_ready.tmp" && mv -f "${COORD_DIR}/ray_b_ready.tmp" "${COORD_DIR}/ray_b_ready"

  # Wait for A:head's go signal (immediate in split_exclusive, after job-a in job_serial).
  waited=0
  while [[ ! -f "${COORD_DIR}/go_b" ]]; do
    if [[ -f "${COORD_DIR}/abort" ]]; then
      echo "[multinode-30b][FATAL] B:head saw abort from A:head while waiting for go_b" >&2
      exit 1
    fi
    if (( waited >= 14400 )); then
      echo "[multinode-30b][FATAL] B:head timed out waiting for ${COORD_DIR}/go_b" >&2
      exit 1
    fi
    sleep 2
    waited=$((waited + 2))
  done

  RC_B=0
  run_job "job-b" "${HEAD_B_IP}:${RAY_PORT_B}" "${TRAIN_FILE_B}" "${VAL_FILE_B}" "${STEPS_B}" "${MAX_RESP_B}" "${ROLLOUT_N_B}" "${BATCH_SIZE_B}" "${MINI_BATCH_SIZE_B}" "off_policy" || RC_B=$?
  echo "[multinode-30b] B:head finished job-b exit_b=${RC_B}"
  printf 'RC_B=%d\n' "${RC_B}" > "${COORD_DIR}/job_b_done.tmp" && mv -f "${COORD_DIR}/job_b_done.tmp" "${COORD_DIR}/job_b_done"
  JOB_B_DONE_WRITTEN=1
  sleep 2
  exit "${RC_B}"
fi

# ------------------------------------------------------------------ #
# RANK=0 (shared:head or A:head): Orchestrate NexScheduler + Ray + Jobs
# ------------------------------------------------------------------ #
mkdir -p "${RAY_TMP_A}" "${RAY_TMP_B}" "${RAY_TMP_C}"
SCHED_PID=""
A_DONE_NORMAL=0
cleanup() {
  if [[ "${HEAD_A_IDX}" -ne "${HEAD_B_IDX}" && -d "${COORD_DIR}" ]]; then
    if [[ "${A_DONE_NORMAL}" -eq 0 ]]; then
      touch "${COORD_DIR}/abort" 2>/dev/null || true
    else
      rm -rf "${COORD_DIR}" 2>/dev/null || true
    fi
  fi
  echo "[multinode-30b] Cleaning up NexScheduler and Ray-A ..."
  if [[ -n "${SCHED_PID}" ]]; then
    kill "${SCHED_PID}" 2>/dev/null || true
  fi
  ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

if [[ "${HEAD_A_IDX}" -ne "${HEAD_B_IDX}" ]]; then
  mkdir -p "${COORD_DIR}"
  # Do NOT delete head_b_ip, ray_b_ready, ray_b_head.log, or job_b_done here:
  # B:head may have already written them before A:head finishes startup.
  rm -f "${COORD_DIR}/abort" "${COORD_DIR}/go_b"
  printf 'OUT_DIR=%q\nEXP_TAG=%q\n' "${OUT_DIR}" "${EXP_TAG}" > "${COORD_DIR}/env.sh.tmp"
  mv -f "${COORD_DIR}/env.sh.tmp" "${COORD_DIR}/env.sh"
fi

if [[ "${MY_ROLE}" == "shared:head" ]]; then
  echo "[multinode-30b] Starting Ray-A (${HEAD_A_IP}:${RAY_PORT_A}), Ray-B (${HEAD_B_IP}:${RAY_PORT_B})$( [[ "${NUM_JOBS}" -ge 3 ]] && printf ', Ray-C (%s:%s)' "${HEAD_C_IP}" "${RAY_PORT_C}" ) on shared train head ${MY_IP} ..."
  "${RAY_ENV[@]}" ray start --head --node-ip-address="${MY_IP}" --port="${RAY_PORT_A}" --node-manager-port=6411 --object-manager-port=6421 \
    --min-worker-port=20000 --max-worker-port=20999 --temp-dir="${RAY_TMP_A}" \
    --include-dashboard=false --num-cpus="${CPUS_PER_RAY}" --resources="${TRAIN_RES_JSON}" >/dev/null
  "${RAY_ENV[@]}" ray start --head --node-ip-address="${MY_IP}" --port="${RAY_PORT_B}" --node-manager-port=6412 --object-manager-port=6422 \
    --min-worker-port=21000 --max-worker-port=21999 --temp-dir="${RAY_TMP_B}" \
    --include-dashboard=false --num-cpus="${CPUS_PER_RAY}" --resources="${TRAIN_RES_JSON}" >/dev/null
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    "${RAY_ENV[@]}" ray start --head --node-ip-address="${MY_IP}" --port="${RAY_PORT_C}" --node-manager-port=6413 --object-manager-port=6423 \
      --min-worker-port=22000 --max-worker-port=22999 --temp-dir="${RAY_TMP_C}" \
      --include-dashboard=false --num-cpus="${CPUS_PER_RAY}" --resources="${TRAIN_RES_JSON}" >/dev/null
  fi
else
  echo "[multinode-30b] Starting Ray-A head on ${HEAD_A_IP}:${RAY_PORT_A} ..."
  "${RAY_ENV[@]}" ray start --head --node-ip-address="${MY_IP}" --port="${RAY_PORT_A}" --node-manager-port=6411 --object-manager-port=6421 \
    --min-worker-port=20000 --max-worker-port=20999 --temp-dir="${RAY_TMP_A}" \
    --include-dashboard=false --num-cpus="${CPUS_PER_RAY}" >/dev/null
fi

# Wait until all Ray clusters have expected nodes (and labels) joined.
wait_for_ray_nodes "${HEAD_A_IP}:${RAY_PORT_A}" "${EXPECTED_NODES_PER_JOB}" 600
if [[ "${HEAD_A_IDX}" -eq "${HEAD_B_IDX}" ]]; then
  wait_for_tcp_port "${HEAD_B_IP}" "${RAY_PORT_B}" 600
  wait_for_ray_nodes "${HEAD_B_IP}:${RAY_PORT_B}" "${EXPECTED_NODES_PER_JOB}" 600
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    wait_for_tcp_port "${HEAD_C_IP}" "${RAY_PORT_C}" 600
    wait_for_ray_nodes "${HEAD_C_IP}:${RAY_PORT_C}" "${EXPECTED_NODES_PER_JOB}" 600
  fi
else
  # Ray-B head runs on a separate pod; wait for B:head's local readiness marker.
  waited=0
  while [[ ! -f "${COORD_DIR}/ray_b_ready" ]]; do
    if [[ -f "${COORD_DIR}/job_b_done" ]]; then
      echo "[multinode-30b][FATAL] B:head failed before Ray-B became ready (${COORD_DIR}):" | tee -a "${OUT_DIR}/boot.log" >&2
      cat "${COORD_DIR}/job_b_done" 2>/dev/null | tee -a "${OUT_DIR}/boot.log" >&2 || true
      [[ -f "${COORD_DIR}/ray_b_head.log" ]] && tail -n 40 "${COORD_DIR}/ray_b_head.log" | tee -a "${OUT_DIR}/boot.log" >&2 || true
      exit 1
    fi
    if ! is_ipv4 "${HEAD_B_IP}" && [[ -s "${COORD_DIR}/head_b_ip" ]]; then
      _hb_hint="$(tr -d '[:space:]' < "${COORD_DIR}/head_b_ip" 2>/dev/null || true)"
      if is_ipv4 "${_hb_hint}"; then
        HEAD_B_IP="${_hb_hint}"
      fi
    fi
    if (( waited % 15 == 0 )); then
      _cfiles="$(ls -1 "${COORD_DIR}" 2>/dev/null | tr '\n' ',' || true)"
      echo "[multinode-30b] Waiting for remote Ray-B head (${HEAD_B_IP}:${RAY_PORT_B}) to report ${EXPECTED_NODES_PER_JOB} ready nodes (coord_files=${_cfiles:-none}) ..." | tee -a "${OUT_DIR}/boot.log"
    fi
    if (( waited >= 600 )); then
      echo "[multinode-30b][FATAL] Timed out waiting for remote Ray-B head ${HEAD_B_IP}:${RAY_PORT_B} (COORD_DIR=${COORD_DIR})" | tee -a "${OUT_DIR}/boot.log" >&2
      ls -la "${COORD_DIR}" 2>&1 | tee -a "${OUT_DIR}/boot.log" >&2 || true
      if is_ipv4 "${HEAD_B_IP}"; then
        python3 -c "import socket,sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=3); s.close(); print('TCP_PROBE_OK')" "${HEAD_B_IP}" "${RAY_PORT_B}" 2>&1 | tee -a "${OUT_DIR}/boot.log" >&2 || true
      fi
      [[ -f "${COORD_DIR}/ray_b_head.log" ]] && tail -n 40 "${COORD_DIR}/ray_b_head.log" | tee -a "${OUT_DIR}/boot.log" >&2 || true
      exit 1
    fi
    sleep 3
    waited=$((waited + 3))
  done
  if ! is_ipv4 "${HEAD_B_IP}" && [[ -s "${COORD_DIR}/head_b_ip" ]]; then
    _hb_hint="$(tr -d '[:space:]' < "${COORD_DIR}/head_b_ip" 2>/dev/null || true)"
    is_ipv4 "${_hb_hint}" && HEAD_B_IP="${_hb_hint}"
  fi
  echo "[multinode-30b] Remote Ray-B (${HEAD_B_IP}:${RAY_PORT_B}) reported ready with ${EXPECTED_NODES_PER_JOB}/${EXPECTED_NODES_PER_JOB} nodes"
fi

SCHED_IP="$(resolve_ip "${SCHED_HOST}")"

if [[ "${EXP_MODE}" == "shared" ]]; then
  pkill -f "src\.api\.api_server.*--port ${SCHED_PORT}" 2>/dev/null || true
  sleep 1
  (
    cd "${SCHED_DIR}"
    exec env \
      NEXSCHEDULER_USE_SHAREGROUP=1 \
      NEXSCHEDULER_PHASE_POOL_GPUS="${TRAIN_POOL_GPUS}" \
      NEXSCHEDULER_HRRS_SWITCH_COST_WEIGHT="${SWITCH_COST_WEIGHT}" \
      NEXSCHEDULER_SCHEDULING_POLICY="${SCHED_POLICY}" \
      python3 -m src.api.api_server --host 0.0.0.0 --port "${SCHED_PORT}"
  ) > "${OUT_DIR}/scheduler.log" 2>&1 &
  SCHED_PID=$!

  for i in $(seq 1 60); do
    if curl -fsS --noproxy '*' "http://127.0.0.1:${SCHED_PORT}/health" >/dev/null 2>&1; then
      echo "[multinode-30b] NexScheduler healthy after ${i}s"
      break
    fi
    sleep 1
  done

  if [[ "${WAN_POOL_SLOTS}" -gt 0 ]]; then
    POOLS_JSON="{\"train\": ${TRAIN_POOL_GPUS}, \"wan\": ${WAN_POOL_SLOTS}}"
  else
    POOLS_JSON="{\"train\": ${TRAIN_POOL_GPUS}}"
  fi
  curl -fsS --noproxy '*' -X POST "http://127.0.0.1:${SCHED_PORT}/phase/configure" \
    -H "Content-Type: application/json" \
    -d "{\"total_gpus\": ${TRAIN_POOL_GPUS}, \"pools\": ${POOLS_JSON}, \"scheduling_policy\": \"${SCHED_POLICY}\", \"switch_cost_weight\": ${SWITCH_COST_WEIGHT}, \"reset\": true}" \
    | tee "${OUT_DIR}/configure.json"
  echo ""
  SCHED_URL="http://${SCHED_IP}:${SCHED_PORT}"
fi

T_START=$(date +%s)
RC_A=0
RC_B=0
RC_C=0

if [[ "${HEAD_A_IDX}" -ne "${HEAD_B_IDX}" ]]; then
  # Remote Ray-B head executes job-b locally; master executes job-a on Ray-A.
  if [[ "${EXP_MODE}" == "job_serial" ]]; then
    run_job "job-a" "${HEAD_A_IP}:${RAY_PORT_A}" "${TRAIN_FILE_A}" "${VAL_FILE_A}" "${STEPS_A}" "${MAX_RESP_A}" "${ROLLOUT_N_A}" "${BATCH_SIZE_A}" "${MINI_BATCH_SIZE_A}" "off_policy" || RC_A=$?
    touch "${COORD_DIR}/go_b"
  else
    touch "${COORD_DIR}/go_b"
    run_job "job-a" "${HEAD_A_IP}:${RAY_PORT_A}" "${TRAIN_FILE_A}" "${VAL_FILE_A}" "${STEPS_A}" "${MAX_RESP_A}" "${ROLLOUT_N_A}" "${BATCH_SIZE_A}" "${MINI_BATCH_SIZE_A}" "off_policy" || RC_A=$?
  fi
  echo "[multinode-30b] Waiting for remote job-b on ${HEAD_B_IP} to complete ..."
  while [[ ! -f "${COORD_DIR}/job_b_done" ]]; do
    sleep 3
  done
  # shellcheck disable=SC1091
  source "${COORD_DIR}/job_b_done"
elif [[ "${EXP_MODE}" == "job_serial" ]]; then
  run_job "job-a" "${HEAD_A_IP}:${RAY_PORT_A}" "${TRAIN_FILE_A}" "${VAL_FILE_A}" "${STEPS_A}" "${MAX_RESP_A}" "${ROLLOUT_N_A}" "${BATCH_SIZE_A}" "${MINI_BATCH_SIZE_A}" "off_policy" || RC_A=$?
  run_job "job-b" "${HEAD_B_IP}:${RAY_PORT_B}" "${TRAIN_FILE_B}" "${VAL_FILE_B}" "${STEPS_B}" "${MAX_RESP_B}" "${ROLLOUT_N_B}" "${BATCH_SIZE_B}" "${MINI_BATCH_SIZE_B}" "off_policy" || RC_B=$?
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    run_job "job-c" "${HEAD_C_IP}:${RAY_PORT_C}" "${TRAIN_FILE_C}" "${VAL_FILE_C}" "${STEPS_C}" "${MAX_RESP_C}" "${ROLLOUT_N_C}" "${BATCH_SIZE_C}" "${MINI_BATCH_SIZE_C}" "off_policy" || RC_C=$?
  fi
else
  run_job "job-a" "${HEAD_A_IP}:${RAY_PORT_A}" "${TRAIN_FILE_A}" "${VAL_FILE_A}" "${STEPS_A}" "${MAX_RESP_A}" "${ROLLOUT_N_A}" "${BATCH_SIZE_A}" "${MINI_BATCH_SIZE_A}" "off_policy" &
  PID_A=$!
  sleep 5
  run_job "job-b" "${HEAD_B_IP}:${RAY_PORT_B}" "${TRAIN_FILE_B}" "${VAL_FILE_B}" "${STEPS_B}" "${MAX_RESP_B}" "${ROLLOUT_N_B}" "${BATCH_SIZE_B}" "${MINI_BATCH_SIZE_B}" "off_policy" &
  PID_B=$!
  PID_C=""
  if [[ "${NUM_JOBS}" -ge 3 ]]; then
    sleep 5
    run_job "job-c" "${HEAD_C_IP}:${RAY_PORT_C}" "${TRAIN_FILE_C}" "${VAL_FILE_C}" "${STEPS_C}" "${MAX_RESP_C}" "${ROLLOUT_N_C}" "${BATCH_SIZE_C}" "${MINI_BATCH_SIZE_C}" "off_policy" &
    PID_C=$!
  fi
  wait "${PID_A}" || RC_A=$?
  wait "${PID_B}" || RC_B=$?
  if [[ -n "${PID_C}" ]]; then
    wait "${PID_C}" || RC_C=$?
  fi
fi

A_DONE_NORMAL=1

T_END=$(date +%s)
WALL_S=$((T_END - T_START))
echo "[multinode-30b] Finished EXP_MODE=${EXP_MODE} num_jobs=${NUM_JOBS} policy=${SCHED_POLICY} wall=${WALL_S}s exit_a=${RC_A} exit_b=${RC_B} exit_c=${RC_C}"

ALLOC_NPUS=$((NEEDED_NODES * NPUS_PER_NODE))
if [[ "${NUM_JOBS}" -ge 3 ]]; then
  TOTAL_STEPS=$((STEPS_A + STEPS_B + STEPS_C))
else
  TOTAL_STEPS=$((STEPS_A + STEPS_B))
fi
TIMELINE_ARG=""
if [[ "${EXP_MODE}" == "shared" ]]; then
  curl -fsS --noproxy '*' "http://127.0.0.1:${SCHED_PORT}/phase/timeline" > "${OUT_DIR}/phase_timeline.json"
  TIMELINE_ARG="${OUT_DIR}/phase_timeline.json"
fi

python3 - "${WALL_S}" "${ALLOC_NPUS}" "${TOTAL_STEPS}" "${EXP_MODE}" "${SCHED_POLICY}" "${SHARED_TRAIN_POOL}" "${TIMELINE_ARG}" <<'PY'
import json, math, sys
wall_s = float(sys.argv[1])
alloc_npus = int(sys.argv[2])
total_steps = int(sys.argv[3])
mode = sys.argv[4]
policy = sys.argv[5]
shared_pool = sys.argv[6]
tl_path = sys.argv[7]

npu_hours = alloc_npus * wall_s / 3600.0
npu_h_per_step = npu_hours / max(1, total_steps)
steps_per_hour = total_steps / max(1e-9, wall_s / 3600.0)

def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100.0 * len(s)) - 1))
    return s[idx]

print("\n=== Scheduling Benchmark Summary ===")
print(f"mode={mode} shared_train_pool={shared_pool} policy={policy} alloc_npus={alloc_npus} total_steps={total_steps}")
print(f"wall_s={wall_s:.1f}s npu_hours={npu_hours:.3f} npu_hours_per_step={npu_h_per_step:.3f} steps_per_hour={steps_per_hour:.1f}")

if tl_path:
    tl = json.load(open(tl_path))
    events = tl.get("events", [])
    grants = [e for e in events if e.get("event") == "PHASE_GRANTED"]
    comps = [e for e in events if e.get("event") == "PHASE_COMPLETED"]
    queued = [e for e in events if e.get("event") == "PHASE_QUEUED"]

    train_comps = [e for e in comps if e.get("pool") == "train" and e.get("status") == "ok"]
    train_compute_s = sum(e["duration_s"] for e in train_comps if e.get("phase") == "train")
    train_sync_s = sum(e["duration_s"] for e in train_comps if e.get("phase") == "weight_sync")
    train_aux_s = sum(e["duration_s"] for e in train_comps if e.get("phase") == "aux")
    train_busy_s = train_compute_s + train_sync_s + train_aux_s
    util_pct = 100.0 * train_busy_s / max(1e-9, wall_s)
    bubble_pct = max(0.0, 100.0 - util_pct)

    train_grants = [e for e in grants if e.get("pool") == "train"]
    train_waits = [e["wait_s"] for e in train_grants]
    switches = sum(
        1 for i in range(1, len(train_grants)) if train_grants[i]["job_id"] != train_grants[i - 1]["job_id"]
    )
    wan_grants = [e for e in grants if e.get("pool") == "wan"]
    wan_waits = [e["wait_s"] for e in wan_grants]
    wan_dur = sum(e["duration_s"] for e in comps if e.get("pool") == "wan" and e.get("status") == "ok")

    print(f"pools={tl.get('pools')} grants={len(grants)} queued={len(queued)} completions={len(comps)} train_switches={switches}")
    print(f"train_busy_s={train_busy_s:.1f}s (train={train_compute_s:.1f}s sync={train_sync_s:.1f}s aux={train_aux_s:.1f}s) util={util_pct:.1f}% bubble={bubble_pct:.1f}%")
    if train_waits:
        print(f"train_wait_avg={sum(train_waits)/len(train_waits):.2f}s p95={pct(train_waits, 95):.2f}s max={max(train_waits):.2f}s")
    if wan_waits:
        print(f"wan_wait_avg={sum(wan_waits)/len(wan_waits):.2f}s p95={pct(wan_waits, 95):.2f}s max={max(wan_waits):.2f}s active_wan_s={wan_dur:.1f}s")
    print("job_traces=", json.dumps(tl.get("job_traces", {}), indent=2))
PY

echo "[multinode-30b] TensorBoard logs under: ${OUT_DIR}/tb"
if [[ "${RC_A}" -ne 0 || "${RC_B}" -ne 0 || "${RC_C}" -ne 0 ]]; then
  exit 1
fi
