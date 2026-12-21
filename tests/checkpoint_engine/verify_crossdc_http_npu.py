# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""End-to-end Ascend NPU verification for CrossDCHttpCheckpointEngine.

Splits an 8-NPU node into disaggregated trainer (2 NPUs, FSDP) + rollout (6 NPUs)
worker groups, registers ``backend="crossdc_http"`` into verl's real
``CheckpointEngineManager``, and verifies:
  1. Zero-disk streaming HTTP/TCP weight sync (forward_mode=tree) with bit-exact
     weight verification against the HuggingFace checkpoint.
  2. Multi-step in-memory delta sync (step 1 full seed -> step 2
     & step 3 delta), reporting wire compression ratio and sync time.

Usage on Ascend 910B (8 cards):
  cd /root/work/wxt/verl-crossdc
  python3 tests/checkpoint_engine/verify_crossdc_http_npu.py \
      --model /root/work/models/Qwen3-0.6B \
      --forward-mode tree --enable-delta --steps 3
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time

import ray

from tests.checkpoint_engine.test_utils import create_rollout_worker_group, create_trainer_worker_group
from verl.checkpoint_engine import CheckpointEngineManager
from verl.checkpoint_engine.crossdc_delta import WIRE_CODECS
from verl.single_controller.ray.base import RayResourcePool, split_resource_pool
from verl.utils.device import get_device_name
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig


async def _run(args: argparse.Namespace) -> None:
    os.environ.setdefault("RAY_AUTH_MODE", "disabled")
    os.environ.setdefault("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1")
    ray.init(
        runtime_env={
            "env_vars": {
                "NO_PROXY": "localhost,127.0.0.1",
                "no_proxy": "localhost,127.0.0.1",
                "VERL_LOGGING_LEVEL": "INFO",
            }
        }
    )
    try:
        ce_cfg = CheckpointEngineConfig(
            backend="crossdc_http",
            update_weights_bucket_megabytes=args.bucket_mb,
            engine_kwargs={
                "crossdc_http": {
                    "forward_mode": args.forward_mode,
                    "enable_delta": args.enable_delta,
                    "delta_codec": args.delta_codec,
                    "bandwidth_limit_mbps": args.bw_mbps,
                    "target_device": "cpu",
                    "profile": bool(args.profile_csv),
                    "profile_csv": args.profile_csv,
                    "count_changes": args.count_changes,
                }
            },
        )
        model_cfg = HFModelConfig(path=args.model, use_remove_padding=True)
        rollout_cfg = RolloutConfig(name="vllm", checkpoint_engine=ce_cfg)

        total_npus = args.num_trainer + args.num_rollout
        pool = RayResourcePool(process_on_nodes=[total_npus], max_colocate_count=3)
        pool.get_placement_groups(device_name=get_device_name())
        trainer_pool, rollout_pool = split_resource_pool(pool, [args.num_trainer, args.num_rollout])

        actor_wg = create_trainer_worker_group(trainer_pool, model_cfg, ce_cfg)
        actor_wg.reset()
        rollout_wg, replicas = await create_rollout_worker_group(
            rollout_pool, model_cfg, rollout_cfg, check_allclose=True
        )

        mgr = CheckpointEngineManager(config=ce_cfg, actor_wg=actor_wg, replicas=replicas)
        for step in range(1, args.steps + 1):
            t0 = time.monotonic()
            metrics = await mgr.update_weights(global_steps=step)
            dt = time.monotonic() - t0
            rollout_wg.check_weights()
            print(
                f"[verify-crossdc-http] step={step} PASS  wall={dt:.2f}s  "
                f"raw_mb={metrics.get('crossdc_http/raw_mb', 0):.2f}  "
                f"wire_mb={metrics.get('crossdc_http/wire_mb', 0):.2f}  "
                f"ratio={metrics.get('crossdc_http/compression_ratio', 1.0):.4f}  "
                f"eff_mbps={metrics.get('crossdc_http/effective_mbps', 0):.1f}",
                flush=True,
            )
    finally:
        ray.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/work/models/Qwen3-0.6B")
    ap.add_argument("--num-trainer", type=int, default=2)
    ap.add_argument("--num-rollout", type=int, default=4)
    ap.add_argument("--bucket-mb", type=int, default=128)
    ap.add_argument("--forward-mode", choices=["direct", "chain", "tree"], default="tree")
    ap.add_argument("--enable-delta", action="store_true")
    ap.add_argument(
        "--delta-codec",
        choices=WIRE_CODECS,
        default="overwrite_zlib",
    )
    ap.add_argument("--profile-csv", help="Manager-side per-sync CSV path")
    ap.add_argument("--count-changes", action="store_true", help="Extra CPU scan with --profile-csv")
    ap.add_argument("--bw-mbps", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
