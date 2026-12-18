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
"""Step/Phase-level NexScheduler orchestration plugin for verl V1 PPOTrainer.

Registers trainer mode ``nexscheduler_sync`` (opt-in via
``+trainer.v1.trainer_mode=nexscheduler_sync`` or
``trainer.v1.trainer_mode=nexscheduler_sync``). Leaves the stock ``sync``
trainer completely untouched.

Each training step is split into three explicitly scheduled Phases against a
NexScheduler API server (``/phase/register_job``, ``/phase/acquire``,
``/phase/complete``):
  1. ``rollout``     — acquire lease -> submit prompts & sample -> sleep replicas -> release lease
  2. ``train``       — acquire lease -> old_log_prob / ref / adv / update_actor -> release lease
  3. ``weight_sync`` — acquire lease -> update_weights (wakes replicas) -> release lease

When ``NEXSCHEDULER_URL`` is unset/empty, all phase calls become transparent
no-ops so the trainer degrades cleanly to standard ``PPOTrainerSync``.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

from verl.trainer.ppo.v1.trainer_base import KVBatchMeta, register_trainer
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.debug import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class NexSchedulerPhaseClient:
    """Thin stdlib HTTP client for NexScheduler's ``/phase/*`` endpoints.

    Uses ``ProxyHandler({})`` so in-cluster localhost/pod HTTP calls never get
    intercepted by corporate/platform ``HTTP(S)_PROXY`` env vars.
    """

    def __init__(
        self,
        base_url: str,
        job_id: str,
        gpu_count: int,
        *,
        policy: str = "on_policy",
        model_size_hint: str | None = None,
        algo: str | None = None,
        domain: str | None = None,
        request_timeout: float | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.job_id = job_id
        self.gpu_count = max(1, int(gpu_count))
        self.policy = policy
        self.model_size_hint = model_size_hint
        self.algo = algo
        self.domain = domain
        # None -> wait indefinitely while queued by HRRS (no artificial give-up).
        self.request_timeout = request_timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post_json(self, path: str, payload: dict[str, Any], timeout: float | None = 30.0) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"NexScheduler POST {path} failed: HTTP {exc.code} {detail}") from exc

    def register_job(self) -> dict[str, Any]:
        res = self._post_json(
            "/phase/register_job",
            {
                "job_id": self.job_id,
                "model_size_hint": self.model_size_hint,
                "algo": self.algo,
                "domain": self.domain,
            },
            timeout=30.0,
        )
        logger.info(
            "[NexScheduler] registered job=%s group=%s members=%s",
            self.job_id,
            res.get("group_id"),
            res.get("group_members"),
        )
        return res

    def acquire(
        self,
        *,
        step: int,
        phase: str,
        gpu_count: int | None = None,
        pool: str = "default",
    ) -> dict[str, Any]:
        gpus = self.gpu_count if gpu_count is None else int(gpu_count)
        t0 = time.monotonic()
        logger.info(
            "[NexScheduler] job=%s step=%d phase=%s pool=%s requesting %d slots (policy=%s)",
            self.job_id,
            step,
            phase,
            pool,
            gpus,
            self.policy,
        )
        res = self._post_json(
            "/phase/acquire",
            {
                "job_id": self.job_id,
                "step": int(step),
                "phase": phase,
                "gpu_count": gpus,
                "pool": pool,
                "policy": self.policy,
                "timeout": self.request_timeout,
            },
            timeout=None if self.request_timeout is None else self.request_timeout + 30.0,
        )
        wall_wait = time.monotonic() - t0
        logger.info(
            "[NexScheduler] job=%s step=%d phase=%s GRANTED lease=%s group=%s "
            "wait=%.2fs hrrs=%.3f svc=%.2fs switch=%.2f",
            self.job_id,
            step,
            phase,
            res.get("lease_id"),
            res.get("group_id"),
            wall_wait,
            float(res.get("hrrs_score", 0.0)),
            float(res.get("service_time_hint", 0.0)),
            float(res.get("switch_cost", 0.0)),
        )
        return res

    def complete(self, lease_id: str, *, duration_seconds: float, status: str = "ok") -> dict[str, Any]:
        res = self._post_json(
            "/phase/complete",
            {
                "lease_id": lease_id,
                "duration_seconds": float(duration_seconds),
                "status": status,
            },
            timeout=30.0,
        )
        logger.info(
            "[NexScheduler] job=%s COMPLETED lease=%s phase=%s duration=%.2fs status=%s free_gpus=%s",
            self.job_id,
            lease_id,
            res.get("phase"),
            duration_seconds,
            status,
            res.get("free_gpus"),
        )
        return res

    @contextmanager
    def phase_lease(
        self,
        *,
        step: int,
        phase: str,
        gpu_count: int | None = None,
        pool: str = "default",
        timing_raw: dict[str, float] | None = None,
    ) -> Iterator[dict[str, Any]]:
        t_req = time.monotonic()
        grant = self.acquire(step=step, phase=phase, gpu_count=gpu_count, pool=pool)
        wait_s = time.monotonic() - t_req
        if timing_raw is not None:
            timing_raw[f"nexscheduler/wait_{phase}"] = timing_raw.get(f"nexscheduler/wait_{phase}", 0.0) + wait_s
        lease_id = grant["lease_id"]
        t_exec = time.monotonic()
        status = "ok"
        try:
            yield grant
        except BaseException:
            status = "failed"
            raise
        finally:
            dur = time.monotonic() - t_exec
            try:
                self.complete(lease_id, duration_seconds=dur, status=status)
            except Exception:
                logger.exception(
                    "[NexScheduler] failed to complete lease=%s for job=%s phase=%s",
                    lease_id,
                    self.job_id,
                    phase,
                )


@register_trainer("nexscheduler_sync")
class PPOTrainerNexSchedulerSync(PPOTrainerSync):
    """Step/Phase-scheduled synchronous PPO trainer backed by NexScheduler."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._phase_client: NexSchedulerPhaseClient | None = None
        self._rollout_lease: tuple[str, float] | None = None

        sched_url = os.environ.get("NEXSCHEDULER_URL", "").strip()
        if sched_url:
            default_gpus = int(self.config.trainer.n_gpus_per_node) * int(self.config.trainer.nnodes)
            gpu_count = int(os.environ.get("NEXSCHEDULER_PHASE_GPUS", str(default_gpus)))
            job_id = os.environ.get("NEXSCHEDULER_JOB_ID") or str(self.config.trainer.experiment_name)
            policy = os.environ.get("NEXSCHEDULER_WINDOW_POLICY", "on_policy")
            model_hint = os.environ.get("NEXSCHEDULER_MODEL_HINT") or os.path.basename(
                str(self.config.actor_rollout_ref.model.path).rstrip("/")
            )
            algo = str(self.config.algorithm.adv_estimator)
            self._phase_client = NexSchedulerPhaseClient(
                base_url=sched_url,
                job_id=job_id,
                gpu_count=gpu_count,
                policy=policy,
                model_size_hint=model_hint,
                algo=algo,
            )

    def on_init_end(self):
        if self._phase_client is not None:
            self._phase_client.register_job()
            with self._phase_client.phase_lease(step=0, phase="weight_sync"):
                self.checkpoint_manager.update_weights(self.global_steps)
        else:
            super().on_init_end()

    def prepare_step(self) -> dict:
        if self._phase_client is not None:
            # Acquire ROLLOUT lease BEFORE submitting prompts to vLLM so rollout
            # execution is strictly gated by NexScheduler's HRRS grant.
            t_req = time.monotonic()
            grant = self._phase_client.acquire(step=self.global_steps, phase="rollout")
            wait_s = time.monotonic() - t_req
            self.timing_raw["nexscheduler/wait_rollout"] = (
                self.timing_raw.get("nexscheduler/wait_rollout", 0.0) + wait_s
            )
            self._rollout_lease = (grant["lease_id"], time.monotonic())
        return super().prepare_step()

    def _release_rollout_lease(self, status: str = "ok") -> None:
        if self._phase_client is not None and self._rollout_lease is not None:
            lease_id, t_start = self._rollout_lease
            self._rollout_lease = None
            dur = time.monotonic() - t_start
            self._phase_client.complete(lease_id, duration_seconds=dur, status=status)

    def on_sample_end(self):
        try:
            super().on_sample_end()
        finally:
            # Replicas are now asleep (KV cache + weights released); release ROLLOUT lease
            # immediately so another ShareGroup job can interleave before our TRAIN phase.
            self._release_rollout_lease(status="ok")

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        # 1. ROLLOUT phase (lease acquired in prepare_step, released in on_sample_end).
        try:
            with marked_timer("gen", timing_raw, color="red"):
                self.on_sample_begin()
                batch, off_policy_metrics = self.replay_buffer.sample(
                    global_steps=self.global_steps,
                    partition_id="train",
                    batch_size=sample_batch_size,
                )
                metrics.update(off_policy_metrics)
                batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                self.on_sample_end()
        except BaseException:
            self._release_rollout_lease(status="failed")
            raise

        # 2. TRAIN phase (acquire lease -> reward/old_log_prob/ref/adv/update_actor -> release).
        def _run_train_phase(b: KVBatchMeta) -> KVBatchMeta:
            if self.reward_loop_manager.reward_loop_worker_handles is None:
                with marked_timer("reward", timing_raw, color="yellow"):
                    b = self._compute_reward_colocate(b, metrics=metrics)

            b = self._balance_batch(b, metrics=metrics)

            with marked_timer("old_log_prob", timing_raw, color="blue"):
                b = self._compute_old_log_prob(b, metrics=metrics)

            if self.use_reference_policy:
                with marked_timer("ref", timing_raw, color="olive"):
                    b = self._compute_ref_log_prob(b, metrics=metrics)

            if self.use_critic:
                with marked_timer("values", timing_raw, color="cyan"):
                    b = self._compute_values(b, metrics=metrics)

            with marked_timer("adv", timing_raw, color="brown"):
                b = self._compute_advantage(b, metrics=metrics)

            if self.use_critic:
                with marked_timer("update_critic", timing_raw, color="pink"):
                    b = self._update_critic(b, metrics=metrics)

            if self.config.trainer.critic_warmup <= self.global_steps:
                with marked_timer("update_actor", timing_raw, color="red"):
                    b = self._update_actor(b, metrics=metrics)
            return b

        if self._phase_client is not None:
            with self._phase_client.phase_lease(
                step=self.global_steps, phase="train", timing_raw=timing_raw
            ):
                batch = _run_train_phase(batch)
        else:
            batch = _run_train_phase(batch)

        return batch

    def on_step_end(self):
        if self._phase_client is not None:
            with self._phase_client.phase_lease(
                step=self.global_steps, phase="weight_sync", timing_raw=self.timing_raw
            ):
                with marked_timer("update_weights", self.timing_raw, color="red"):
                    self.checkpoint_manager.update_weights(self.global_steps)
        else:
            super().on_step_end()


@register_trainer("nexscheduler_separate_async")
class PPOTrainerNexSchedulerSeparateAsync(PPOTrainerSeparateAsync):
    """Cross-DC disaggregated async PPO trainer with NexScheduler multi-pool gating.

    Designed for ``actor_rollout_ref.hybrid_engine=False`` + ``checkpoint_engine.backend=crossdc_http``:
      - Standalone rollout runs asynchronously on the inference cluster/pool.
      - ``train`` phase acquires a lease from ``NEXSCHEDULER_TRAIN_POOL`` (default ``"default"``).
      - ``weight_sync`` phase acquires a lease from ``NEXSCHEDULER_WAN_POOL`` (default ``"default"``)
        so multiple jobs never congest the cross-DC WAN link concurrently.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._phase_client: NexSchedulerPhaseClient | None = None
        self._train_pool = os.environ.get("NEXSCHEDULER_TRAIN_POOL", "default").strip() or "default"
        raw_wan_pool = os.environ.get("NEXSCHEDULER_WAN_POOL", "default").strip()
        self._wan_pool: str | None = None if raw_wan_pool.lower() in ("", "none", "off", "disabled") else raw_wan_pool
        default_gpus = int(self.config.trainer.n_gpus_per_node) * int(self.config.trainer.nnodes)
        self._train_gpus = int(os.environ.get("NEXSCHEDULER_PHASE_GPUS", str(default_gpus)))
        default_wan_slots = 1 if (self._wan_pool and self._wan_pool != "default") else self._train_gpus
        self._wan_slots = int(os.environ.get("NEXSCHEDULER_WAN_SLOTS", str(default_wan_slots)))
        self._sync_holds_train = os.environ.get("NEXSCHEDULER_SYNC_HOLDS_TRAIN", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self._job_registered = False

        sched_url = os.environ.get("NEXSCHEDULER_URL", "").strip()
        if sched_url:
            job_id = os.environ.get("NEXSCHEDULER_JOB_ID") or str(self.config.trainer.experiment_name)
            policy = os.environ.get("NEXSCHEDULER_WINDOW_POLICY", "off_policy")
            model_hint = os.environ.get("NEXSCHEDULER_MODEL_HINT") or os.path.basename(
                str(self.config.actor_rollout_ref.model.path).rstrip("/")
            )
            algo = str(self.config.algorithm.adv_estimator)
            self._phase_client = NexSchedulerPhaseClient(
                base_url=sched_url,
                job_id=job_id,
                gpu_count=self._train_gpus,
                policy=policy,
                model_size_hint=model_hint,
                algo=algo,
            )

    def _ensure_registered(self) -> None:
        if self._phase_client is not None and not self._job_registered:
            self._phase_client.register_job()
            self._job_registered = True

    def _release_train_memory(self, *, suppress_errors: bool = False) -> None:
        """Flush async D2H offload and clear allocator cache on shared physical training NPUs."""
        if not self._sync_holds_train:
            return
        try:
            actor_wg = getattr(self, "actor_rollout_wg", None)
            if actor_wg is not None and hasattr(actor_wg, "release_device_memory"):
                actor_wg.release_device_memory(offload_actor=True)
            ref_wg = getattr(self, "ref_policy_wg", None)
            if (
                ref_wg is not None
                and ref_wg is not actor_wg
                and hasattr(ref_wg, "release_device_memory")
            ):
                ref_wg.release_device_memory(offload_actor=False)
        except Exception as exc:
            if suppress_errors:
                logger.warning("[NexScheduler] release_device_memory failed during unwinding: %s", exc)
            else:
                raise

    def _setup(self):
        if self._phase_client is not None and self._sync_holds_train:
            self._ensure_registered()
            with self._phase_client.phase_lease(
                step=0,
                phase="aux",
                pool=self._train_pool,
                gpu_count=self._train_gpus,
            ):
                failed = False
                try:
                    super()._setup()
                except BaseException:
                    failed = True
                    raise
                finally:
                    self._release_train_memory(suppress_errors=failed)
        else:
            super()._setup()

    @contextmanager
    def _weight_sync_lease(self, step: int, timing_raw: dict | None = None) -> Iterator[None]:
        """Acquire train (if physical-sharing) and/or wan leases around weight sync."""
        if self._phase_client is None:
            yield
            return
        if self._sync_holds_train and self._wan_pool and self._wan_slots > 0 and self._wan_pool != self._train_pool:
            with self._phase_client.phase_lease(
                step=step,
                phase="weight_sync",
                pool=self._train_pool,
                gpu_count=self._train_gpus,
                timing_raw=timing_raw,
            ):
                failed = False
                try:
                    with self._phase_client.phase_lease(
                        step=step,
                        phase="weight_sync",
                        pool=self._wan_pool,
                        gpu_count=self._wan_slots,
                        timing_raw=timing_raw,
                    ):
                        yield
                except BaseException:
                    failed = True
                    raise
                finally:
                    self._release_train_memory(suppress_errors=failed)
        elif self._sync_holds_train:
            with self._phase_client.phase_lease(
                step=step,
                phase="weight_sync",
                pool=self._train_pool,
                gpu_count=self._train_gpus,
                timing_raw=timing_raw,
            ):
                failed = False
                try:
                    yield
                except BaseException:
                    failed = True
                    raise
                finally:
                    self._release_train_memory(suppress_errors=failed)
        elif self._wan_pool and self._wan_slots > 0:
            with self._phase_client.phase_lease(
                step=step,
                phase="weight_sync",
                pool=self._wan_pool,
                gpu_count=self._wan_slots,
                timing_raw=timing_raw,
            ):
                yield
        else:
            yield

    def on_init_end(self):
        if self._phase_client is not None:
            self._ensure_registered()
            with self._weight_sync_lease(step=0):
                super().on_init_end()
        else:
            super().on_init_end()

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        # 1. Sample from async replay buffer (standalone rollout runs independently).
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps,
                partition_id="train",
                batch_size=sample_batch_size,
            )
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            self.on_sample_end()

        # 2. Gate the FSDP training compute on the train pool lease.
        def _run_train(b: KVBatchMeta) -> KVBatchMeta:
            if self.reward_loop_manager.reward_loop_worker_handles is None:
                with marked_timer("reward", timing_raw, color="yellow"):
                    b = self._compute_reward_colocate(b, metrics=metrics)
            b = self._balance_batch(b, metrics=metrics)
            with marked_timer("old_log_prob", timing_raw, color="blue"):
                b = self._compute_old_log_prob(b, metrics=metrics)
            if self.use_reference_policy:
                with marked_timer("ref", timing_raw, color="olive"):
                    b = self._compute_ref_log_prob(b, metrics=metrics)
            if self.use_critic:
                with marked_timer("values", timing_raw, color="cyan"):
                    b = self._compute_values(b, metrics=metrics)
            with marked_timer("adv", timing_raw, color="brown"):
                b = self._compute_advantage(b, metrics=metrics)
            if self.use_critic:
                with marked_timer("update_critic", timing_raw, color="pink"):
                    b = self._update_critic(b, metrics=metrics)
            if self.config.trainer.critic_warmup <= self.global_steps:
                with marked_timer("update_actor", timing_raw, color="red"):
                    b = self._update_actor(b, metrics=metrics)
            return b

        if self._phase_client is not None:
            with self._phase_client.phase_lease(
                step=self.global_steps,
                phase="train",
                pool=self._train_pool,
                gpu_count=self._train_gpus,
                timing_raw=timing_raw,
            ):
                failed = False
                try:
                    return _run_train(batch)
                except BaseException:
                    failed = True
                    raise
                finally:
                    self._release_train_memory(suppress_errors=failed)
        return _run_train(batch)

    def on_step_end(self):
        if self._phase_client is not None:
            with self._weight_sync_lease(step=self.global_steps, timing_raw=self.timing_raw):
                super().on_step_end()
        else:
            super().on_step_end()
