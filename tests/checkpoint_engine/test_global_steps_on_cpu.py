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

import asyncio
import csv
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from verl.checkpoint_engine import base
from verl.checkpoint_engine.base import CheckpointEngineWorker
from verl.workers.engine_workers import ActorRolloutRefWorker


class _FakeTrainerEngine:
    def __init__(self):
        self.weights = [("w", object())]

    def get_per_tensor_param(self):
        return iter(self.weights), None


class _FakeCheckpointEngine:
    def __init__(self):
        self.sent_global_steps = None
        self.received_global_steps = None
        self.sent_weights = None

    async def send_weights(self, weights, global_steps=None):
        self.sent_global_steps = global_steps
        self.sent_weights = list(weights)

    def receive_weights(self, global_steps=None):
        self.received_global_steps = global_steps

        async def _weights():
            yield "w", object()

        return _weights()


class _FakeServerAdapter:
    def __init__(self):
        self.global_steps = None
        self.weights = None

    async def update_weights(self, weights, global_steps=None, **kwargs):
        self.global_steps = global_steps
        self.weights = [item async for item in weights]


def test_actor_worker_passes_global_steps_to_checkpoint_engine_send():
    checkpoint_engine = _FakeCheckpointEngine()
    worker = ActorRolloutRefWorker.__new__(ActorRolloutRefWorker)
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(
            checkpoint_engine=SimpleNamespace(backend="modelexpress"),
        ),
    )
    worker.actor = SimpleNamespace(engine=_FakeTrainerEngine())
    worker.checkpoint_engine = checkpoint_engine

    asyncio.run(
        ActorRolloutRefWorker.update_weights.__wrapped__(
            worker,
            global_steps=17,
            mode="auto",
        )
    )

    assert checkpoint_engine.sent_global_steps == 17
    assert checkpoint_engine.sent_weights == worker.actor.engine.weights


def test_checkpoint_worker_passes_global_steps_to_receive_and_rollout_update():
    checkpoint_engine = _FakeCheckpointEngine()
    server_adapter = _FakeServerAdapter()
    worker = CheckpointEngineWorker.__new__(CheckpointEngineWorker)
    worker.checkpoint_engine = checkpoint_engine
    worker.server_adapter = server_adapter

    asyncio.run(
        CheckpointEngineWorker.update_weights.__wrapped__(
            worker,
            global_steps=17,
        )
    )

    assert checkpoint_engine.received_global_steps == 17
    assert server_adapter.global_steps == 17
    assert [name for name, _tensor in server_adapter.weights] == ["w"]


def test_http_manager_writes_one_profile_per_step(tmp_path, monkeypatch):
    output = tmp_path / "sync.csv"
    manager = base.CheckpointEngineManager.__new__(base.CheckpointEngineManager)
    manager.backend = "crossdc_http"
    options = dict(profile=True, profile_csv=str(output), enable_delta=True, delta_codec="tile_uint16")
    manager.config = SimpleNamespace(engine_kwargs={"crossdc_http": options})
    manager.replicas = [SimpleNamespace(workers=[object(), object()])]
    for name in (
        "abort_replicas",
        "release_kv_cache_replicas",
        "resume_kv_cache_replicas",
        "resume_generation_replicas",
    ):
        setattr(manager, name, AsyncMock())
    manager.build_process_group = Mock()
    manager.actor_wg = Mock(world_size=2)
    manager.actor_wg.update_weights.return_value = [{"crossdc_http/raw_mb": 1.5}, {}]
    manager.actor_wg.execute_checkpoint_engine.return_value = []
    rollout = Mock(world_size=2)
    rollout.update_weights.return_value = [dict(decode_seconds=0.5), dict(decode_seconds=0.75)]
    rollout.execute_checkpoint_engine.return_value = []
    monkeypatch.setattr(base, "RayWorkerGroup", Mock(return_value=rollout))
    monkeypatch.setattr(base, "RayClassWithInitArgs", Mock())
    monkeypatch.setattr(base.ray, "get", lambda results: results)
    for step in (0, 1):
        metrics = asyncio.run(base.CheckpointEngineManager.update_weights.__wrapped__(manager, global_steps=step))
        assert metrics["crossdc_http/max_decode_seconds"] == 0.75
        assert metrics["crossdc_http/e2e_sync_seconds"] > 0
    options["profile"] = False
    metrics = asyncio.run(base.CheckpointEngineManager.update_weights.__wrapped__(manager, global_steps=2))
    assert metrics == {"crossdc_http/raw_mb": 1.5}
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["step"] for r in rows] == ["0", "1"]
    assert rows[0]["codec"] == "tile_uint16"
    assert rows[0]["raw_mb"] == "1.5"
    assert rows[1]["max_decode_seconds"] == "0.75"


def test_http_worker_returns_adapter_window_with_receiver_stats():
    engine = _FakeCheckpointEngine()
    engine.receive_stats = {"queue_wait_seconds": 0.0}
    worker = SimpleNamespace(checkpoint_engine=engine, server_adapter=_FakeServerAdapter())
    result = asyncio.run(CheckpointEngineWorker.update_weights.__wrapped__(worker, global_steps=3))
    assert result["queue_wait_seconds"] == 0
    assert result["engine_update_seconds"] > 0
