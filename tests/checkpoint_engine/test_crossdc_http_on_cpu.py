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
"""CPU unit tests for CrossDCHttpCheckpointEngine (zero-disk streaming, P2P, Delta)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch

VERL_ROOT = Path(__file__).resolve().parents[2]


def _load_crossdc_engine_module():
    """Import crossdc_http_checkpoint_engine cleanly without Ray / vLLM / NPU."""
    # Provide minimal verl.checkpoint_engine.base + ensure_async_iterator stubs
    # so the test runs on plain CPU Python with only torch installed.
    saved = {}
    base_mod = types.ModuleType("verl.checkpoint_engine.base")

    @dataclass
    class TensorMeta:
        name: str
        shape: torch.Size
        dtype: torch.dtype
        chunk_offset: int
        chunk_size: int
        offset: int | None

    class CheckpointEngineRegistry:
        _registry: dict = {}

        @classmethod
        def register(cls, backend: str):
            def wrapper(klass):
                cls._registry[backend] = klass
                return klass

            return wrapper

    class CheckpointEngine:
        pass

    async def ensure_async_iterator(it):
        if hasattr(it, "__aiter__"):
            async for item in it:
                yield item
        else:
            for item in it:
                yield item

    async def split_weight_chunks(weights, bucket_size: int, meta_only: bool = False):
        async for name, weight in ensure_async_iterator(weights):
            buf = weight.view(-1).view(torch.uint8)
            chunk_offset = 0
            while chunk_offset < weight.nbytes:
                chunk_size = min(bucket_size, weight.nbytes - chunk_offset)
                tm = TensorMeta(
                    name=name,
                    shape=weight.shape,
                    dtype=weight.dtype,
                    chunk_offset=chunk_offset,
                    chunk_size=chunk_size,
                    offset=None,
                )
                yield tm, (None if meta_only else buf[chunk_offset : chunk_offset + chunk_size])
                chunk_offset += chunk_size

    async def merge_weight_chunks(chunks, bucket_size: int):
        merge_name = merge_weight = merge_buf = None
        merge_offset = 0
        async for tm, chunk in chunks:
            nbytes = tm.shape.numel() * tm.dtype.itemsize
            if nbytes <= bucket_size:
                yield tm.name, chunk.view(tm.dtype).view(tm.shape)
                continue
            if merge_weight is None:
                merge_name = tm.name
                merge_weight = torch.empty(tm.shape, dtype=tm.dtype, device=chunk.device)
                merge_buf = merge_weight.view(-1).view(torch.uint8)
                merge_offset = 0
            assert tm.name == merge_name and merge_offset == tm.chunk_offset
            merge_buf[tm.chunk_offset : tm.chunk_offset + tm.chunk_size] = chunk
            merge_offset += tm.chunk_size
            if tm.chunk_offset + tm.chunk_size == nbytes:
                yield merge_name, merge_weight
                merge_name = merge_weight = merge_buf = None
                merge_offset = 0

    base_mod.TensorMeta = TensorMeta
    base_mod.CheckpointEngineRegistry = CheckpointEngineRegistry
    base_mod.CheckpointEngine = CheckpointEngine
    base_mod.split_weight_chunks = split_weight_chunks
    base_mod.merge_weight_chunks = merge_weight_chunks

    utils_mod = types.ModuleType("verl.workers.rollout.utils")
    utils_mod.ensure_async_iterator = ensure_async_iterator

    # Load the real migrated crossdc_delta package from verl/checkpoint_engine/crossdc_delta.
    delta_pkg_dir = VERL_ROOT / "verl/checkpoint_engine/crossdc_delta"
    delta_pkg = types.ModuleType("verl.checkpoint_engine.crossdc_delta")
    delta_pkg.__path__ = [str(delta_pkg_dir)]

    stubs = {
        "verl": types.ModuleType("verl"),
        "verl.checkpoint_engine": types.ModuleType("verl.checkpoint_engine"),
        "verl.checkpoint_engine.base": base_mod,
        "verl.checkpoint_engine.crossdc_delta": delta_pkg,
        "verl.workers": types.ModuleType("verl.workers"),
        "verl.workers.rollout": types.ModuleType("verl.workers.rollout"),
        "verl.workers.rollout.utils": utils_mod,
    }
    for k, v in stubs.items():
        saved[k] = sys.modules.get(k)
        sys.modules[k] = v

    # Execute crossdc_delta submodules + __init__.py under the stubbed package name.
    for sub in ("delta_codec", "sparse_element_delta", "__init__"):
        fqn = (
            "verl.checkpoint_engine.crossdc_delta"
            if sub == "__init__"
            else f"verl.checkpoint_engine.crossdc_delta.{sub}"
        )
        sub_spec = importlib.util.spec_from_file_location(fqn, str(delta_pkg_dir / f"{sub}.py"))
        assert sub_spec is not None and sub_spec.loader is not None
        sub_mod = delta_pkg if sub == "__init__" else importlib.util.module_from_spec(sub_spec)
        if sub != "__init__":
            saved[fqn] = sys.modules.get(fqn)
            sys.modules[fqn] = sub_mod
            setattr(delta_pkg, sub, sub_mod)
        sub_spec.loader.exec_module(sub_mod)

    try:
        spec = importlib.util.spec_from_file_location(
            "_test_crossdc_http_engine",
            str(VERL_ROOT / "verl/checkpoint_engine/crossdc_http_checkpoint_engine.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_test_crossdc_http_engine"] = mod
        spec.loader.exec_module(mod)
        return mod, CheckpointEngineRegistry
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class CrossDCHttpCheckpointEngineTest(unittest.TestCase):
    def _run_sync_round(self, engines_actor, engines_rollout, state_dict, step: int):
        async def _go():
            async def _recv_one(eng):
                got = {}
                async for name, t in eng.receive_weights(global_steps=step):
                    got[name] = t.clone()
                return got

            recv_tasks = [asyncio.create_task(_recv_one(e)) for e in engines_rollout]
            send_tasks = [
                asyncio.create_task(e.send_weights(((k, v) for k, v in state_dict.items()), global_steps=step))
                for e in engines_actor
            ]
            send_metrics = await asyncio.gather(*send_tasks)
            recvs = await asyncio.gather(*recv_tasks)
            return send_metrics[0], recvs

        return asyncio.run(_go())

    def _wire_cluster(self, cls, num_actor: int, num_rollout: int, **kwargs):
        actors = [cls(is_master=(i == 0), **kwargs) for i in range(num_actor)]
        rollouts = [cls(is_master=False, **kwargs) for _ in range(num_rollout)]
        meta = [e.prepare() for e in actors] + [e.prepare() for e in rollouts]
        akw, rkw = cls.build_topology(num_actor, num_rollout, meta)
        for i, e in enumerate(actors):
            e.init_process_group(**{k: v[i] for k, v in akw.items()})
        for i, e in enumerate(rollouts):
            e.init_process_group(**{k: v[i] for k, v in rkw.items()})
        return actors, rollouts

    def test_dense_streaming_all_forward_modes_with_chunking(self):
        mod, reg = _load_crossdc_engine_module()
        self.assertIn("crossdc_http", reg._registry)
        cls = mod.CrossDCHttpCheckpointEngine

        # Include one tensor larger than 1MB bucket to exercise split/merge chunking.
        sd = {
            "model.embed_tokens.weight": torch.randn(1024, 768, dtype=torch.bfloat16),  # 1.57 MB
            "model.layers.0.self_attn.q_proj.weight": torch.randn(256, 256, dtype=torch.bfloat16),
            "model.layers.0.mlp.gate.weight": torch.randn(64, 256, dtype=torch.float32),
        }

        for mode in ("direct", "chain", "tree"):
            with self.subTest(forward_mode=mode):
                actors, rollouts = self._wire_cluster(
                    cls, num_actor=2, num_rollout=3, bucket_size=1 << 20, forward_mode=mode, enable_delta=False
                )
                try:
                    metrics, recvs = self._run_sync_round(actors, rollouts, sd, step=1)
                    self.assertGreater(metrics["crossdc_http/buckets"], 1)
                    for r in recvs:
                        self.assertEqual(set(r.keys()), set(sd.keys()))
                        for k, ref in sd.items():
                            self.assertEqual(r[k].dtype, ref.dtype)
                            self.assertTrue(torch.equal(r[k], ref), f"mismatch on {k} in mode={mode}")
                finally:
                    for e in actors + rollouts:
                        e.close()

    def test_in_memory_delta_lossless_and_high_compression(self):
        mod, _ = _load_crossdc_engine_module()
        cls = mod.CrossDCHttpCheckpointEngine

        for codec in ("overwrite_zlib", "sparse_element", "xor_zlib"):
            with self.subTest(delta_codec=codec):
                actors, rollouts = self._wire_cluster(
                    cls,
                    num_actor=1,
                    num_rollout=2,
                    bucket_size=2 << 20,
                    forward_mode="tree",
                    enable_delta=True,
                    delta_codec=codec,
                )
                try:
                    torch.manual_seed(42)
                    w_big = torch.randn(512, 512, dtype=torch.bfloat16)
                    w_small = torch.randn(64, 64, dtype=torch.bfloat16)
                    sd1 = {"layer.big": w_big.clone(), "layer.small": w_small.clone()}

                    # Step 1 (seed): full raw transfer.
                    m1, recvs1 = self._run_sync_round(actors, rollouts, sd1, step=1)
                    self.assertEqual(m1["crossdc_http/delta_tensors"], 0.0)
                    for r in recvs1:
                        for k, ref in sd1.items():
                            self.assertTrue(torch.equal(r[k], ref))

                    # Step 2 (steady): simulate realistic RL update where >99% of BF16 weights are unchanged.
                    w_big2 = w_big.clone()
                    w_big2[0, :64] += 0.01  # tiny sparse update
                    w_small2 = w_small.clone()  # completely unchanged
                    sd2 = {"layer.big": w_big2, "layer.small": w_small2}

                    m2, recvs2 = self._run_sync_round(actors, rollouts, sd2, step=2)
                    self.assertEqual(m2["crossdc_http/delta_tensors"], 2.0)
                    self.assertLess(
                        m2["crossdc_http/compression_ratio"],
                        0.05,
                        f"[{codec}] expected >20x compression on sparse RL delta, got ratio={m2['crossdc_http/compression_ratio']}",
                    )
                    for r in recvs2:
                        for k, ref in sd2.items():
                            self.assertTrue(
                                torch.equal(r[k], ref),
                                f"[{codec}] delta reconstruction mismatch on {k}",
                            )
                finally:
                    for e in actors + rollouts:
                        e.close()

    def test_receiver_stalled_consumer_does_not_false_ack_retries(self):
        import json

        mod, _ = _load_crossdc_engine_module()
        recv = mod._BucketHTTPReceiver(
            bind_ip="127.0.0.1",
            max_queue_items=2,
            http_timeout=0.5,
            max_retries=1,
        )
        try:
            def _hdr(seq: int) -> str:
                return json.dumps({"step": 1, "seq": seq, "is_last": False, "codec": "raw", "bucket_meta": []})

            # Fill the queue (maxsize=2) without draining.
            for seq in (0, 1):
                mod._post_bucket_with_retry(
                    recv.url, _hdr(seq), b"abc", timeout=2.0, max_retries=1, retry_backoff=0.05
                )
            self.assertEqual(recv.queue.qsize(), 2)

            # Next bucket must fail with HTTP 500 when consumer is stalled, AND a retry
            # must keep failing instead of returning a false 200 duplicate.
            for _ in range(2):
                with self.assertRaises(RuntimeError) as ctx:
                    mod._post_bucket_with_retry(
                        recv.url, _hdr(2), b"def", timeout=2.0, max_retries=1, retry_backoff=0.05
                    )
                self.assertIn("HTTP 500", str(ctx.exception))

            # Once consumer drains a slot, retrying seq=2 succeeds and enqueues exactly once.
            first = recv.queue.get_nowait()
            self.assertEqual(first.seq, 0)
            mod._post_bucket_with_retry(
                recv.url, _hdr(2), b"def", timeout=2.0, max_retries=1, retry_backoff=0.05
            )
            self.assertEqual(recv.queue.qsize(), 2)

            # Post-commit duplicate returns 200 without duplicating the queue entry.
            mod._post_bucket_with_retry(
                recv.url, _hdr(2), b"def", timeout=2.0, max_retries=1, retry_backoff=0.05
            )
            self.assertEqual(recv.queue.qsize(), 2)
            seqs = [recv.queue.get_nowait().seq, recv.queue.get_nowait().seq]
            self.assertEqual(seqs, [1, 2])
        finally:
            recv.close()


if __name__ == "__main__":
    unittest.main()
