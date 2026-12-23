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
    for sub in ("profile", "delta_codec", "sparse_element_delta", "tile_uint16", "__init__"):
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

        for codec in ("overwrite_zlib", "sparse_element", "xor_zlib", "tile_uint16"):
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
                        f"[{codec}] expected >20x compression, ratio={m2['crossdc_http/compression_ratio']}",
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

    def test_profile_seed_sparse_raw_and_next_base(self):
        mod, _ = _load_crossdc_engine_module()
        actors, receivers = self._wire_cluster(
            mod.CrossDCHttpCheckpointEngine,
            num_actor=2,
            num_rollout=2,
            bucket_size=1 << 20,
            enable_delta=True,
            delta_codec="tile_uint16",
            profile=True,
            count_changes=True,
        )
        try:
            values = torch.zeros(65540, dtype=torch.int16)
            sd = {
                "w": values.view(torch.bfloat16),
                "fp32": torch.ones(3),
                "empty": torch.empty(0, dtype=torch.bfloat16),
            }
            seed, _ = self._run_sync_round(actors, receivers, sd, 0)
            self.assertEqual(seed["crossdc_http/seed"], 1)
            values[65535] = 0x7FC1
            values[65536] = -32768
            stats, results = self._run_sync_round(actors, receivers, sd, 1)
            self.assertEqual(stats.keys(), seed.keys())
            for result in results:
                self.assertTrue(torch.equal(result["w"].view(torch.int16), values))
                self.assertTrue(torch.equal(result["fp32"], sd["fp32"]))
            self.assertEqual(stats["crossdc_http/changed_elements"], 2)
            self.assertEqual(stats["crossdc_http/changed_bytes"], 3)
            self.assertEqual(stats["crossdc_http/compared_elements"], values.numel())
            self.assertEqual(stats["crossdc_http/unsupported_dtype_bytes"], 12)
            self.assertEqual(stats["crossdc_http/wire_bytes"], 13 + 8 + 8 + 12)
            self.assertGreater(stats["crossdc_http/http_post_seconds"], 0)
            self.assertGreater(stats["crossdc_http/weight_export_seconds"], 0)
            self.assertGreater(stats["crossdc_http/diff_seconds"], 0)
            for receiver in receivers:
                self.assertGreater(receiver.receive_stats["apply_seconds"], 0)
                self.assertGreater(receiver.receive_stats["decode_seconds"], 0)
            values.fill_(7)
            full, _ = self._run_sync_round(actors, receivers, sd, 2)
            self.assertEqual(full["crossdc_http/wire_bytes"], full["crossdc_http/raw_bytes"])
            values[42] = 8
            last, results = self._run_sync_round(actors, receivers, sd, 3)
            self.assertEqual(last["crossdc_http/changed_elements"], 1)
            for result in results:
                self.assertTrue(torch.equal(result["w"].view(torch.int16), values))
        finally:
            for engine in actors + receivers:
                engine.close()

    def test_tile16_loader_cannot_mutate_base_and_bad_frame_keeps_last_snapshot(self):
        mod, _ = _load_crossdc_engine_module()
        for buffered in (False, True):
            engine = mod.CrossDCHttpCheckpointEngine(
                bucket_size=1 << 20, enable_delta=True, delta_codec="tile_uint16", tile_buffered_decode=buffered
            )
            engine.receive_stats = {}
            shape = torch.Size([128])

            def decode(codec, body, engine=engine, shape=shape):
                return engine._decode_tensor_from_wire("w", shape, torch.bfloat16, codec, body).view(torch.int16)

            initial = bytes(256)
            changed = b"\x01\x00" + initial[2:]
            seed = decode("raw", initial)
            seed.fill_(7)
            codec, payload = mod.encode_wire(initial, changed, "tile_uint16")
            previous = decode(codec, payload)
            self.assertEqual(previous.tolist(), [1] + [0] * 127)
            previous.fill_(5)
            snapshot = engine._receiver_snapshot["w"][2]
            with self.assertRaises(ValueError):
                decode(codec, payload + b"x")
            self.assertIs(engine._receiver_snapshot["w"][2], snapshot)
            result = decode(*mod.encode_wire(changed, changed, "tile_uint16"))
            self.assertEqual(result.tolist(), [1] + [0] * 127)
            self.assertEqual(engine.receive_stats.get("tile_reused_snapshots", 0), int(buffered))
            self.assertEqual("tile_serialize_seconds" in engine.receive_stats, not buffered)
            self.assertIn("output_copy_seconds", engine.receive_stats)
            result[1] = 9
            final = decode(*mod.encode_wire(changed, initial, "xor_zlib"))
            self.assertFalse(final.any())
            self.assertTrue((previous == 5).all())
            engine.close()

    def test_many_tiny_tensors_respect_http_header_limit(self):
        mod, _ = _load_crossdc_engine_module()
        state = {f"model.layer.{i}.proj.weight": torch.zeros(32, dtype=torch.bfloat16) for i in range(650)}
        for delta in (True, False):
            actors, rollouts = self._wire_cluster(
                mod.CrossDCHttpCheckpointEngine,
                1,
                1,
                bucket_size=1 << 20,
                enable_delta=delta,
                delta_codec="tile_uint16",
                profile=True,
            )
            try:
                for step in (0, 1):
                    metrics, recvs = self._run_sync_round(actors, rollouts, state, step)
                    self.assertGreater(metrics["crossdc_http/buckets"], 1)
                    self.assertEqual(metrics["crossdc_http/compared_elements"], 0)
                    self.assertEqual(recvs[0].keys(), state.keys())
                    for name in state:
                        self.assertTrue(torch.equal(recvs[0][name], state[name]))
            finally:
                for engine in actors + rollouts:
                    engine.close()

    def test_parallel_tile16_preserves_order_versions_and_metrics(self):
        mod, _ = _load_crossdc_engine_module()
        cls = mod.CrossDCHttpCheckpointEngine
        for enc, dec in ((2, 2), (4, 2)):
            actors, receivers = self._wire_cluster(
                cls,
                2,
                2,
                bucket_size=1 << 20,
                enable_delta=True,
                delta_codec="tile_uint16",
                encode_workers=enc,
                decode_workers=dec,
                profile=True,
                count_changes=True,
            )
            try:
                tensors = {f"w{i}": torch.zeros(262144, dtype=torch.bfloat16) for i in range(7)}
                seed, _ = self._run_sync_round(actors, receivers, tensors, 0)
                self.assertGreater(seed["crossdc_http/buckets"], 1)
                for step in (1, 2, 3):
                    for i, tensor in enumerate(tensors.values()):
                        tensor[i + step] = step
                    if step == 2:
                        tensors["w3"].fill_(100)
                    stats, outputs = self._run_sync_round(actors, receivers, tensors, step)
                    self.assertEqual(stats["crossdc_http/encode_workers"], enc)
                    self.assertEqual(stats["crossdc_http/decode_workers"], dec)
                    self.assertEqual(stats["crossdc_http/compared_elements"], 7 * 262144)
                    self.assertEqual(stats["crossdc_http/changed_elements"], 6 + 262144 if step == 2 else 7)
                    self.assertEqual(stats["crossdc_http/raw_fallbacks"], int(step == 2))
                    self.assertEqual(stats["crossdc_http/tile_count"], 28)
                    self.assertGreater(stats["crossdc_http/encode_wait_seconds"], 0)
                    for eng, output in zip(receivers, outputs, strict=True):
                        self.assertEqual(list(output), list(tensors))
                        self.assertGreater(eng.receive_stats["decode_wait_seconds"], 0)
                        self.assertGreater(eng.receive_stats["output_copy_seconds"], 0)
                        for name, weight in tensors.items():
                            self.assertTrue(torch.equal(output[name].view(torch.int16), weight.view(torch.int16)))
            finally:
                for engine in actors + receivers:
                    engine.close()

    def test_invalid_parallel_configuration(self):
        mod, _ = _load_crossdc_engine_module()
        for opts in ({"encode_workers": 0}, {"decode_workers": -1}, {"decode_workers": 2}):
            with self.assertRaises(ValueError):
                mod.CrossDCHttpCheckpointEngine(bucket_size=1 << 20, **opts)

    def test_failed_parallel_export_discards_partial_baseline(self):
        mod, _ = _load_crossdc_engine_module()
        engine = mod.CrossDCHttpCheckpointEngine(
            bucket_size=1 << 20, enable_delta=True, delta_codec="tile_uint16", encode_workers=2, is_master=True
        )
        engine.init_process_group(rank=0, world_size=1, rollout_urls=[])

        def bad_source():
            for i in range(3):
                yield str(i), torch.zeros(16, dtype=torch.bfloat16)
            raise ValueError("interrupted export")

        try:
            with self.assertRaisesRegex(ValueError, "interrupted export"):
                asyncio.run(engine.send_weights(bad_source(), 1))
            self.assertEqual(engine._sender_snapshot, {})
        finally:
            engine.close()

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
                mod._post_bucket_with_retry(recv.url, _hdr(seq), b"abc", timeout=2.0, max_retries=1, retry_backoff=0.05)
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
            mod._post_bucket_with_retry(recv.url, _hdr(2), b"def", timeout=2.0, max_retries=1, retry_backoff=0.05)
            self.assertEqual(recv.queue.qsize(), 2)

            # Post-commit duplicate returns 200 without duplicating the queue entry.
            mod._post_bucket_with_retry(recv.url, _hdr(2), b"def", timeout=2.0, max_retries=1, retry_backoff=0.05)
            self.assertEqual(recv.queue.qsize(), 2)
            seqs = [recv.queue.get_nowait().seq, recv.queue.get_nowait().seq]
            self.assertEqual(seqs, [1, 2])
        finally:
            recv.close()

    def test_multi_sender_sharded_delta_and_dense_lossless(self):
        mod, _ = _load_crossdc_engine_module()
        cls = mod.CrossDCHttpCheckpointEngine

        # Multi-sender host-spreading topology selection.
        meta = [
            {"is_master": True, "recv_url": None, "host_ip": "10.0.0.1", "num_senders": 3},
            {"is_master": False, "recv_url": None, "host_ip": "10.0.0.1", "num_senders": 3},
            {"is_master": False, "recv_url": None, "host_ip": "10.0.0.2", "num_senders": 3},
            {"is_master": False, "recv_url": None, "host_ip": "10.0.0.2", "num_senders": 3},
            {"is_master": False, "recv_url": "http://10.0.0.3:9000/bucket", "host_ip": "10.0.0.3", "num_senders": 3},
        ]
        akw, rkw = cls.build_topology(4, 1, meta)
        self.assertEqual(akw["rank"], [0, 0, 0, -1])
        self.assertEqual(akw["sender_id"], [0, 2, 1, -1])
        self.assertEqual(rkw["num_senders"], [3])

        # Multi-sender Tile16 delta (seed + steady) and dense with chunked tensors.
        for enable_delta in (True, False):
            with self.subTest(enable_delta=enable_delta):
                kwargs = {
                    "bucket_size": 1 << 20,
                    "forward_mode": "tree",
                    "enable_delta": enable_delta,
                    "delta_codec": "tile_uint16",
                    "num_senders": 2,
                    "profile": True,
                }
                if enable_delta:
                    kwargs.update(encode_workers=2, decode_workers=2)
                actors, rollouts = self._wire_cluster(cls, num_actor=4, num_rollout=3, **kwargs)
                try:
                    sd1 = {
                        "layer.big0": torch.randn(1024, 768, dtype=torch.bfloat16),  # >1MB chunked in dense
                        "layer.big1": torch.randn(1024, 768, dtype=torch.bfloat16),
                        "layer.s0": torch.randn(256, 256, dtype=torch.bfloat16),
                        "layer.s1": torch.randn(256, 256, dtype=torch.bfloat16),
                        "layer.gate": torch.randn(64, 64, dtype=torch.float32),
                    }
                    async def _round(sd, step):
                        async def _recv(eng):
                            got = {}
                            async for name, t in eng.receive_weights(global_steps=step):
                                got[name] = t.clone()
                            return got

                        r_tasks = [asyncio.create_task(_recv(e)) for e in rollouts]
                        s_tasks = [
                            asyncio.create_task(e.send_weights(((k, v) for k, v in sd.items()), global_steps=step))
                            for e in actors
                        ]
                        s_res = await asyncio.gather(*s_tasks)
                        r_res = await asyncio.gather(*r_tasks)
                        return s_res, r_res

                    s1, r1 = asyncio.run(_round(sd1, step=1))
                    active1 = [m for m in s1 if m]
                    self.assertEqual(len(active1), 2)
                    self.assertEqual(sum(m["crossdc_http/tensors"] for m in active1), len(sd1))
                    for got in r1:
                        self.assertEqual(set(got.keys()), set(sd1.keys()))
                        for k, ref in sd1.items():
                            self.assertTrue(torch.equal(got[k], ref), f"step1 mismatch on {k}")

                    if enable_delta:
                        sd2 = {k: v.clone() for k, v in sd1.items()}
                        sd2["layer.big0"][0, :16] += 0.05
                        sd2["layer.big1"][0, :16] -= 0.05
                        s2, r2 = asyncio.run(_round(sd2, step=2))
                        active2 = [m for m in s2 if m]
                        self.assertEqual(len(active2), 2)
                        self.assertEqual(sum(m["crossdc_http/delta_tensors"] for m in active2), 4.0)
                        for got in r2:
                            self.assertEqual(set(got.keys()), set(sd2.keys()))
                            for k, ref in sd2.items():
                                self.assertTrue(torch.equal(got[k], ref), f"step2 mismatch on {k}")
                finally:
                    for e in actors + rollouts:
                        e.close()


if __name__ == "__main__":
    unittest.main()
