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
"""Cross-DC streaming HTTP/TCP CheckpointEngine (zero-disk, optional P2P & Delta).

Implements ``verl.checkpoint_engine.CheckpointEngine`` under backend name
``"crossdc_http"`` so cross-datacenter weight synchronization integrates
natively into verl's ``CheckpointEngineRegistry`` / ``CheckpointEngineManager``
rather than running as an out-of-band disk-dump sidecar.

Design highlights:
  1. **Zero-disk streaming**: Actor rank 0 packs ``(name, tensor)`` chunks into
     fixed-size byte buckets in memory and pushes them over HTTP/TCP directly
     to rollout workers' embedded HTTP receivers; rollout workers stream
     received tensors straight out of ``receive_weights()`` into vLLM/SGLang
     via ``ServerAdapter.update_weights()`` without writing/re-reading a 60GB
     safetensors checkpoint.
  2. **Three P2P fan-out modes** (preserving our NexRL cross-DC topologies):
       * ``"direct"`` — actor pushes every bucket directly to all rollout ranks.
       * ``"chain"``  — actor sends each bucket once over the cross-DC link to
         rollout rank 0, which cut-through relays it along a chain (0->1->...->N-1)
         over intra-DC links so cross-DC egress stays O(1) instead of O(N).
       * ``"tree"``   — rollout rank 0 fans out in parallel to all peers (2-hop)
         so cross-DC egress is still O(1) with lower latency than a deep chain.
  3. **In-memory lossless Delta compression** (``enable_delta=True``):
     Actor and rollout maintain per-parameter CPU snapshots. On steady steps
     (``step > 1`` and matching shape/dtype), actor XORs current vs. snapshot,
     compresses the sparse byte stream with zlib (or ships raw if uncompressible),
     and rollout XOR-reconstructs bit-exact BF16/FP32 tensors in RAM.
  4. **Link-rate pacing & retries**: Optional ``bandwidth_limit_mbps`` token-bucket
     throttler (for reproducible limited-bandwidth cross-DC experiments) and
     per-bucket HTTP retries so transient WAN drops do not fail a training step.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import os
import queue
import socket
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, AsyncGenerator, Generator
from urllib.parse import urlparse

import torch

from verl.checkpoint_engine.base import (
    CheckpointEngine,
    CheckpointEngineRegistry,
    TensorMeta,
    merge_weight_chunks,
    split_weight_chunks,
)
from verl.checkpoint_engine.crossdc_delta import (
    SUPPORTED_DELTA_CODECS,
    decode_tensor as crossdc_decode_tensor,
    encode_tensor as crossdc_encode_tensor,
)
from verl.workers.rollout.utils import ensure_async_iterator

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "torch.float32": torch.float32,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float64": torch.float64,
    "torch.int64": torch.int64,
    "torch.int32": torch.int32,
    "torch.int16": torch.int16,
    "torch.int8": torch.int8,
    "torch.uint8": torch.uint8,
    "torch.bool": torch.bool,
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_BY_NAME["torch.float8_e4m3fn"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _DTYPE_BY_NAME["torch.float8_e5m2"] = torch.float8_e5m2


def _serialize_meta(bucket_meta: dict[str, TensorMeta]) -> list[dict[str, Any]]:
    return [
        {
            "name": m.name,
            "shape": list(m.shape),
            "dtype": str(m.dtype),
            "chunk_offset": int(m.chunk_offset),
            "chunk_size": int(m.chunk_size),
            "offset": int(m.offset),
        }
        for m in bucket_meta.values()
    ]


def _deserialize_meta(entries: list[dict[str, Any]]) -> dict[str, TensorMeta]:
    out: dict[str, TensorMeta] = {}
    for e in entries:
        dt = _DTYPE_BY_NAME.get(e["dtype"])
        if dt is None:
            raise ValueError(f"Unsupported tensor dtype in crossdc_http header: {e['dtype']!r}")
        out[e["name"]] = TensorMeta(
            name=e["name"],
            shape=torch.Size(e["shape"]),
            dtype=dt,
            chunk_offset=int(e["chunk_offset"]),
            chunk_size=int(e["chunk_size"]),
            offset=int(e["offset"]),
        )
    return out


class _BandwidthLimiter:
    """Thread-safe token-bucket pacer for simulating limited WAN egress."""

    def __init__(self, mbps: float) -> None:
        self.bytes_per_sec = max(0.0, float(mbps)) * 1_000_000.0 / 8.0
        self._lock = threading.Lock()
        self._next_free = 0.0

    def wait(self, nbytes: int) -> None:
        if self.bytes_per_sec <= 0 or nbytes <= 0:
            return
        delay = nbytes / self.bytes_per_sec
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_free)
            self._next_free = start + delay
            sleep_s = start - now
        if sleep_s > 0:
            time.sleep(sleep_s)


def _get_node_ip() -> str:
    try:
        import ray

        if ray.is_initialized():
            return ray.util.get_node_ip_address().strip("[]")
    except Exception:
        pass
    return "127.0.0.1"


def _post_bucket_with_retry(
    url: str,
    header_json: str,
    payload: bytes,
    *,
    timeout: float,
    max_retries: int,
    retry_backoff: float,
    limiter: _BandwidthLimiter | None = None,
) -> None:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path or "/bucket"

    if limiter is not None:
        limiter.wait(len(payload))

    last_exc: Exception | None = None
    for attempt in range(1, max(1, max_retries) + 1):
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request(
                "POST",
                path,
                body=payload,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(len(payload)),
                    "Connection": "close",
                    "X-Bucket-Meta": header_json,
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return
            raise RuntimeError(f"HTTP {resp.status} from {url}: {body[:200]!r}")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries:
                sleep_s = retry_backoff * (2 ** (attempt - 1))
                logger.warning(
                    "[crossdc_http] POST %s failed (attempt %d/%d): %r; retrying in %.2fs",
                    url,
                    attempt,
                    max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    raise RuntimeError(f"[crossdc_http] POST {url} failed after {max_retries} attempts: {last_exc!r}") from last_exc


@dataclass
class _BucketItem:
    seq: int
    is_last: bool
    codec: str  # "raw" | "xor_zlib"
    bucket_meta: dict[str, TensorMeta]
    raw_bytes: bytes


class _BucketHTTPReceiver:
    """Embedded non-disk HTTP server that streams buckets straight into an in-memory queue."""

    def __init__(
        self,
        bind_ip: str,
        *,
        max_queue_items: int = 8,
        forward_peers: list[str] | None = None,
        http_timeout: float = 120.0,
        max_retries: int = 4,
        retry_backoff: float = 0.5,
    ) -> None:
        self.bind_ip = bind_ip
        self.queue: queue.Queue[_BucketItem] = queue.Queue(maxsize=max(2, max_queue_items))
        self.forward_peers: list[str] = list(forward_peers or [])
        self.http_timeout = http_timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._forward_pool = ThreadPoolExecutor(max_workers=max(1, min(8, len(self.forward_peers) or 1)))
        self._committed_seqs: set[int] = set()
        self._enqueued_seqs: set[int] = set()
        self._in_flight_seqs: set[int] = set()
        self._seq_lock = threading.Lock()
        self._step_id: int | None = None
        self._closed = False

        receiver = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
                return

            def _send_json(self, status: int, payload_obj: dict[str, Any]) -> None:
                body = json.dumps(payload_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                self.close_connection = True
                if self.path != "/bucket":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                seq: int | None = None
                step_id: int | None = None
                marked_in_flight = False
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b""
                    hdr_str = self.headers.get("X-Bucket-Meta", "{}")
                    hdr = json.loads(hdr_str)
                    seq = int(hdr["seq"])
                    is_last = bool(hdr.get("is_last", False))
                    codec = str(hdr.get("codec", "raw"))
                    step_id = int(hdr.get("step", 0))
                    meta = _deserialize_meta(hdr.get("bucket_meta", []))

                    with receiver._seq_lock:
                        if step_id != receiver._step_id:
                            receiver._step_id = step_id
                            receiver._committed_seqs.clear()
                            receiver._enqueued_seqs.clear()
                            receiver._in_flight_seqs.clear()
                        if seq in receiver._committed_seqs:
                            self._send_json(200, {"ok": True, "duplicate": True})
                            return
                        if seq in receiver._in_flight_seqs:
                            self._send_json(503, {"ok": False, "error": f"seq {seq} already in flight"})
                            return
                        receiver._in_flight_seqs.add(seq)
                        marked_in_flight = True
                        already_enqueued = seq in receiver._enqueued_seqs

                    # Cut-through intra-DC relay to downstream peers BEFORE/WITH local enqueue.
                    futs = []
                    if receiver.forward_peers:
                        for peer_url in receiver.forward_peers:
                            futs.append(
                                receiver._forward_pool.submit(
                                    _post_bucket_with_retry,
                                    peer_url,
                                    hdr_str,
                                    raw,
                                    timeout=receiver.http_timeout,
                                    max_retries=receiver.max_retries,
                                    retry_backoff=receiver.retry_backoff,
                                    limiter=None,  # intra-DC link is not WAN-throttled
                                )
                            )
                    if not already_enqueued:
                        put_timeout = max(0.2, receiver.http_timeout * 0.8)
                        receiver._put_item_with_timeout(
                            _BucketItem(
                                seq=seq,
                                is_last=is_last,
                                codec=codec,
                                bucket_meta=meta,
                                raw_bytes=raw,
                            ),
                            timeout=put_timeout,
                        )
                        with receiver._seq_lock:
                            if receiver._step_id == step_id:
                                receiver._enqueued_seqs.add(seq)
                    for fut in futs:
                        fut.result()

                    with receiver._seq_lock:
                        if receiver._step_id == step_id:
                            receiver._committed_seqs.add(seq)

                    self._send_json(200, {"ok": True})
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[crossdc_http] receiver do_POST failed (step=%s seq=%s): %r",
                        step_id,
                        seq,
                        exc,
                    )
                    try:
                        self._send_json(500, {"ok": False, "error": repr(exc)})
                    except Exception:
                        pass
                finally:
                    if marked_in_flight and seq is not None:
                        with receiver._seq_lock:
                            if receiver._step_id == step_id:
                                receiver._in_flight_seqs.discard(seq)

        class _ReusableHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _ReusableHTTPServer(("0.0.0.0", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        ip = f"[{self.bind_ip}]" if ":" in self.bind_ip else self.bind_ip
        return f"http://{ip}:{self.port}/bucket"

    def _put_item_with_timeout(self, item: _BucketItem, *, timeout: float) -> None:
        """Enqueue a bucket with bounded backpressure so stalled consumers fail fast."""
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            if self._closed:
                raise RuntimeError("[crossdc_http] receiver closed while enqueuing bucket")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"[crossdc_http] receiver queue full for {timeout:.1f}s while enqueuing seq={item.seq}"
                )
            try:
                self.queue.put(item, timeout=min(0.2, remaining))
                return
            except queue.Full:
                continue

    def set_forward_peers(self, peers: list[str]) -> None:
        self.forward_peers = list(peers)
        self._forward_pool.shutdown(wait=False)
        self._forward_pool = ThreadPoolExecutor(max_workers=max(1, min(8, len(self.forward_peers) or 1)))

    def close(self) -> None:
        self._closed = True
        try:
            self._server.shutdown()
            self._server.server_close()
        finally:
            self._forward_pool.shutdown(wait=False)


def _tensor_to_bytes_cpu(t: torch.Tensor) -> bytes:
    """Convert any tensor (CPU/CUDA/NPU) to contiguous raw uint8 bytes on CPU."""
    cpu_u8 = t.detach().contiguous().view(-1).view(torch.uint8).to("cpu", non_blocking=False)
    return cpu_u8.numpy().tobytes()


def _bytes_to_uint8_tensor(raw: bytes) -> torch.Tensor:
    """Zero-copy writable CPU uint8 tensor from raw bytes."""
    buf = bytearray(raw)
    return torch.frombuffer(buf, dtype=torch.uint8)


@CheckpointEngineRegistry.register("crossdc_http")
class CrossDCHttpCheckpointEngine(CheckpointEngine):
    """Zero-disk streaming HTTP/TCP checkpoint engine for cross-DC RL weight sync.

    Engine kwargs (via ``rollout.checkpoint_engine.engine_kwargs.crossdc_http``):
      * ``forward_mode`` (str): ``"direct"`` | ``"chain"`` | ``"tree"`` (default ``"tree"``).
      * ``enable_delta`` (bool): Enable lossless in-memory delta compression
        between consecutive weight sync steps (default ``False``).
      * ``delta_codec`` (str): Delta codec to use when ``enable_delta=True``:
        ``"overwrite_zlib"`` (course-2 byte-run OVERWRITE + zlib, magic ``NXD2``; default),
        ``"sparse_element"`` (course-2 BF16 element LEB128 varint delta, magic ``NXSE``),
        or ``"xor_zlib"`` (byte-wise XOR + zlib).
      * ``delta_zlib_level`` (int): zlib level 1..9 for ``xor_zlib`` (default ``1``).
      * ``bandwidth_limit_mbps`` (float): Optional WAN egress rate cap in Mbps
        (``0`` = unlimited, default ``0.0``).
      * ``http_timeout`` (float): Per-bucket HTTP timeout seconds (default ``120.0``).
      * ``max_retries`` (int): Per-bucket HTTP retry attempts (default ``4``).
      * ``retry_backoff`` (float): Initial retry backoff seconds (default ``0.5``).
      * ``max_queue_items`` (int): Receiver in-memory ring depth (default ``8``).
      * ``target_device`` (str | None): Device for yielded tensors on rollout side
        (``None`` = keep on CPU for shm/copy; or ``"auto"`` / ``"npu"`` / ``"cuda"`` / ``"cpu"``).
    """

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        forward_mode: str = "tree",
        enable_delta: bool = False,
        delta_codec: str = "overwrite_zlib",
        delta_zlib_level: int = 1,
        bandwidth_limit_mbps: float = 0.0,
        http_timeout: float = 120.0,
        max_retries: int = 4,
        retry_backoff: float = 0.5,
        max_queue_items: int = 8,
        target_device: str | None = None,
    ) -> None:
        if forward_mode not in ("direct", "chain", "tree"):
            raise ValueError(f"forward_mode must be 'direct'|'chain'|'tree', got {forward_mode!r}")
        valid_codecs = (*SUPPORTED_DELTA_CODECS, "xor_zlib")
        if delta_codec not in valid_codecs:
            raise ValueError(f"delta_codec must be one of {valid_codecs}, got {delta_codec!r}")
        self.bucket_size = max(1 << 20, int(bucket_size))
        self.is_master = bool(is_master)
        self.forward_mode = forward_mode
        self.enable_delta = bool(enable_delta)
        self.delta_codec = delta_codec
        self.delta_zlib_level = int(delta_zlib_level)
        self.bandwidth_limit_mbps = float(bandwidth_limit_mbps)
        self.http_timeout = float(http_timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.max_queue_items = int(max_queue_items)
        self.target_device = target_device

        self.rank: int = -1
        self.world_size: int = 0
        self.target_urls: list[str] = []
        self._receiver: _BucketHTTPReceiver | None = None
        self._send_pool: ThreadPoolExecutor | None = None
        self._step_counter: int = 0

        # Per-parameter CPU byte snapshots for lossless XOR+zlib in-memory delta sync.
        self._sender_snapshot: dict[str, tuple[tuple[int, ...], str, bytes]] = {}
        self._receiver_snapshot: dict[str, tuple[tuple[int, ...], str, bytes]] = {}

    # ------------------------------------------------------------------ #
    # Lifecycle: prepare -> build_topology -> init_process_group -> finalize
    # ------------------------------------------------------------------ #
    def prepare(self) -> dict[str, Any]:
        # Rollout workers (and non-master workers that might receive) lazily bind an
        # embedded HTTP receiver once and reuse its port across steps.
        if not self.is_master and self._receiver is None:
            bind_ip = _get_node_ip()
            self._receiver = _BucketHTTPReceiver(
                bind_ip=bind_ip,
                max_queue_items=self.max_queue_items,
                http_timeout=self.http_timeout,
                max_retries=self.max_retries,
                retry_backoff=self.retry_backoff,
            )
            logger.info("[crossdc_http] embedded receiver listening on %s", self._receiver.url)
        return {
            "is_master": self.is_master,
            "recv_url": self._receiver.url if self._receiver is not None else None,
        }

    @classmethod
    def build_topology(
        cls,
        actor_wg_world_size: int,
        rollout_world_size: int,
        metadata: list[dict[str, Any]],
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        rollout_meta = metadata[actor_wg_world_size : actor_wg_world_size + rollout_world_size]
        rollout_urls = [m["recv_url"] for m in rollout_meta]
        if any(not u for u in rollout_urls):
            raise RuntimeError(f"[crossdc_http] rollout worker missing recv_url in prepare(): {rollout_meta}")

        # Actor rank 0 sends; other actor ranks consume generator without sending.
        actor_kwargs = {
            "rank": [0] + [-1] * (actor_wg_world_size - 1),
            "world_size": [rollout_world_size + 1] * actor_wg_world_size,
            "rollout_urls": [rollout_urls] * actor_wg_world_size,
        }
        rollout_kwargs = {
            "rank": list(range(1, rollout_world_size + 1)),
            "world_size": [rollout_world_size + 1] * rollout_world_size,
            "rollout_urls": [rollout_urls] * rollout_world_size,
        }
        return actor_kwargs, rollout_kwargs

    def init_process_group(self, rank: int, world_size: int, rollout_urls: list[str]) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)

        if self.rank == 0:
            if self.forward_mode == "direct" or len(rollout_urls) <= 1:
                self.target_urls = list(rollout_urls)
            else:
                # "chain" and "tree": actor crosses WAN once to rollout rank 1 (index 0).
                self.target_urls = [rollout_urls[0]]
            if self._send_pool is not None:
                self._send_pool.shutdown(wait=False)
            self._send_pool = ThreadPoolExecutor(max_workers=max(1, min(8, len(self.target_urls))))
            logger.info(
                "[crossdc_http] actor rank0 topology mode=%s wan_targets=%d total_rollouts=%d delta=%s bw_mbps=%.1f",
                self.forward_mode,
                len(self.target_urls),
                len(rollout_urls),
                self.enable_delta,
                self.bandwidth_limit_mbps,
            )
        elif self.rank > 0:
            assert self._receiver is not None, "Rollout worker prepare() must run before init_process_group()"
            idx = self.rank - 1  # 0-based rollout index
            peers: list[str] = []
            if self.forward_mode == "chain" and idx + 1 < len(rollout_urls):
                peers = [rollout_urls[idx + 1]]
            elif self.forward_mode == "tree" and idx == 0 and len(rollout_urls) > 1:
                peers = list(rollout_urls[1:])
            self._receiver.set_forward_peers(peers)

    def finalize(self) -> None:
        # Keep embedded receiver socket & delta snapshots alive across steps so
        # steady steps reuse the port and compute true step-to-step deltas.
        if self._send_pool is not None:
            self._send_pool.shutdown(wait=True)
            self._send_pool = None

    def close(self) -> None:
        """Explicitly tear down embedded HTTP receiver and snapshots (for tests/shutdown)."""
        self.finalize()
        if self._receiver is not None:
            self._receiver.close()
            self._receiver = None
        self._sender_snapshot.clear()
        self._receiver_snapshot.clear()

    # ------------------------------------------------------------------ #
    # Delta helpers (course-2 NXD2 / NXSE codecs + optional XOR+zlib)
    # ------------------------------------------------------------------ #
    def _encode_chunk_for_wire(self, name: str, shape: torch.Size, dtype: torch.dtype, raw_bytes: bytes) -> tuple[str, bytes]:
        """Return (codec, wire_bytes) for one whole tensor when delta is enabled."""
        shape_t = tuple(int(d) for d in shape)
        dtype_s = str(dtype)
        prev = self._sender_snapshot.get(name)
        self._sender_snapshot[name] = (shape_t, dtype_s, raw_bytes)
        if not self.enable_delta or prev is None or prev[0] != shape_t or prev[1] != dtype_s or len(prev[2]) != len(raw_bytes):
            return "raw", raw_bytes

        if self.delta_codec in SUPPORTED_DELTA_CODECS:
            artifact = crossdc_encode_tensor(prev[2], raw_bytes, codec=self.delta_codec)
            if len(artifact) < len(raw_bytes):
                return self.delta_codec, artifact
            return "raw", raw_bytes

        # Fast vectorized uint8 XOR via torch on CPU.
        cur_u8 = _bytes_to_uint8_tensor(raw_bytes)
        prev_u8 = _bytes_to_uint8_tensor(prev[2])
        xor_bytes = torch.bitwise_xor(cur_u8, prev_u8).numpy().tobytes()
        compressed = zlib.compress(xor_bytes, level=self.delta_zlib_level)
        if len(compressed) < len(raw_bytes):
            return "xor_zlib", compressed
        return "raw", raw_bytes

    def _decode_tensor_from_wire(self, name: str, shape: torch.Size, dtype: torch.dtype, codec: str, wire_bytes: bytes) -> torch.Tensor:
        shape_t = tuple(int(d) for d in shape)
        dtype_s = str(dtype)
        if codec in SUPPORTED_DELTA_CODECS:
            prev = self._receiver_snapshot.get(name)
            if prev is None or prev[0] != shape_t or prev[1] != dtype_s:
                raise RuntimeError(
                    f"[crossdc_http] received {codec} delta for {name} without matching snapshot"
                )
            full_bytes = crossdc_decode_tensor(wire_bytes, prev[2])
            if self.enable_delta:
                self._receiver_snapshot[name] = (shape_t, dtype_s, full_bytes)
            return _bytes_to_uint8_tensor(full_bytes).view(dtype).view(shape)

        if codec == "xor_zlib":
            prev = self._receiver_snapshot.get(name)
            if prev is None or prev[0] != shape_t or prev[1] != dtype_s:
                raise RuntimeError(
                    f"[crossdc_http] received xor_zlib delta for {name} without matching snapshot"
                )
            xor_bytes = zlib.decompress(wire_bytes)
            xor_u8 = _bytes_to_uint8_tensor(xor_bytes)
            prev_u8 = _bytes_to_uint8_tensor(prev[2])
            full_u8 = torch.bitwise_xor(prev_u8, xor_u8)
            full_bytes = full_u8.numpy().tobytes()
            if self.enable_delta:
                self._receiver_snapshot[name] = (shape_t, dtype_s, full_bytes)
            return full_u8.view(dtype).view(shape)

        full_u8 = _bytes_to_uint8_tensor(wire_bytes)
        if self.enable_delta:
            self._receiver_snapshot[name] = (shape_t, dtype_s, wire_bytes)
        return full_u8.view(dtype).view(shape)

    # ------------------------------------------------------------------ #
    # Streaming send_weights / receive_weights
    # ------------------------------------------------------------------ #
    def _push_bucket(
        self,
        *,
        step_id: int,
        seq: int,
        is_last: bool,
        codec: str,
        bucket_meta: dict[str, TensorMeta],
        payload: bytes,
        limiter: _BandwidthLimiter | None,
    ) -> None:
        hdr_json = json.dumps(
            {
                "step": step_id,
                "seq": seq,
                "is_last": is_last,
                "codec": codec,
                "bucket_meta": _serialize_meta(bucket_meta),
            }
        )
        assert self._send_pool is not None
        futs = [
            self._send_pool.submit(
                _post_bucket_with_retry,
                url,
                hdr_json,
                payload,
                timeout=self.http_timeout,
                max_retries=self.max_retries,
                retry_backoff=self.retry_backoff,
                limiter=limiter,
            )
            for url in self.target_urls
        ]
        for fut in futs:
            fut.result()

    @torch.no_grad()
    async def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ) -> dict[str, float]:
        assert self.rank <= 0, "Only actor workers may call send_weights()"

        # Non-zero actor ranks still drain the generator (FSDP collective all-gather).
        if self.rank < 0:
            async for _, _ in ensure_async_iterator(weights):
                pass
            return {}

        self._step_counter += 1
        step_id = int(global_steps) if global_steps is not None else self._step_counter
        limiter = _BandwidthLimiter(self.bandwidth_limit_mbps) if self.bandwidth_limit_mbps > 0 else None

        t0 = time.monotonic()
        raw_total = 0
        wire_total = 0
        num_tensors = 0
        num_delta_tensors = 0
        seq = 0

        if self.enable_delta:
            # Per-tensor delta mode: pack encoded (raw or xor_zlib) payloads into buckets.
            # Separate buckets by codec ("raw" vs "xor_zlib") so receiver decodes cleanly.
            pending_codec: str | None = None
            pending_meta: dict[str, TensorMeta] = {}
            pending_chunks: list[bytes] = []
            pending_bytes = 0

            async def _flush_pending(is_last: bool) -> None:
                nonlocal seq, pending_codec, pending_meta, pending_chunks, pending_bytes, wire_total
                payload = b"".join(pending_chunks)
                wire_total += len(payload)
                await asyncio.to_thread(
                    self._push_bucket,
                    step_id=step_id,
                    seq=seq,
                    is_last=is_last,
                    codec=pending_codec or "raw",
                    bucket_meta=pending_meta,
                    payload=payload,
                    limiter=limiter,
                )
                seq += 1
                pending_codec = None
                pending_meta = {}
                pending_chunks = []
                pending_bytes = 0

            async for name, weight in ensure_async_iterator(weights):
                raw_bytes = _tensor_to_bytes_cpu(weight)
                raw_total += len(raw_bytes)
                num_tensors += 1
                codec, encoded = self._encode_chunk_for_wire(name, weight.shape, weight.dtype, raw_bytes)
                if codec != "raw":
                    num_delta_tensors += 1

                if pending_meta and (
                    codec != pending_codec or pending_bytes + len(encoded) > self.bucket_size
                ):
                    await _flush_pending(is_last=False)

                pending_codec = codec
                pending_meta[name] = TensorMeta(
                    name=name,
                    shape=weight.shape,
                    dtype=weight.dtype,
                    chunk_offset=0,
                    chunk_size=len(encoded),
                    offset=pending_bytes,
                )
                pending_chunks.append(encoded)
                pending_bytes += len(encoded)

            await _flush_pending(is_last=True)
        else:
            # Dense streaming mode: split tensors > bucket_size via verl's split_weight_chunks.
            bucket_meta: dict[str, TensorMeta] = {}
            chunks_buf: list[bytes] = []
            offset = 0

            async def _flush_dense(is_last: bool) -> None:
                nonlocal seq, bucket_meta, chunks_buf, offset, wire_total
                payload = b"".join(chunks_buf)
                wire_total += len(payload)
                await asyncio.to_thread(
                    self._push_bucket,
                    step_id=step_id,
                    seq=seq,
                    is_last=is_last,
                    codec="raw",
                    bucket_meta=bucket_meta,
                    payload=payload,
                    limiter=limiter,
                )
                seq += 1
                bucket_meta = {}
                chunks_buf = []
                offset = 0

            async for tensor_meta, chunk in split_weight_chunks(weights, self.bucket_size):
                assert chunk is not None
                chunk_bytes = chunk.detach().contiguous().to("cpu", non_blocking=False).numpy().tobytes()
                raw_total += len(chunk_bytes)
                if tensor_meta.chunk_offset == 0:
                    num_tensors += 1

                if bucket_meta and (offset + len(chunk_bytes) > self.bucket_size or tensor_meta.name in bucket_meta):
                    await _flush_dense(is_last=False)

                tensor_meta.offset = offset
                bucket_meta[tensor_meta.name] = tensor_meta
                chunks_buf.append(chunk_bytes)
                offset += len(chunk_bytes)

            await _flush_dense(is_last=True)

        elapsed = max(1e-6, time.monotonic() - t0)
        ratio = (wire_total / raw_total) if raw_total > 0 else 1.0
        eff_mbps = (wire_total * 8.0) / elapsed / 1_000_000.0
        logger.info(
            "[crossdc_http] step=%d mode=%s delta=%s sent %d tensors (%d delta): "
            "raw=%.2fMB wire=%.2fMB (ratio=%.3f) buckets=%d time=%.2fs eff_rate=%.1fMbps",
            step_id,
            self.forward_mode,
            self.enable_delta,
            num_tensors,
            num_delta_tensors,
            raw_total / 1e6,
            wire_total / 1e6,
            ratio,
            seq,
            elapsed,
            eff_mbps,
        )
        return {
            "crossdc_http/sync_seconds": elapsed,
            "crossdc_http/raw_mb": raw_total / 1e6,
            "crossdc_http/wire_mb": wire_total / 1e6,
            "crossdc_http/compression_ratio": ratio,
            "crossdc_http/effective_mbps": eff_mbps,
            "crossdc_http/buckets": float(seq),
            "crossdc_http/delta_tensors": float(num_delta_tensors),
        }

    def _resolve_target_device(self) -> str:
        if self.target_device is None or self.target_device == "cpu":
            return "cpu"
        if self.target_device == "auto":
            if hasattr(torch, "npu") and torch.npu.is_available():
                return f"npu:{torch.npu.current_device()}"
            if torch.cuda.is_available():
                return f"cuda:{torch.cuda.current_device()}"
            return "cpu"
        return self.target_device

    def _queue_get_cancelable(self) -> _BucketItem:
        """Poll queue with short timeout so cancellation / close never hangs asyncio executor."""
        assert self._receiver is not None
        while True:
            try:
                return self._receiver.queue.get(timeout=0.2)
            except queue.Empty:
                if self._receiver is None or getattr(self._receiver, "_closed", False):
                    raise RuntimeError("[crossdc_http] receiver closed while waiting for bucket")

    @torch.no_grad()
    async def receive_weights(
        self,
        global_steps: int | None = None,  # noqa: ARG002
    ) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
        assert self.rank > 0 and self._receiver is not None, "Only rollout workers may call receive_weights()"
        dev = self._resolve_target_device()

        if self.enable_delta:
            while True:
                item = await asyncio.to_thread(self._queue_get_cancelable)
                for name, tm in item.bucket_meta.items():
                    wire_slice = item.raw_bytes[tm.offset : tm.offset + tm.chunk_size]
                    tensor = self._decode_tensor_from_wire(name, tm.shape, tm.dtype, item.codec, wire_slice)
                    if dev != "cpu":
                        tensor = tensor.to(dev, non_blocking=False)
                    yield name, tensor
                if item.is_last:
                    break
            return

        async def _chunk_gen() -> AsyncGenerator[tuple[TensorMeta, torch.Tensor], None]:
            while True:
                item = await asyncio.to_thread(self._queue_get_cancelable)
                for _, tm in item.bucket_meta.items():
                    raw_slice = item.raw_bytes[tm.offset : tm.offset + tm.chunk_size]
                    u8 = _bytes_to_uint8_tensor(raw_slice)
                    yield tm, u8
                if item.is_last:
                    break

        async for name, weight in merge_weight_chunks(_chunk_gen(), self.bucket_size):
            if dev != "cpu":
                weight = weight.to(dev, non_blocking=False)
            yield name, weight
