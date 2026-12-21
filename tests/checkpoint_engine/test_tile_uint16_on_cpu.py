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
"""NumPy-only CPU unit tests for crossdc_delta.tile_uint16."""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ENGINE_DIR = str(Path(__file__).resolve().parents[2] / "verl" / "checkpoint_engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import crossdc_delta  # noqa: E402
from crossdc_delta import tile_uint16  # noqa: E402

HEADER_STRUCT = struct.Struct("<4sBQ")
MAGIC = b"NX16"
TAG_FULL = 0
TAG_TILE = 1
TILE_LEN = 65536
RAW_TILE_SENTINEL = 0xFFFFFFFF


def _encode(old: bytes | None, new: bytes, stats: dict | None = None) -> bytes:
    return crossdc_delta.encode_tensor(old, new, codec="tile_uint16", stats=stats)


def _decode(artifact: bytes, base: bytes | None, stats: dict | None = None) -> bytes:
    return crossdc_delta.decode_tensor(artifact, base, stats=stats)


def _parse_header(artifact: bytes) -> tuple[bytes, int, int]:
    assert len(artifact) >= HEADER_STRUCT.size
    return HEADER_STRUCT.unpack_from(artifact, 0)


def _build_tile_artifact(nbytes: int, counts: list[int], payload: bytes) -> bytes:
    header = HEADER_STRUCT.pack(MAGIC, TAG_TILE, nbytes)
    count_bytes = struct.pack(f"<{len(counts)}I", *counts) if counts else b""
    return header + count_bytes + payload


def test_magic_constant():
    assert tile_uint16.MAGIC == MAGIC


@pytest.mark.parametrize(
    "old,new",
    [
        (None, b""),
        (None, b"\x01\x02\x03\x04"),
        (None, b"\x01\x02\x03"),
        (b"\x00\x00", b"\x01\x02\x03\x04"),
        (b"\x00\x00\x00\x00", b"\x01\x02"),
        (b"\x00\x01\x02", b"\x03\x04\x05"),
    ],
)
def test_full_encoding_cases(old: bytes | None, new: bytes):
    artifact = _encode(old, new)
    magic, tag, nbytes = _parse_header(artifact)
    assert (magic, tag, nbytes) == (MAGIC, TAG_FULL, len(new))
    assert artifact[HEADER_STRUCT.size :] == new
    assert _decode(artifact, old) == new
    assert _decode(artifact, None) == new


def test_empty_matching_base_uses_tile_tag():
    artifact = _encode(b"", b"")
    magic, tag, nbytes = _parse_header(artifact)
    assert (magic, tag, nbytes) == (MAGIC, TAG_TILE, 0)
    assert len(artifact) == HEADER_STRUCT.size
    assert _decode(artifact, b"") == b""


@pytest.mark.parametrize("numel", [1, 65535, 65536, 65537, 131072, 131075])
def test_boundary_and_partial_tail_zero_change(numel: int):
    old = np.arange(numel, dtype="<u2").tobytes()
    artifact = _encode(old, old)
    magic, tag, nbytes = _parse_header(artifact)
    n_tiles = math.ceil(numel / TILE_LEN)
    assert (magic, tag, nbytes) == (MAGIC, TAG_TILE, numel * 2)
    assert artifact[HEADER_STRUCT.size :] == struct.pack(f"<{n_tiles}I", *([0] * n_tiles))
    assert _decode(artifact, old) == old


@pytest.mark.parametrize("numel", [65535, 65536, 65537])
def test_boundary_single_changes(numel: int):
    old_arr = np.zeros(numel, dtype="<u2")
    new_arr = old_arr.copy()
    new_arr[0] = 0x1234
    new_arr[numel - 1] = 0xABCD
    old, new = old_arr.tobytes(), new_arr.tobytes()

    artifact = _encode(old, new)
    magic, tag, nbytes = _parse_header(artifact)
    assert (magic, tag, nbytes) == (MAGIC, TAG_TILE, numel * 2)
    assert _decode(artifact, old) == new

    n_tiles = math.ceil(numel / TILE_LEN)
    counts = list(struct.unpack_from(f"<{n_tiles}I", artifact, HEADER_STRUCT.size))
    if n_tiles == 1:
        assert counts == [2]
        body = artifact[HEADER_STRUCT.size + 4 :]
        pos = np.frombuffer(body[:4], dtype="<u2")
        val = np.frombuffer(body[4:], dtype="<u2")
        assert np.array_equal(pos, np.array([0, numel - 1], dtype="<u2"))
        assert np.array_equal(val, np.array([0x1234, 0xABCD], dtype="<u2"))
    else:
        # A one-element tail is cheaper as a dense tile.
        assert counts == [1, RAW_TILE_SENTINEL]
        body = artifact[HEADER_STRUCT.size + 8 :]
        assert body == struct.pack("<HHH", 0, 0x1234, 0xABCD)


@pytest.mark.parametrize(
    "tile_len,k,expect_raw",
    [
        (10, 4, False),  # 4*4=16 < 20
        (10, 5, True),  # 5*4=20 >= 20
        (11, 5, False),  # 5*4=20 < 22
        (11, 6, True),  # 6*4=24 >= 22
        (65536, 32767, False),
        (65536, 32768, True),
    ],
)
def test_density_raw_threshold(tile_len: int, k: int, expect_raw: bool):
    old_arr = np.zeros(tile_len, dtype="<u2")
    new_arr = old_arr.copy()
    new_arr[:k] = np.arange(1, k + 1, dtype="<u2")
    old, new = old_arr.tobytes(), new_arr.tobytes()

    artifact = _encode(old, new)
    magic, tag, nbytes = _parse_header(artifact)
    assert (magic, tag, nbytes) == (MAGIC, TAG_TILE, tile_len * 2)
    (count,) = struct.unpack_from("<I", artifact, HEADER_STRUCT.size)
    payload = artifact[HEADER_STRUCT.size + 4 :]

    if expect_raw:
        assert count == RAW_TILE_SENTINEL
        assert payload == new
    else:
        assert count == k
        assert len(payload) == k * 4
    assert _decode(artifact, old) == new


def test_mixed_multi_tile_layout_and_sequence():
    # Tile 0: sparse (2 edits), Tile 1: unchanged, Tile 2: raw tail (len 6, 3 edits).
    old_arr = np.zeros(TILE_LEN * 2 + 6, dtype="<u2")
    new_arr = old_arr.copy()
    new_arr[5] = 0x1111
    new_arr[65535] = 0x2222
    tail_start = TILE_LEN * 2
    new_arr[tail_start : tail_start + 3] = [0x3333, 0x4444, 0x5555]
    old, new = old_arr.tobytes(), new_arr.tobytes()

    artifact = _encode(old, new)
    magic, tag, nbytes = _parse_header(artifact)
    assert (magic, tag, nbytes) == (MAGIC, TAG_TILE, old_arr.nbytes)

    counts = list(struct.unpack_from("<3I", artifact, HEADER_STRUCT.size))
    assert counts == [2, 0, RAW_TILE_SENTINEL]

    expected_payload = struct.pack("<HHHH", 5, 65535, 0x1111, 0x2222) + new_arr[tail_start:].tobytes()
    assert artifact[HEADER_STRUCT.size + 12 :] == expected_payload
    assert _decode(artifact, old) == new


def test_bit_exact_special_float16_patterns():
    # +0.0, -0.0, quiet/signaling NaNs with distinct payloads, +/-inf, subnormals.
    old_u16 = np.array([0x0000, 0x8000, 0x7E00, 0x7E01, 0x7C01, 0x7C00, 0xFC00, 0x0001], dtype="<u2")
    new_u16 = np.array([0x8000, 0x0000, 0x7E01, 0xFE02, 0x7C01, 0xFC00, 0x7C00, 0x8001], dtype="<u2")
    old, new = old_u16.tobytes(), new_u16.tobytes()

    artifact = _encode(old, new)
    assert _decode(artifact, old) == new


def test_randomized_roundtrip():
    rng = np.random.default_rng(20261215)
    for numel in [0, 1, 17, 65535, 65536, 65537, 140000]:
        old_arr = rng.integers(0, 65536, size=numel, dtype=np.uint16)
        if numel:
            for density in (0.0, 0.01, 0.4, 0.8):
                candidate = old_arr.copy()
                mask = rng.random(numel) < density
                candidate[mask] = rng.integers(0, 65536, size=int(mask.sum()), dtype=np.uint16)
                old_b, new_b = old_arr.tobytes(), candidate.tobytes()
                artifact = _encode(old_b, new_b)
                assert _decode(artifact, old_b) == new_b
                assert tile_uint16.decode_snapshot(artifact, old_b) == new_b
        else:
            assert _decode(_encode(b"", b""), b"") == b""


@pytest.mark.parametrize("_decode", [crossdc_delta.decode_tensor, tile_uint16.decode_snapshot])
def test_decode_rejects_malformed_artifacts(_decode):
    base = np.zeros(8, dtype="<u2").tobytes()
    valid_sparse = _encode(base, np.array([0, 7, 0, 0, 0, 9, 0, 0], dtype="<u2").tobytes())

    # Invalid magic.
    with pytest.raises(ValueError):
        _decode(b"XXXX" + valid_sparse[4:], base)

    # Truncated header, counts, and payload.
    with pytest.raises(ValueError):
        _decode(valid_sparse[:5], base)
    with pytest.raises(ValueError):
        _decode(valid_sparse[: HEADER_STRUCT.size + 2], base)
    with pytest.raises(ValueError):
        _decode(valid_sparse[:-1], base)

    # Trailing bytes and truncation on tile and full artifacts.
    with pytest.raises(ValueError):
        _decode(valid_sparse + b"\x00", base)
    full = _encode(None, base)
    with pytest.raises(ValueError):
        _decode(full[:-1], None)
    with pytest.raises(ValueError):
        _decode(full + b"\x00", None)

    # Wrong base length and missing base.
    with pytest.raises(ValueError):
        _decode(valid_sparse, base[:-2])
    with pytest.raises(ValueError):
        _decode(valid_sparse, None)

    # Invalid count (> tile length and not raw sentinel).
    bad_count = _build_tile_artifact(len(base), [9], b"\x00" * 36)
    with pytest.raises(ValueError):
        _decode(bad_count, base)

    # Out-of-bounds index.
    oob = _build_tile_artifact(len(base), [1], struct.pack("<HH", 8, 1))
    with pytest.raises(ValueError):
        _decode(oob, base)

    # Duplicate indices.
    dup = _build_tile_artifact(len(base), [2], struct.pack("<HHHH", 3, 3, 1, 2))
    with pytest.raises(ValueError):
        _decode(dup, base)

    # Unordered indices.
    unordered = _build_tile_artifact(len(base), [2], struct.pack("<HHHH", 5, 2, 1, 2))
    with pytest.raises(ValueError):
        _decode(unordered, base)


def test_buffered_chain_reuses_only_unchanged_snapshots():
    base = bytes(2 * TILE_LEN + 8)
    first = b"\x80\x7f" + base[2:]
    second = first[:-2] + b"\x00\x80"
    stats = {}
    artifact = _encode(base, first)
    snapshot = tile_uint16.decode_snapshot(artifact, base, stats=stats)
    assert isinstance(snapshot, memoryview) and snapshot.readonly and snapshot == first
    assert stats["tile_base_copy_seconds"] >= 0 and stats["tile_scatter_seconds"] >= 0
    assert "tile_serialize_seconds" not in stats
    with pytest.raises(TypeError):
        snapshot[0] = 0
    unchanged = _encode(first, first)
    stats = {}
    assert tile_uint16.decode_snapshot(unchanged, snapshot, stats=stats) is snapshot
    assert stats["tile_reused_snapshots"] == 1 and "tile_base_copy_seconds" not in stats
    with pytest.raises(ValueError, match="trailing"):
        tile_uint16.decode_snapshot(unchanged + b"x", snapshot)
    with pytest.raises(ValueError):
        tile_uint16.decode_snapshot(_encode(first, base[:-2] + b"\x01\x00")[:-1], snapshot)
    assert snapshot == first
    assert tile_uint16.decode_snapshot(_encode(first, second), snapshot) == second
    assert snapshot == first
    assert isinstance(_decode(artifact, base), bytes)
