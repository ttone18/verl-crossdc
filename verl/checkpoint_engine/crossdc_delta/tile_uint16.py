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
"""Bit-exact two-byte word deltas. All integers are little-endian.

NX16, tag, byte length, then one u32 count per tile followed by tile bodies.
Sparse bodies are u16 local offsets followed by the corresponding two-byte
values. DENSE replaces the entire tile; the last tile may be short. Only the
HTTP layer decides whether to bypass an entire artifact and send raw bytes.
"""

from __future__ import annotations

import struct
from time import perf_counter

import numpy as np

from .profile import add, finish

MAGIC = b"NX16"
HEADER = struct.Struct("<4sBQ")
FULL, TILED = 0, 1
TILE_SIZE = 1 << 16
DENSE = 0xFFFFFFFF


def encode_tensor(old: bytes | None, new: bytes, *, stats=None) -> bytes:
    add(stats, "metadata_bytes", HEADER.size)
    if old is None or len(new) != len(old) or len(new) % 2:
        add(stats, "value_bytes", len(new))
        return HEADER.pack(MAGIC, FULL, len(new)) + new

    start = perf_counter() if stats is not None else 0.0
    before = np.frombuffer(old, dtype="<u2")
    after = np.frombuffer(new, dtype="<u2")
    tile_count = (after.size + TILE_SIZE - 1) // TILE_SIZE
    counts = np.empty(tile_count, dtype="<u4")
    body = bytearray()
    values = dense_tiles = 0
    for tile, offset in enumerate(range(0, after.size, TILE_SIZE)):
        part = after[offset : offset + TILE_SIZE]
        changed = np.flatnonzero(part != before[offset : offset + TILE_SIZE])
        start = finish(stats, "diff_seconds", start)
        if 4 * changed.size >= part.nbytes:
            counts[tile] = DENSE
            dense_tiles += 1
            body.extend(part.tobytes())
            values += part.nbytes
        else:
            counts[tile] = changed.size
            body.extend(changed.astype("<u2").tobytes())
            body.extend(part[changed].tobytes())
            values += 2 * changed.size
        start = finish(stats, "encode_seconds", start)

    artifact = b"".join((HEADER.pack(MAGIC, TILED, len(new)), counts.tobytes(), body))
    finish(stats, "encode_seconds", start)
    add(stats, "tile_count", tile_count)
    add(stats, "dense_tiles", dense_tiles)
    add(stats, "value_bytes", values)
    add(stats, "metadata_bytes", counts.nbytes + len(body) - values)
    return artifact


def decode_tensor(artifact: bytes, base: bytes | None, *, stats=None) -> bytes:
    """Decode to immutable bytes (the original public API and benchmark reference)."""
    return _decode(artifact, base, snapshot=False, stats=stats)


def decode_snapshot(artifact: bytes, base: bytes | memoryview | None, *, stats=None) -> bytes | memoryview:
    """Return a private snapshot without serializing the patched array.

    The receiver owns the base and never mutates or exposes it to the loader.
    Unchanged frames may therefore reuse a prior snapshot by identity.
    """
    return _decode(artifact, base, snapshot=True, stats=stats)


def _decode(artifact, base, *, snapshot, stats):
    start = perf_counter() if stats is not None else 0.0
    if len(artifact) < HEADER.size:
        raise ValueError("truncated Tile16 header")
    magic, tag, length = HEADER.unpack_from(artifact)
    if magic != MAGIC or tag not in (FULL, TILED):
        raise ValueError("invalid Tile16 header")
    if tag == FULL:
        if len(artifact) != HEADER.size + length:
            raise ValueError("invalid full Tile16 length")
        return artifact[HEADER.size :]
    if base is None or len(base) != length or length % 2:
        raise ValueError("Tile16 requires a matching two-byte base")

    size = length // 2
    tiles = (size + TILE_SIZE - 1) // TILE_SIZE
    pos = HEADER.size + 4 * tiles
    if pos > len(artifact):
        raise ValueError("truncated Tile16 counts")
    counts = np.frombuffer(artifact, dtype="<u4", count=tiles, offset=HEADER.size)
    if snapshot and not counts.any():
        if pos != len(artifact):
            raise ValueError("unexpected trailing Tile16 data")
        finish(stats, "decode_seconds", start)
        add(stats, "tile_reused_snapshots", 1)
        return base

    # Never scatter into the old base: even a late malformed tile must leave it intact.
    start = finish(stats, "decode_seconds", start)
    output = np.frombuffer(base, dtype="<u2").copy()
    end_copy = finish(stats, "apply_seconds", start)
    add(stats, "tile_base_copy_seconds", end_copy - start)
    start = end_copy
    for tile, count in enumerate(counts):
        count = int(count)
        dest = output[tile * TILE_SIZE : (tile + 1) * TILE_SIZE]
        if count == 0:
            continue
        if count == DENSE:
            end = pos + dest.nbytes
            if end > len(artifact):
                raise ValueError("truncated dense tile")
            indices = slice(None)
            values = np.frombuffer(artifact, dtype="<u2", count=dest.size, offset=pos)
        else:
            end = pos + 4 * count
            if 2 * count >= dest.size or end > len(artifact):
                raise ValueError("invalid sparse tile count or length")
            indices = np.frombuffer(artifact, dtype="<u2", count=count, offset=pos)
            if indices[-1] >= dest.size or np.any(indices[1:] <= indices[:-1]):
                raise ValueError("invalid Tile16 indices")
            values = np.frombuffer(artifact, dtype="<u2", count=count, offset=pos + 2 * count)
        pos = end
        start = finish(stats, "decode_seconds", start)
        dest[indices] = values
        end_scatter = finish(stats, "apply_seconds", start)
        add(stats, "tile_scatter_seconds", end_scatter - start)
        start = end_scatter
    if pos != len(artifact):
        raise ValueError("unexpected trailing Tile16 data")
    start = finish(stats, "decode_seconds", start)
    if snapshot:
        # The view keeps the ndarray alive after the HTTP bucket is released.
        return memoryview(output).cast("B").toreadonly()
    result = output.tobytes()
    end_export = finish(stats, "apply_seconds", start)
    add(stats, "tile_serialize_seconds", end_export - start)
    return result
