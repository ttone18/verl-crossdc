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

"""Lossless byte-level delta codec for cross-cluster weight sync.

Under small-learning-rate BF16 RL updates, the *stored* bf16 bit-pattern of most
parameters does not change between consecutive weight versions (the high-precision
update is rounded away). So the delta between two versions of the same tensor is a
few scattered byte runs; shipping only those runs + lossless compression shrinks the
per-step transfer by one to two orders of magnitude, with **bit-exact** recovery.
This mirrors slime/verl's ``disk_delta`` (overwrite encoding + compression).

This module imports ``nexrl``/torch from neither side: ``weight_receiver.py`` runs
inside the SGLang image and can vendor a copy without either. ``numpy`` is used
opportunistically on both encode and decode (every environment observed so far has
it — trainer and the SGLang receiver image alike) but is not a hard dependency: a
pure-stdlib fallback keeps both paths working, just slower, on a numpy-less host.

A copy of this file is vendored at ``recipe/ascend_sglang_fsdp/delta_codec.py`` for the
receiver; ``tests/lint/test_delta_codec_vendored.py`` asserts the two are byte-identical.

Artifact wire format (one self-describing blob per tensor, transported as a file):

    magic   : 4 bytes  b"NXD2"
    enc     : 1 byte    0 = FULL, 1 = OVERWRITE
    comp    : 1 byte    0 = RAW (body stored verbatim), 1 = ZLIB (body zlib-compressed)
    body    : the (optionally compressed) payload

  FULL body       = the tensor's raw bytes (used for the first version, or whenever
                    shape/dtype — hence byte length — changed vs. the base). FULL is
                    emitted RAW (comp=0): bf16 weights barely compress, so a full-model
                    zlib pass is a large, single-threaded cost for almost no saving, and
                    the first sync has no base to delta against anyway.
  OVERWRITE body  = n_runs:u32le, then n_runs x (offset:u64le, length:u64le),
                    then the concatenated new bytes of every run, in order. Run
                    offsets are RELATIVE TO THE TENSOR, so they stay valid even if
                    the tensor's absolute offset in the safetensors file shifts
                    between versions. Decoding applies the runs onto a copy of the
                    base tensor, so the result length equals the base length. OVERWRITE
                    is zlib-compressed (comp=1): the changed-run payload is small and
                    compresses well, so it is cheap and worthwhile.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from time import perf_counter

from .profile import add, finish

try:
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only on numpy-less hosts
    _np = None

MAGIC = b"NXD2"
ENC_FULL = 0
ENC_OVERWRITE = 1
COMP_RAW = 0
COMP_ZLIB = 1

# Max unchanged bytes tolerated inside a single run before splitting it. Bridging a
# gap of G unchanged bytes drops one 16-byte run header but adds G bytes to the
# payload, so merging only pays for very small gaps. Kept conservative so scattered
# changes stay as separate runs rather than coalescing into one tensor-spanning run
# (which would copy the whole tensor and defeat the delta). Tunable per call.
DEFAULT_MERGE_GAP = 16

# Block size for the pure-Python fallback diff (bytes). Compared with a C-level
# ``!=`` per block, so only the scan loop is in Python.
_FALLBACK_BLOCK = 4096


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of ``data`` (used for base-match and whole-file integrity)."""
    return hashlib.sha256(data).hexdigest()


def parse_safetensors_header(blob: bytes) -> tuple[bytes, dict[str, tuple[int, int]]]:
    """Parse a safetensors file's header from its leading bytes.

    Returns ``(header_bytes, {name: (begin, end)})`` where ``header_bytes`` is the
    verbatim JSON header (NOT including the 8-byte length prefix) and each
    ``(begin, end)`` is the tensor's data-region byte range, relative to the start of
    the data region (i.e. to byte ``8 + len(header_bytes)`` in the file). The special
    ``__metadata__`` entry is skipped. ``blob`` need only contain the first
    ``8 + header_len`` bytes of the file.
    """
    if len(blob) < 8:
        raise ValueError("safetensors blob too short for header length prefix")
    header_len = struct.unpack("<Q", blob[:8])[0]
    if len(blob) < 8 + header_len:
        raise ValueError(f"safetensors blob truncated: need {8 + header_len} header bytes, got {len(blob)}")
    header_bytes = blob[8 : 8 + header_len]
    header = json.loads(header_bytes)
    offsets: dict[str, tuple[int, int]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        begin, end = meta["data_offsets"]
        offsets[name] = (int(begin), int(end))
    return header_bytes, offsets


def _changed_runs(old: bytes, new: bytes, merge_gap: int) -> list[tuple[int, int]]:
    """Return coalesced ``(offset, length)`` runs where ``old`` and ``new`` differ.

    ``old`` and ``new`` must be the same length. Prefers numpy (trainer side always
    has it) for a byte-granular diff; falls back to a pure-stdlib block scan.
    """
    assert len(old) == len(new)
    n = len(new)
    if n == 0:
        return []

    try:  # fast path — numpy is present on the trainer; never needed by the receiver.
        import numpy as np

        a = np.frombuffer(old, dtype=np.uint8)
        b = np.frombuffer(new, dtype=np.uint8)
        idx = np.nonzero(a != b)[0]
        if idx.size == 0:
            return []
        # Split where the gap to the previous changed byte exceeds merge_gap.
        splits = np.nonzero(np.diff(idx) > merge_gap)[0]
        starts = [int(idx[0])] + [int(idx[s + 1]) for s in splits]
        ends = [int(idx[s]) for s in splits] + [int(idx[-1])]
        return [(s, e - s + 1) for s, e in zip(starts, ends, strict=True)]
    except ImportError:
        pass

    # Pure-stdlib fallback: find changed blocks via C-level slice compare, then merge.
    mv_old = memoryview(old)
    mv_new = memoryview(new)
    raw: list[tuple[int, int]] = []
    i = 0
    while i < n:
        j = min(i + _FALLBACK_BLOCK, n)
        if mv_old[i:j] != mv_new[i:j]:
            raw.append((i, j - i))
        i = j
    if not raw:
        return []
    merged: list[tuple[int, int]] = [raw[0]]
    for off, length in raw[1:]:
        last_off, last_len = merged[-1]
        if off - (last_off + last_len) <= merge_gap:
            merged[-1] = (last_off, off + length - last_off)
        else:
            merged.append((off, length))
    return merged


def encode_tensor(old: bytes | None, new: bytes, *, merge_gap: int = DEFAULT_MERGE_GAP, stats=None) -> bytes:
    """Encode ``new`` as a delta against ``old``.

    Emits a FULL artifact when there is no base (``old is None``) or the byte length
    changed (shape/dtype change) — the only cases where an overwrite is impossible.
    Otherwise emits an OVERWRITE artifact carrying just the changed runs. The result
    is always self-describing and decodes with :func:`decode_tensor`.
    """
    if old is None or len(old) != len(new):
        # FULL is stored RAW: bf16 barely compresses and a whole-model zlib pass is a
        # large single-threaded cost for almost no saving (and the first sync has no
        # base to delta anyway). Ship the bytes verbatim.
        return MAGIC + bytes([ENC_FULL, COMP_RAW]) + new

    start = perf_counter() if stats is not None else 0.0
    runs = _changed_runs(old, new, merge_gap)
    start = finish(stats, "diff_seconds", start)
    parts = [struct.pack("<I", len(runs))]
    data_parts = []
    for off, length in runs:
        parts.append(struct.pack("<QQ", off, length))
        data_parts.append(new[off : off + length])
    packed = b"".join(parts) + b"".join(data_parts)
    start = finish(stats, "encode_seconds", start)
    body = zlib.compress(packed)
    finish(stats, "compress_seconds", start)
    add(stats, "metadata_bytes", 10 + 16 * len(runs))
    add(stats, "value_bytes", len(packed) - 4 - 16 * len(runs))
    return MAGIC + bytes([ENC_OVERWRITE, COMP_ZLIB]) + body


def _apply_runs_numpy(base: bytes, body: bytes, n_runs: int, header_bytes: int) -> bytes:
    """Vectorized run application: one scatter for every run instead of a
    per-run Python loop + bytearray slice assignment.

    Profiling on a real 30B shard rebuild (910B host) found decode_tensor's
    per-run Python loop dominates the receiver's delta-rebuild time (~65% of
    total): each OVERWRITE tensor carries ~4900 scattered runs on average
    (small learning-rate bf16 updates change a few bytes all over the tensor,
    not in a few big contiguous blocks), so 1011 tensors/shard means ~5M
    struct.unpack + list.append + bytearray-slice calls per shard. Building
    one flat destination-index array for ALL runs and scattering with a
    single numpy fancy-index assignment replaces that whole loop with one
    vectorized op (~12x faster in local benchmarking, bit-exact match
    verified against the original loop).
    """
    headers = _np.frombuffer(body, dtype="<u8", count=n_runs * 2, offset=4).reshape(n_runs, 2)
    offs = headers[:, 0].astype(_np.int64)
    lens = headers[:, 1].astype(_np.int64)
    data = _np.frombuffer(body, dtype=_np.uint8, offset=4 + header_bytes)
    total_len = int(lens.sum())
    run_id = _np.repeat(_np.arange(n_runs), lens)
    run_starts_in_data = _np.cumsum(lens) - lens
    within_run_pos = _np.arange(total_len) - _np.repeat(run_starts_in_data, lens)
    dest_idx = offs[run_id] + within_run_pos
    buf = _np.frombuffer(base, dtype=_np.uint8).copy()
    buf[dest_idx] = data
    return buf.tobytes()


def _apply_runs_python(base: bytes, body: bytes, n_runs: int) -> bytes:
    """Reference/fallback path (no numpy): per-run Python loop."""
    pos = 4
    runs = []
    for _ in range(n_runs):
        off, length = struct.unpack("<QQ", body[pos : pos + 16])
        pos += 16
        runs.append((off, length))
    buf = bytearray(base)
    for off, length in runs:
        buf[off : off + length] = body[pos : pos + length]
        pos += length
    return bytes(buf)


def decode_tensor(artifact: bytes, base: bytes | None, *, stats=None) -> bytes:
    """Reconstruct the new tensor bytes from ``artifact`` and the ``base`` tensor.

    Uses numpy for the OVERWRITE run-application step when available (see
    :func:`_apply_runs_numpy`), falling back to a pure-stdlib Python loop
    otherwise -- numpy is not a hard dependency, so this still works (just
    slower) on a host where it's missing. Raises ValueError on a malformed
    artifact or when an OVERWRITE artifact has no base to apply onto.
    """
    start = perf_counter() if stats is not None else 0.0
    if len(artifact) < 6 or artifact[:4] != MAGIC:
        raise ValueError("not a delta artifact (bad magic)")
    enc = artifact[4]
    comp = artifact[5]
    raw = artifact[6:]
    if comp == COMP_ZLIB:
        start = finish(stats, "decode_seconds", start)
        body = zlib.decompress(raw)
        start = finish(stats, "decompress_seconds", start)
    elif comp == COMP_RAW:
        body = raw
    else:
        raise ValueError(f"unknown delta compression tag: {comp}")
    if enc == ENC_FULL:
        return body
    if enc != ENC_OVERWRITE:
        raise ValueError(f"unknown delta encoding tag: {enc}")
    if base is None:
        raise ValueError("OVERWRITE artifact requires a base tensor")
    (n_runs,) = struct.unpack("<I", body[:4])
    start = finish(stats, "decode_seconds", start)
    if n_runs == 0:
        return base
    if _np is not None:
        result = _apply_runs_numpy(base, body, n_runs, header_bytes=n_runs * 16)
    else:
        result = _apply_runs_python(base, body, n_runs)
    finish(stats, "apply_seconds", start)
    return result
