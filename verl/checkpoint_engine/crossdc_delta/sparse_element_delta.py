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

"""Element-granular sparse delta codec, modeled on SparrowRL's "lossless delta
checkpoint" index encoding (Ruan et al., "RL over Commodity Networks: Overcoming
the Bandwidth Barrier with Lossless Sparse Deltas", arXiv:2602.11456).

This is a SEPARATE codec from :mod:`delta_codec` (the byte-run + zlib codec this
project's receiver currently uses in production) -- it exists to measure, not to
replace. The two differ in what "changed" means:

  delta_codec (byte-run):     a contiguous RUN of bytes that differs between old
                               and new, stored as (offset, length) + raw bytes,
                               zlib-compressed. A single scattered bf16 element
                               change still costs a 16-byte run header PLUS the
                               changed bytes, and decode must walk every run and
                               slice-assign it onto a copy of the base tensor.

  sparse_element_delta (this): a single CHANGED ELEMENT (one bf16 value, 2 bytes),
                               stored as a delta-encoded varint position + the
                               raw new value. No run header overhead per change;
                               every changed element is addressed directly. This
                               mirrors the paper's Figure 6 worked example exactly
                               (sorted absolute indices -> delta-encoded offsets ->
                               LEB128 varint byte stream, values stored separately).

Why this matters for OUR workload: profiling on a real 30B shard rebuild found
delta_codec's OVERWRITE tensors carry ~4900 scattered runs on average (small
learning-rate bf16 updates touch isolated elements all over the tensor, not a
few contiguous blocks) -- i.e. most runs are already single-element in practice.
At that granularity, byte-run headers (16 bytes: u64 offset + u64 length) are
pure overhead compared to a varint-encoded element index (1-3 bytes for a
30B-scale tensor) + the 2-byte bf16 value itself.

Artifact wire format (one self-describing blob per tensor):

    magic   : 4 bytes  b"NXSE"
    enc     : 1 byte    0 = FULL (verbatim bytes, no base needed)
                         1 = SPARSE (changed bf16 elements only)
    body    : the payload (see below per enc)

  FULL body    = the tensor's raw bytes verbatim (first version, or whenever
                 byte length changed vs. the base -- same FULL semantics as
                 delta_codec, kept for parity).
  SPARSE body  = n_elems:u32le, then LEB128-encoded element-index deltas
                 (n_elems varints, first is the absolute index of the first
                 changed element, each subsequent one is delta from the prior
                 index -- matches the paper's encoding exactly), then the
                 concatenated 2-byte bf16 values of every changed element, in
                 the SAME order as the indices. Indices are ELEMENT indices
                 (bf16 = 2 bytes/element), not byte offsets -- half the
                 positional range to encode vs. a byte-offset scheme.

Like delta_codec, this module avoids hard dependencies beyond numpy (used on
both encode and decode; a pure-stdlib fallback exists for completeness but is
not the path this experiment measures).
"""

from __future__ import annotations

import struct
from time import perf_counter

from .profile import add, finish

try:
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only on numpy-less hosts
    _np = None

MAGIC = b"NXSE"
ENC_FULL = 0
ENC_SPARSE = 1


def _leb128_encode_array(deltas) -> bytes:
    """Vectorized LEB128 encode of a non-negative-integer numpy array.

    Each value is split into 7-bit groups, low-order group first, continuation
    bit (0x80) set on every byte except the last for that value. Matches the
    paper's Figure 6 format exactly (verified against its worked example: 198 ->
    bytes [0xC6, 0x01]).
    """
    if _np is None:
        return _leb128_encode_array_python(deltas)
    deltas = _np.asarray(deltas, dtype=_np.uint64)
    if deltas.size == 0:
        return b""
    # Max bytes needed per value: ceil(bits/7); u64 values need at most 10 bytes.
    n_bytes_needed = _np.ones(deltas.shape, dtype=_np.int64)
    rem = deltas.copy()
    rem >>= 7
    while bool((rem > 0).any()):
        n_bytes_needed += (rem > 0).astype(_np.int64)
        rem >>= 7
    out = bytearray()
    # Column-wise emission: at each step, emit one byte per value that still has
    # bytes left, in original order -- requires per-value variable length output,
    # so build per-value byte lists (vectorized chunking, python-level join).
    max_len = int(n_bytes_needed.max())
    cols = []
    cur = deltas.copy()
    for i in range(max_len):
        is_last = i == (n_bytes_needed - 1)
        byte_vals = (cur & 0x7F).astype(_np.uint8)
        byte_vals = _np.where(is_last, byte_vals, byte_vals | 0x80)
        cols.append(byte_vals)
        cur = cur >> 7
    # cols[i] is the i-th byte for every value (or garbage past that value's
    # length -- gated by n_bytes_needed when assembling per-value slices below).
    stacked = _np.stack(cols, axis=1)  # shape (n_values, max_len)
    for row_idx in range(deltas.size):
        length = int(n_bytes_needed[row_idx])
        out.extend(stacked[row_idx, :length].tobytes())
    return bytes(out)


def _leb128_encode_array_python(deltas) -> bytes:
    """Pure-Python LEB128 encode fallback (no numpy)."""
    out = bytearray()
    for v in deltas:
        v = int(v)
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
    return bytes(out)


def _leb128_decode_array(data: bytes, n: int) -> tuple[list[int], int]:
    """Decode ``n`` LEB128 varints from the start of ``data``.

    Returns ``(values, bytes_consumed)``. Pure Python: varint decoding is
    inherently sequential (each value's length depends on its own continuation
    bits), so there is no vectorized numpy shortcut here -- this mirrors the
    paper's own decode step, which is likewise sequential per the format's
    nature, not a performance target of this experiment.
    """
    values = []
    pos = 0
    for _ in range(n):
        v = 0
        shift = 0
        while True:
            b = data[pos]
            pos += 1
            v |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        values.append(v)
    return values, pos


def encode_tensor(old: bytes | None, new: bytes, *, stats=None) -> bytes:
    """Encode ``new`` as a sparse element-level delta against ``old``.

    ``old``/``new`` are raw bf16 tensor bytes (even length). Emits FULL when
    there is no base or the length changed (same semantics as delta_codec).
    Otherwise emits SPARSE: only the bf16 ELEMENTS that differ, addressed by
    delta-encoded varint index plus the raw 2-byte value.
    """
    if old is None or len(old) != len(new) or len(new) % 2 != 0:
        return MAGIC + bytes([ENC_FULL]) + new

    start = perf_counter() if stats is not None else 0.0
    if _np is not None:
        a = _np.frombuffer(old, dtype=_np.uint16)
        b = _np.frombuffer(new, dtype=_np.uint16)
        changed = _np.nonzero(a != b)[0]
        start = finish(stats, "diff_seconds", start)
        if changed.size == 0:
            n_elems = 0
            idx_bytes = b""
            val_bytes = b""
        else:
            deltas = _np.empty_like(changed)
            deltas[0] = changed[0]
            deltas[1:] = changed[1:] - changed[:-1]
            n_elems = int(changed.size)
            idx_bytes = _leb128_encode_array(deltas)
            val_bytes = b[changed].tobytes()
    else:
        elems_old = [old[i : i + 2] for i in range(0, len(old), 2)]
        elems_new = [new[i : i + 2] for i in range(0, len(new), 2)]
        changed = [i for i, (o, n) in enumerate(zip(elems_old, elems_new, strict=True)) if o != n]
        start = finish(stats, "diff_seconds", start)
        n_elems = len(changed)
        deltas = [changed[0]] if changed else []
        deltas += [changed[i] - changed[i - 1] for i in range(1, len(changed))]
        idx_bytes = _leb128_encode_array_python(deltas)
        val_bytes = b"".join(elems_new[i] for i in changed)

    body = struct.pack("<I", n_elems) + idx_bytes + val_bytes
    artifact = MAGIC + bytes([ENC_SPARSE]) + body
    finish(stats, "encode_seconds", start)
    add(stats, "metadata_bytes", 9 + len(idx_bytes))
    add(stats, "value_bytes", len(val_bytes))
    return artifact


def decode_tensor(artifact: bytes, base: bytes | None, *, stats=None) -> bytes:
    """Reconstruct the new tensor bytes from ``artifact`` and ``base``.

    Mirrors :func:`delta_codec.decode_tensor`'s contract: returns the full
    tensor bytes, raises ValueError on malformed input or a SPARSE artifact
    with no base.
    """
    start = perf_counter() if stats is not None else 0.0
    if len(artifact) < 5 or artifact[:4] != MAGIC:
        raise ValueError("not a sparse-element delta artifact (bad magic)")
    enc = artifact[4]
    body = artifact[5:]
    if enc == ENC_FULL:
        return body
    if enc != ENC_SPARSE:
        raise ValueError(f"unknown sparse-element delta encoding tag: {enc}")
    if base is None:
        raise ValueError("SPARSE artifact requires a base tensor")

    (n_elems,) = struct.unpack("<I", body[:4])
    pos = 4
    if n_elems == 0:
        finish(stats, "decode_seconds", start)
        return base

    deltas, consumed = _leb128_decode_array(body[pos:], n_elems)
    pos += consumed
    val_bytes = body[pos : pos + n_elems * 2]

    if _np is not None:
        idx = _np.cumsum(_np.asarray(deltas, dtype=_np.int64))
        start = finish(stats, "decode_seconds", start)
        base_arr = _np.frombuffer(base, dtype=_np.uint16).copy()
        vals = _np.frombuffer(val_bytes, dtype=_np.uint16)
        base_arr[idx] = vals
        result = base_arr.tobytes()
        finish(stats, "apply_seconds", start)
        return result

    start = finish(stats, "decode_seconds", start)
    buf = bytearray(base)
    idx = 0
    acc = 0
    for i, d in enumerate(deltas):
        acc += d
        buf[acc * 2 : acc * 2 + 2] = val_bytes[i * 2 : i * 2 + 2]
    result = bytes(buf)
    finish(stats, "apply_seconds", start)
    return result
