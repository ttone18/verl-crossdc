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
"""Lossless CPU codecs shared by the cross-DC HTTP engine and benchmark."""

from __future__ import annotations

import zlib
from time import perf_counter

import numpy as np

from . import delta_codec, sparse_element_delta, tile_uint16
from .profile import add, finish

_CODECS = {"overwrite_zlib": delta_codec, "sparse_element": sparse_element_delta, "tile_uint16": tile_uint16}
SUPPORTED_DELTA_CODECS = tuple(_CODECS)
WIRE_CODECS = (*SUPPORTED_DELTA_CODECS, "xor_zlib")


def encode_tensor(old: bytes | None, new: bytes, *, codec: str = "overwrite_zlib", stats=None) -> bytes:
    """Build a self-describing delta artifact before the HTTP raw fallback."""
    if codec not in _CODECS:
        raise ValueError(f"Unknown delta_codec={codec!r}; expected one of {SUPPORTED_DELTA_CODECS}")
    return _CODECS[codec].encode_tensor(old, new, stats=stats)


def decode_tensor(artifact: bytes, base: bytes | None, *, stats=None) -> bytes:
    """Auto-detect the codec of a self-describing artifact."""
    for module in _CODECS.values():
        if artifact[:4] == module.MAGIC:
            return module.decode_tensor(artifact, base, stats=stats)
    raise ValueError(f"Unrecognized crossdc_delta artifact magic: {artifact[:4]!r}")


def encode_wire(old: bytes | None, new: bytes, codec: str, *, stats=None, zlib_level: int = 1) -> tuple[str, bytes]:
    """Choose the HTTP body for one tensor, counting candidate bytes even on fallback."""
    if codec not in WIRE_CODECS:
        raise ValueError(f"Unknown wire codec: {codec}")
    if old is None or len(new) != len(old):
        return "raw", new
    if codec == "xor_zlib":
        start = perf_counter() if stats is not None else 0.0
        diff = np.bitwise_xor(np.frombuffer(old, np.uint8), np.frombuffer(new, np.uint8))
        start = finish(stats, "diff_seconds", start)
        artifact = zlib.compress(diff, level=zlib_level)
        finish(stats, "compress_seconds", start)
        add(stats, "value_bytes", len(new))
    else:
        artifact = encode_tensor(old, new, codec=codec, stats=stats)
    add(stats, "candidate_bytes", len(artifact))
    if len(artifact) >= len(new):
        add(stats, "raw_fallbacks", 1)
        return "raw", new
    return codec, artifact


def decode_wire(codec: str, payload: bytes, base: bytes | None, *, stats=None) -> bytes:
    """Decode an HTTP body using its declared codec and the last full snapshot."""
    if codec == "raw":
        return payload
    if base is None:
        raise ValueError("Delta requires a base tensor")
    if codec == "xor_zlib":
        start = perf_counter() if stats is not None else 0.0
        diff = zlib.decompress(payload)
        start = finish(stats, "decompress_seconds", start)
        if len(diff) != len(base):
            raise ValueError("XOR length mismatch")
        result = np.bitwise_xor(np.frombuffer(base, np.uint8), np.frombuffer(diff, np.uint8)).tobytes()
        finish(stats, "apply_seconds", start)
        return result
    if codec not in _CODECS or payload[:4] != _CODECS[codec].MAGIC:
        raise ValueError(f"Mismatched wire codec: {codec}")
    return decode_tensor(payload, base, stats=stats)
