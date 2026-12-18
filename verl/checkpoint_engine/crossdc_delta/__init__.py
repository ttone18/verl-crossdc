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
"""Cross-DC lossless delta codecs migrated from course-2 (delta-nexrl).

Exposes a unified ``encode_tensor(old, new, codec=...)`` / ``decode_tensor(artifact, base)``
dispatcher over:
  - ``"overwrite_zlib"`` (:mod:`delta_codec`, magic ``NXD2``): byte-run OVERWRITE + zlib.
  - ``"sparse_element"`` (:mod:`sparse_element_delta`, magic ``NXSE``): BF16 element-level
    LEB128 varint delta indices + raw 2-byte values (SparrowRL-style).
"""

from __future__ import annotations

from . import delta_codec, sparse_element_delta

SUPPORTED_DELTA_CODECS = ("overwrite_zlib", "sparse_element")


def encode_tensor(old: bytes | None, new: bytes, *, codec: str = "overwrite_zlib") -> bytes:
    """Encode ``new`` against ``old`` using the selected lossless delta codec."""
    if codec == "overwrite_zlib":
        return delta_codec.encode_tensor(old, new)
    if codec == "sparse_element":
        return sparse_element_delta.encode_tensor(old, new)
    raise ValueError(f"Unknown delta_codec={codec!r}; expected one of {SUPPORTED_DELTA_CODECS}")


def decode_tensor(artifact: bytes, base: bytes | None) -> bytes:
    """Auto-detect magic (NXD2 vs NXSE) and reconstruct exact full tensor bytes."""
    magic = artifact[:4]
    if magic == delta_codec.MAGIC:
        return delta_codec.decode_tensor(artifact, base)
    if magic == sparse_element_delta.MAGIC:
        return sparse_element_delta.decode_tensor(artifact, base)
    raise ValueError(f"Unrecognized crossdc_delta artifact magic: {magic!r}")


__all__ = [
    "SUPPORTED_DELTA_CODECS",
    "delta_codec",
    "sparse_element_delta",
    "encode_tensor",
    "decode_tensor",
]
