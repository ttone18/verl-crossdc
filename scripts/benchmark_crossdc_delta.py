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
"""Paired synthetic CPU benchmark of crossdc_http wire codecs. No trainer or network."""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

# Import only the CPU codecs, not verl/Ray or an accelerator runtime.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verl" / "checkpoint_engine"))
from crossdc_delta import WIRE_CODECS, decode_wire, encode_wire  # noqa: E402

STAGES = ("diff_seconds", "encode_seconds", "compress_seconds", "decompress_seconds", "decode_seconds", "apply_seconds")
COUNTERS = ("metadata_bytes", "value_bytes", "tile_count", "dense_tiles", "candidate_bytes")


def make_pair(size_mib, rate, pattern, seed, mutation):
    """Perturb exactly round(N * rate) distinct BF16 words, outside the timing window."""
    n = size_mib * (1 << 19)
    k = round(n * rate)
    rng = np.random.default_rng([seed, size_mib])
    old = ((rng.standard_normal(n, dtype=np.float32) * np.float32(0.02)).view(np.uint32) >> 16).astype("<u2")
    new = old.copy()
    if pattern == "uniform":
        idx = rng.choice(n, k, replace=False)
    else:
        # 256-element aligned clusters; the final cluster can be partial.
        tiles = rng.choice(n // 256, (k + 255) // 256, replace=False)
        idx = (tiles[:, None] * 256 + np.arange(256)).ravel()[:k]
    if mutation == "low-bit":
        new[idx] ^= np.uint16(1)
    else:
        # Unlike XOR with 1, +/- one encoding step can also change the high byte.
        values = old[idx].astype(np.int32)
        direction = 2 * rng.integers(0, 2, size=k, dtype=np.int32) - 1
        direction[(values & 0x7FFF) == 0] = 1
        direction[(values & 0x7FFF) == 0x7F7F] = -1
        new[idx] = values + direction
    return old.tobytes(), new.tobytes()


def measure(old, new, codec):
    """Time the same codec selection and raw fallback as HTTP, excluding verification."""
    stats = {}
    start = perf_counter()
    wire_codec, payload = encode_wire(old, new, codec, stats=stats)
    sent = perf_counter()
    restored = decode_wire(wire_codec, payload, old, stats=stats)
    done = perf_counter()
    if restored != new:
        raise RuntimeError(f"Bitwise round trip failed for {codec}")
    return {
        "codec": codec,
        "wire_codec": wire_codec,
        "wire_bytes": len(payload),
        "compression_ratio": len(payload) / len(new),
        "verified_bitwise": 1,
        "encode_wall_seconds": sent - start,
        "decode_wall_seconds": done - sent,
        **{key: stats.get(key, 0) for key in (*STAGES, *COUNTERS)},
    }


def run(args, stream):
    """Keep a single version pair resident, replayed for every codec and repeat."""
    writer = None
    for size, rate, pattern in product(args.sizes_mib, args.rates, args.patterns):
        old, new = make_pair(size, rate, pattern, args.seed, args.mutation)
        elements = int(np.count_nonzero(np.frombuffer(old, "<u2") != np.frombuffer(new, "<u2")))
        changed_bytes = int(np.count_nonzero(np.frombuffer(old, "u1") != np.frombuffer(new, "u1")))
        case = dict(
            seed=args.seed,
            size_mib=size,
            pattern=pattern,
            mutation=args.mutation,
            target_rate=rate,
            raw_bytes=len(new),
            changed_elements=elements,
            changed_bytes=changed_bytes,
            actual_rate=elements / (len(new) // 2),
        )
        for codec in args.codecs:
            for _ in range(args.warmup):
                measure(old, new, codec)
            samples = []
            for repeat in range(args.repeats):
                row = {**case, "repeat": repeat, **measure(old, new, codec)}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                samples.append(row)
            stream.flush()
            enc = median(x["encode_wall_seconds"] for x in samples)
            dec = median(x["decode_wall_seconds"] for x in samples)
            print(
                f"{size} MiB {pattern} {rate:.3%} {codec}: {samples[0]['wire_bytes']} bytes, "
                f"median encode={enc * 1e3:.3f}ms decode={dec * 1e3:.3f}ms",
                flush=True,
            )
        del old, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes-mib", nargs="+", type=int, default=[1, 4])
    parser.add_argument(
        "--rates",
        nargs="+",
        type=float,
        default=[0, 0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
        help="Changed element fractions, e.g. 0.01 for 1%%",
    )
    parser.add_argument("--patterns", nargs="+", choices=("uniform", "clustered"), default=["uniform", "clustered"])
    parser.add_argument("--mutation", choices=("low-bit", "adjacent"), default="adjacent")
    parser.add_argument("--codecs", nargs="+", choices=WIRE_CODECS, default=WIRE_CODECS)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="New CSV path (never overwritten)")
    args = parser.parse_args()
    if min(args.sizes_mib) <= 0 or args.repeats <= 0 or args.warmup < 0 or args.seed < 0:
        parser.error("sizes and repeats must be positive; warmup and seed must be non-negative")
    if not all(0 <= r <= 1 for r in args.rates):
        parser.error("rates must be fractions in [0, 1]")
    if args.output.suffix.lower() != ".csv":
        parser.error("output must be a new .csv file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            run(args, stream)
    except FileExistsError:
        parser.error(f"Refusing to overwrite {args.output}")


if __name__ == "__main__":
    main()
