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
"""Fixed-size, paired Tile16 CPU partition sweep. Run from the repository's scripts directory."""

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from benchmark_crossdc_delta import decode_wire, encode_wire, make_pair
from crossdc_delta import tile_uint16


def _encode(pair):
    return encode_wire(pair[0], pair[1], "tile_uint16")


def _decode(encoded, pair, *, decoder, profile):
    codec, payload = encoded
    stats = {} if profile else None
    if decoder == "buffered" and codec == "tile_uint16":
        snapshot = tile_uint16.decode_snapshot(payload, pair[0], stats=stats)
    else:
        snapshot = decode_wire(codec, payload, pair[0], stats=stats)
    return snapshot, stats


def measure_partition(old, new, count, pool=None, *, decoder="legacy", profile=False, copy_output=False):
    """Time distinct encode and decode passes; only parallelize independent tensors."""
    width = len(old) // count
    # Force independent byte buffers even for a single tensor: bytes[:] aliases its input.
    before, after = memoryview(old), memoryview(new)
    inputs = [(before[i : i + width].tobytes(), after[i : i + width].tobytes()) for i in range(0, len(old), width)]
    # Keep the 1-worker baseline pool-free. Ordered map pairs each result with its own base.
    run = pool.map if pool is not None else map
    decode = partial(_decode, decoder=decoder, profile=profile)
    start = perf_counter()
    encoded = list(run(_encode, inputs))
    sent = perf_counter()
    outputs = list(run(decode, encoded, inputs))
    done = perf_counter()
    # A distinct optional pass models the writable adapter copy, not device transfer.
    if copy_output:
        writable = list(run(bytearray, (out for out, _ in outputs)))
        ready = perf_counter()
    else:
        ready = done
    for i, ((out, _), (_, expected)) in enumerate(zip(outputs, inputs, strict=True)):
        if bytes(out) != expected or (copy_output and writable[i] != expected):
            raise RuntimeError(f"bitwise mismatch in tensor {i} of {count}")
    breakdown = {}
    if profile:
        for key in ("tile_base_copy_seconds", "decode_seconds", "tile_scatter_seconds", "tile_serialize_seconds"):
            breakdown["worker_sum_" + key] = sum(stats.get(key, 0.0) for _, stats in outputs)
    return {
        "decoder": decoder,
        "tensor_count": count,
        "tensor_bytes": width,
        "logical_tiles": count * ((width + 131071) // 131072),
        "wire_bytes": sum(len(body) for _, body in encoded),
        "raw_tensors": sum(codec == "raw" for codec, _ in encoded),
        "encode_wall_seconds": sent - start,
        "decode_wall_seconds": done - sent,
        "codec_wall_seconds": done - start,
        "copy_output": int(copy_output),
        "output_copy_wall_seconds": ready - done if copy_output else None,
        "receiver_wall_seconds": ready - sent if copy_output else None,
        "verified_bitwise": 1,
        **breakdown,
    }


def sweep(args, stream):
    """Pool lifetimes span all cases; no worker startup in warmed measurements."""
    with ExitStack() as stack:
        pools = {1: None}
        for workers in args.workers:
            if workers > 1:
                pools[workers] = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        _run_cases(args, stream, pools)


def _run_cases(args, stream, pools):
    writer = None
    order = np.random.default_rng(args.seed)
    for rate in args.rates:
        # At zero changes both layouts are identical; measure once.
        for pattern in args.patterns[:1] if rate == 0 else args.patterns:
            old, new = make_pair(args.total_mib, rate, pattern, args.seed, "adjacent")
            changed = int(np.count_nonzero(np.frombuffer(old, "<u2") != np.frombuffer(new, "<u2")))
            if changed != round(rate * len(old) / 2):
                raise RuntimeError("unexpected input density")
            case = dict(
                seed=args.seed,
                total_mib=args.total_mib,
                pattern=pattern,
                target_rate=rate,
                changed_elements=changed,
                mutation="adjacent",
                numpy_version=np.__version__,
                python_version=sys.version.split()[0],
            )
            samples = defaultdict(list)
            for repeat in range(-args.warmup, args.repeats):
                cases = list(product(args.counts, args.workers, args.decoders))
                order.shuffle(cases)
                for sequence, (count, workers, decoder) in enumerate(cases):
                    result = measure_partition(
                        old,
                        new,
                        count,
                        pools[workers],
                        decoder=decoder,
                        profile=args.decode_profile,
                        copy_output=args.copy_output,
                    )
                    if repeat < 0:
                        continue
                    row = {**case, "repeat": repeat, "sequence": sequence, "workers": workers, **result}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    samples[count, workers, decoder].append(result)
                stream.flush()
            for count, workers, decoder in product(args.counts, args.workers, args.decoders):
                parts = []
                stages = ["encode", "decode", "codec"]
                if args.copy_output:
                    stages.append("receiver")
                for stage in stages:
                    key = stage + "_wall_seconds"
                    baseline = median(item[key] for item in samples[count, 1, decoder])
                    elapsed = median(item[key] for item in samples[count, workers, decoder])
                    parts.append(f"{stage}={elapsed * 1000:.3f}ms ({baseline / elapsed:.2f}x)")
                print(
                    f"{args.total_mib} MiB {pattern} {rate:.3%} n={count} workers={workers} {decoder}: "
                    + " ".join(parts),
                    flush=True,
                )
            del old, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-mib", type=int, default=512)
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 4, 16, 128, 512, 1024, 2048, 4096, 8192])
    parser.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.01])
    parser.add_argument("--patterns", nargs="+", choices=("uniform", "clustered"), default=["uniform", "clustered"])
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1],
        help="CPU threads per pass; include 1 for the serial baseline and do not exceed the smallest tensor count",
    )
    parser.add_argument(
        "--decoders",
        nargs="+",
        choices=("legacy", "buffered"),
        default=["legacy"],
        help="Snapshot output: immutable bytes or a private buffer (default: legacy for comparability)",
    )
    parser.add_argument("--copy-output", action="store_true", help="Also time an isolated writable output copy")
    parser.add_argument("--decode-profile", action="store_true", help="Time decoder substages (extra overhead)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.total_mib < 1 or args.repeats < 1 or min(args.warmup, args.seed) < 0:
        parser.error("invalid size, repeat count, warmup or seed")
    if any(n <= 0 or (args.total_mib * (1 << 19)) % n for n in args.counts):
        parser.error("counts must be positive divisors of the BF16 element count")
    if not all(0 <= d <= 1 for d in args.rates):
        parser.error("rates must be fractions in [0, 1]")
    if 1 not in args.workers or min(args.workers) < 1 or max(args.workers) > min(args.counts):
        parser.error("include --workers 1 as baseline and use at most one worker per tensor")
    if any(len(set(v)) != len(v) for v in (args.rates, args.patterns, args.counts, args.workers, args.decoders)):
        parser.error("duplicate rates, patterns, counts, workers or decoders")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            sweep(args, stream)
    except FileExistsError:
        parser.error(f"refusing to overwrite {args.output}")


if __name__ == "__main__":
    main()
