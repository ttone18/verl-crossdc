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
"""Paired full vs Tile16 over the real HTTP engine. Launch with torchrun, CPU only."""

import argparse
import asyncio
import csv
import os
import random
import sys
from contextlib import ExitStack
from datetime import timedelta
from ipaddress import IPv4Address
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from benchmark_crossdc_delta import make_pair

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verl.checkpoint_engine.crossdc_http_checkpoint_engine import CrossDCHttpCheckpointEngine  # noqa: E402


def versions(args, rate, pattern):
    """Build identical synthetic BF16 states independently on each rank."""
    pair = make_pair(args.tensor_mib * args.tensors, rate, pattern, args.seed, "adjacent")
    return [torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(args.tensors, -1) for data in pair]


def worker_pair(text):
    """Parse a positive sender:receiver worker pair."""
    try:
        enc, dec = map(int, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected encoder:decoder, e.g. 4:2") from error
    if min(enc, dec) < 1:
        raise argparse.ArgumentTypeError("workers must be positive")
    return enc, dec


def create_engine(args, rank, workers):
    """Create an independent snapshot chain for one benchmark variant."""
    engine = CrossDCHttpCheckpointEngine(
        bucket_size=(args.bucket_mib if workers else args.full_bucket_mib) << 20,
        is_master=rank == 0,
        receiver_ip=args.receiver_ip,
        forward_mode="tree",
        enable_delta=workers is not None,
        delta_codec="tile_uint16",
        encode_workers=workers[0] if workers else 1,
        decode_workers=workers[1] if workers else 1,
        profile=args.profile,
        target_device="cpu",
        bandwidth_limit_mbps=0,
        http_timeout=args.timeout,
        max_retries=1,
    )
    try:
        meta = [None] * dist.get_world_size()
        dist.all_gather_object(meta, engine.prepare())
        engine.init_process_group(rank, len(meta), [m["recv_url"] for m in meta[1:]])
        return engine
    except BaseException:
        engine.close()
        raise


async def transfer(engine, state, step):
    """Measure local elapsed windows from a common barrier; verify after stopping timers."""
    outputs = []
    first_ready = 0.0
    dist.barrier()
    start = perf_counter()
    if engine.rank == 0:
        weights = ((f"weight_{i}", t) for i, t in enumerate(state.unbind()))
        metrics = await engine.send_weights(weights, global_steps=step)
    else:
        async for item in engine.receive_weights(global_steps=step):
            if not outputs:
                first_ready = perf_counter() - start
            outputs.append(item)
        metrics = engine.receive_stats or {}
    elapsed = perf_counter() - start
    # A fast receiver must not start expensive validation while its peers are timed.
    dist.barrier()
    if engine.rank:
        if len(outputs) != len(state):
            raise RuntimeError(f"step {step}: incomplete tensor stream on rank {engine.rank}")
        for i, (name, tensor) in enumerate(outputs):
            if name != f"weight_{i}" or tensor.shape != state[i].shape or tensor.dtype != state.dtype:
                raise RuntimeError(f"step {step}: unexpected tensor {name} on rank {engine.rank}")
            if not torch.equal(tensor.view(torch.int16), state[i].view(torch.int16)):
                raise RuntimeError(f"step {step}: bit mismatch for {name} on rank {engine.rank}")
    reports = [None] * engine.world_size
    dist.all_gather_object(reports, (elapsed, metrics, first_ready))
    sender, sent, _ = reports[0]
    received = reports[1:]
    result = {
        "sender_seconds": sender,
        "slowest_receiver_seconds": max(t for t, _, _ in received),
        "slowest_first_tensor_seconds": max(t for _, _, t in received),
        "http_to_cpu_seconds": max(t for t, _, _ in reports),
        "raw_bytes": state.numel() * state.element_size(),
        "wire_bytes": round(sent["crossdc_http/wire_mb"] * 1e6),
        "receive_tail_seconds": max(0.0, max(t for t, _, _ in received) - sender),
        "buckets": int(sent["crossdc_http/buckets"]),
        "delta_tensors": int(sent["crossdc_http/delta_tensors"]),
        "verified_bitwise": 1,
    }
    if engine.profile:
        for key in (
            "http_post_seconds",
            "device_to_cpu_seconds",
            "encode_wait_seconds",
            "pack_seconds",
            "diff_seconds",
            "encode_seconds",
            "bucket_meta_bytes",
        ):
            result[key] = sent["crossdc_http/" + key]
        for key in (
            "queue_wait_seconds",
            "decode_wait_seconds",
            "reconstruct_seconds",
            "output_copy_seconds",
            "tile_base_copy_seconds",
            "tile_scatter_seconds",
            "decode_seconds",
            "tile_reused_snapshots",
        ):
            result["max_" + key] = (
                max(stats[key] for _, stats, _ in received)
                if engine.enable_delta or key == "queue_wait_seconds"
                else None
            )
    return result


async def benchmark(args):
    """Alternate versions and shuffle the paired paths without timing input creation."""
    rank = dist.get_rank()
    # Reject mismatched schedules before participants can wait on different HTTP endpoints.
    schedules = [None] * dist.get_world_size()
    schedule = {k: v for k, v in vars(args).items() if k not in {"output", "receiver_ip"}}
    dist.all_gather_object(schedules, schedule)
    if any(other != schedule for other in schedules):
        raise ValueError("All ranks must use the same benchmark configuration")
    rng = random.Random(args.seed)
    writer = None
    with ExitStack() as stack:
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.output.open("x", encoding="utf-8", newline=""))
        for rate in args.rates:
            for pattern in args.patterns[:1] if rate == 0 else args.patterns:
                states = versions(args, rate, pattern)
                with ExitStack() as engines:
                    paths = {}
                    for pair in [None, *args.pairs]:
                        engine = create_engine(args, rank, pair)
                        engines.callback(engine.close)
                        await asyncio.wait_for(transfer(engine, states[0], 0), timeout=args.timeout)
                        paths[pair] = engine
                    for step in range(1, args.warmup + args.repeats + 1):
                        order = list(paths)
                        rng.shuffle(order)
                        for seq, pair in enumerate(order):
                            timing = await asyncio.wait_for(
                                transfer(paths[pair], states[step % 2], step), timeout=args.timeout
                            )
                            if rank or step <= args.warmup:
                                continue
                            row = dict(
                                mode="tile_uint16" if pair else "full",
                                encode_workers=pair[0] if pair else 1,
                                decode_workers=pair[1] if pair else 1,
                                tensor_mib=args.tensor_mib,
                                tensors=args.tensors,
                                bucket_mib=args.bucket_mib if pair else args.full_bucket_mib,
                                nodes=dist.get_world_size() // int(os.environ["LOCAL_WORLD_SIZE"]),
                                receivers=dist.get_world_size() - 1,
                                seed=args.seed,
                                target_rate=rate,
                                pattern=pattern,
                                repeat=step - args.warmup - 1,
                                sequence=seq,
                                version=step % 2,
                                profile=int(args.profile),
                                **timing,
                            )
                            if writer is None:
                                writer = csv.DictWriter(stream, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            stream.flush()
                            print(
                                f"step={step} {pattern} {rate:.2%} {pair or 'full'} "
                                f"buckets={timing['buckets']} CPU-ready={timing['http_to_cpu_seconds']:.4f}s",
                                flush=True,
                            )
                del states, paths, engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-mib", type=int, default=21)
    parser.add_argument("--tensors", type=int, default=16)
    parser.add_argument("--bucket-mib", type=int, default=2)
    parser.add_argument("--full-bucket-mib", type=int, help="Optional separate full baseline bucket size")
    parser.add_argument("--pairs", type=worker_pair, nargs="+", default=[(1, 1), (2, 2), (4, 2)])
    parser.add_argument("--rates", type=float, nargs="+", default=[0.01])
    parser.add_argument("--patterns", choices=["uniform", "clustered"], nargs="+", default=["uniform", "clustered"])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.full_bucket_mib is None:
        args.full_bucket_mib = args.bucket_mib
    if (
        min(args.tensor_mib, args.tensors, args.bucket_mib, args.full_bucket_mib, args.repeats, args.timeout) < 1
        or min(args.warmup, args.seed) < 0
    ):
        parser.error("invalid size, repeat count, timeout, warmup or seed")
    if not all(0 <= rate <= 1 for rate in args.rates) or len(set(args.pairs)) != len(args.pairs):
        parser.error("rates must be in [0,1], pairs must be unique")
    if len(set(args.rates)) != len(args.rates) or len(set(args.patterns)) != len(args.patterns):
        parser.error("duplicate rates or patterns")
    if max(max(pair) for pair in args.pairs) > args.tensors:
        parser.error("worker count exceeds tensor count")
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        parser.error("launch with torchrun and at least two processes")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must name a new CSV file")
    args.receiver_ip = str(IPv4Address(os.getenv("CROSSDC_RECEIVER_IP", "127.0.0.1")))
    if int(os.environ["WORLD_SIZE"]) > int(os.environ["LOCAL_WORLD_SIZE"]) and int(os.environ["RANK"]) > 0:
        if IPv4Address(args.receiver_ip).is_loopback or IPv4Address(args.receiver_ip).is_unspecified:
            parser.error("set CROSSDC_RECEIVER_IP on each receiver host for multi-node runs")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=args.timeout))
    try:
        asyncio.run(benchmark(args))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
