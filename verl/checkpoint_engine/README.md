Checkpoint Engine
---

### Overview

Checkpoint Engine is an unified abstract layer to synchronize weights between various training backends and inference backends. It provides three unified APIs:
- send_weights: get named tensors from generator and send them in streaming manner.
- receive_weights: return a tensor generator that yield named tensors in streaming manner.
- get_weights: return a tensor generator that yield named tensors in streaming manner, used for each inference instance update weight independently from local cache (e.g share memory, disk).

![checkpoint-engine](https://github.com/wuxibin89/verl/blob/wuxibin/doc_images/docs/_static/checkpoint_engine.png?raw=true)

### Supported Backends

||Comm Library|Topology|Hardware|Performance|Elastic|Use case|
|----|----|----|----|----|----|----|
|naive|torch.distributed|all_gather|NVIDIA/AMD/Ascend|Very High|NA|On-policy training<br>- Actor/rollout colocated
|nccl|NCCL|all_gather+broadcast|NVIDIA GPU & NCCL|Very High|Low: rebuild nccl group|Off-policy training<br>- Actor/rollout disaggregated<br>- Fixed clusters
|hccl|HCCL|all_gather+broadcast|Ascend NPU & HCCL| High|Low: rebuild hccl group|Off-policy training<br>- Actor/rollout disaggregated<br>- Fixed clusters
|nixl|NIXL|all_gather+ring p2p|Various transport backends (D2D, H2H, H2D, etc)<br>- UCX<br>- UCCL<br>- Mooncacke|Medium/High|High: dynamic adjust ring topology|Off-policy training<br>- Actor/rollout disaggregated<br>- Elastic rollout<br>- Rollout fault tolerance<br>- Heterogeneous hardware rollout
|kimi_ckpt_engine|MOONCAKE+NCCL/HCCL|p2p+broadcast|NVIDIA/Ascend|High|Low: rebuild communication group|Off-policy training<br>- Actor/rollout disaggregated<br>- Save checkpoint each time
|mooncake|Mooncake Transfer Engine|all_gather+ring p2p|NVIDIA/Ascend|High|High: dynamic adjust ring topology|Off-policy training<br>- Actor/rollout disaggregated<br>- Fixed clusters

### Cross-DC HTTP: benchmarking BF16 deltas

`crossdc_http` uses in-memory HTTP buckets. Plain full transfer remains the default.
`enable_delta=True` selects CPU snapshot deltas (`overwrite_zlib` by default,
`sparse_element`, `xor_zlib` or `tile_uint16`). Use matching code on both ends.
The Tile16 experiment still exports tensors through actor rank zero and reconstructs
full tensors on the receiver. It does **not** fuse optimizer steps or patch live device weights.

**Start here: CPU-only** (Python 3.10+ and NumPy; no model, Ray, network or NPU needed).
From the repository root:

```bash
bash scripts/run_crossdc_benchmark.sh micro --sizes-mib 1 4 16 \
    --rates 0 0.001 0.005 0.01 0.02 0.03 0.05 0.1 \
    --patterns uniform clustered --warmup 1 --repeats 5 --output codec.csv
```

Use a new path per run. `--codecs tile_uint16 sparse_element` selects a subset.
For each case all codecs replay the same seeded synthetic pair. The input is one
BF16 tensor (MiB, not model parameter count). By default we move exactly
`round(numel * rate)` distinct elements to adjacent BF16 bit patterns (`--mutation adjacent`).
`--mutation low-bit` flips only the lowest bit. Positions are uniform or in aligned 256-element
clusters with a partial last cluster. This controls locality and density; it does
not model the entropy of actual RL updates. Count changes and verify bitwise
reconstruction outside both timing windows. Increase size gradually: old and new
values, temporary indices, and decoded output all consume host RAM.

* One CSV row per measured repeat. Use median `encode_wall_seconds` and
  `decode_wall_seconds` for the complete CPU codec calls. `wire_codec=raw` means
  the candidate was not smaller. The raw decoder is a pass-through, not a device load.
* `metadata_bytes` and `value_bytes` describe the candidate **before** generic
  compression, including its format header. `candidate_bytes` is after compression,
  before fallback; `wire_bytes` counts the selected body, excluding HTTP overhead.
  `compression_ratio` is wire/raw (smaller is better). `overwrite_zlib` uses the
  zlib default level; `xor_zlib` uses level 1 and the same NumPy XOR path in both runs.
* `tile_uint16` uses `NX16`, a one-byte tag and a little-endian u64 length
  (13 bytes total), one u32 per 65,536-element tile, then each tile's sorted u16
  positions and original two-byte values. A tile with at least half its elements
  changed uses a `0xffffffff` count and raw values. Thus the candidate takes
  `13 + 4 * num_tiles + sum(min(4 * changed, 2 * elements))` bytes per tensor.
  First export, incompatible snapshots, and non-BF16 tensors go raw over HTTP.

**Fixed total bytes, varying tensor count** (Tile16 CPU only):

```bash
python3 scripts/benchmark_crossdc_tensor_count.py --total-mib 512 \
    --counts 1 4 16 128 512 1024 2048 4096 8192 --rates 0 0.01 \
    --seed 2026 --warmup 1 --repeats 5 --output tensor_counts.csv
```

The tool uses one synthetic version pair per rate and pattern, then partitions
both versions identically. Each repeat shuffles count order. Zero changes are
measured once, so this command writes 135 rows. Use a new output path each run.
The 512 MiB case requires several GiB of free host RAM. Only compare within the
same host and software stack. Take the median of `codec_wall_seconds` for each
case: this times one serial encode pass then one decode pass (no inner stage
profiling). Splitting and bitwise verification are untimed. Temporary allocations,
cache effects and the number of tile and tensor headers can all vary with splitting;
do not automatically interpret the time difference as a constant per-tensor cost.
`wire_bytes` is the sum of selected payload lengths, not HTTP bytes.

**Tile16 CPU thread scaling** (no network, accelerator, model or training required):

```bash
python3 scripts/benchmark_crossdc_tensor_count.py \
    --total-mib 336 --counts 16 --workers 1 2 4 8 16 \
    --rates 0.005 0.01 0.02 0.05 --patterns uniform clustered \
    --seed 2026 --warmup 2 --repeats 5 --output tile16_workers_336.csv
```

This produces 200 measured rows with 16 independent 21 MiB BF16 tensors per
pass. For a 32-thread run use `--total-mib 672 --counts 32 --workers 1 2 4 8 16 32`
and a new output file (240 rows). Allow several GiB of free host memory.
One worker runs serially without a pool. Larger values use persistent Python
thread pools, one task per tensor; each repeat shuffles (count, workers) pairs.
Keep 1 in `--workers` and do not exceed the smallest tensor count. Timings include
task scheduling. Pool creation is outside the timer; use warm-ups for lazy startup.
Each stage's printed speedup divides its serial median by the corresponding
parallel median on the same input. CSV times cover **all** tensors in that pass.
Divide by tensor count for amortized cost, not individual request latency.
Encoding and decoding run consecutively, not as a pipeline. This tests achievable
CPU concurrency only; a thread is not a rank and speedup is not assumed linear.

**Tile16 decoder A/B** (same wire bytes and input for both paths):

```bash
python3 scripts/benchmark_crossdc_tensor_count.py \
    --total-mib 336 --counts 16 --workers 1 2 4 \
    --decoders legacy buffered --copy-output \
    --rates 0 0.005 0.01 0.02 0.05 --patterns uniform clustered \
    --seed 2026 --warmup 2 --repeats 5 --output tile16_decode_ab.csv
```

The 270 rows include one zero-change case shared by both patterns. The benchmark
keeps `legacy` as its default for historical comparisons; HTTP Tile16 defaults
to `buffered` (set `engine_kwargs.crossdc_http.tile_buffered_decode=False` on
receivers for legacy). The other codecs and the immutable `decode_tensor` API
are unchanged. Use a fresh profile CSV path: the receiver schema has new fields.

* `legacy` patches a copy of the base and converts the result to bytes.
  `buffered` retains the private array as a read-only byte view and skips that
  serialization. An unchanged valid frame reuses the base. This is **not** an
  in-place write to the live model. Both paths keep the writable loader tensor
  separate from the baseline. The wire format, dense fallback and encoded size
  are the same. A bad frame does not replace that tensor's prior snapshot; this
  does not provide atomic rollback of an entire multi-tensor sync.
* `decode_wall_seconds` ends at the snapshot. With `--copy-output`, a separate
  pass copies each snapshot to a writable bytearray, like the CPU adapter input.
  `receiver_wall_seconds` includes this copy; `codec_wall_seconds` excludes it.
  Timings are batch wall times; neither includes HTTP, device transfer or vLLM.
  Compare legacy vs buffered medians at fixed workers, size, rate and pattern.
  The printed `x` values compare worker counts **within** one decoder only.
* Use `--decode-profile` in a separate run to attribute work. `worker_sum_*`
  columns sum per-tensor elapsed times and may overlap across threads. HTTP
  profiling also reports `max_tile_base_copy_seconds`, `max_tile_scatter_seconds`,
  `max_tile_serialize_seconds`, `max_tile_reused_snapshots` and `max_output_copy_seconds`.
  The first three are subparts of `max_apply_seconds`, not additional latency.
  For an unmodified tensor, the adapter copy still occurs even on a snapshot hit.

**Optional training runs** require an isolated Ascend allocation, the existing
NexScheduler setup and the model/data paths in
`examples/ascend_extras/run_separate_async_crossdc_e2e.sh`. This existing launcher
manages scheduler/Ray processes. The `http` shortcut starts one **single-node** job
(4 training and 4 rollout NPUs) per invocation; run sequentially. It explicitly
uses `tree` with `BW_MBPS=0`. It is not a WAN measurement.

```bash
STEPS=5 bash scripts/run_crossdc_benchmark.sh http full
STEPS=5 bash scripts/run_crossdc_benchmark.sh http overwrite_zlib
STEPS=5 bash scripts/run_crossdc_benchmark.sh http tile_uint16
```

For the existing **multi-node** deployment, use the normal placement and launcher
on each node, setting `CROSSDC_PROFILE=True FORWARD_MODE=tree BW_MBPS=0` together
with `ENABLE_DELTA=True DELTA_CODEC=tile_uint16` (or `ENABLE_DELTA=False` for full).
The manager writes `sync.csv` in the single-node output directory or
`<job_id>_sync.csv` in the multi-node `OUT_DIR`. Ensure the manager host can write
this location. Use distinct paths for concurrent jobs. In custom deployments set
`profile`, `profile_csv` and `count_changes` in `engine_kwargs.crossdc_http`.

**Reading a sync row**

* Exclude initial loads and warm-up. `seed=1` marks the first delta sync. For
  density diagnostics, add `CROSSDC_COUNT_CHANGES=True` in a separate profiled run.
  This adds a CPU scan (`count_seconds`). Divide changed counts by `compared_elements`
  and `compared_bytes` respectively only when those denominators are positive;
  zero denominators mean unmeasured. Repeated training runs need not produce identical weights.
* `weight_export_seconds` measures sender iterator wait, not all FSDP preparation.
  `device_to_cpu_seconds` includes contiguous conversion and host byte materialization.
  `diff_seconds`, `encode_seconds`, `compress_seconds` are codec substeps.
  `pack_seconds` covers bucket join and JSON; `bucket_meta_bytes` counts JSON only.
  `http_post_seconds` includes forwarding ACKs, retries and backpressure. `wire_bytes`
  counts a logical bucket once, not all physical copies or retries. `effective_mbps`
  uses the entire sender window and is **not** link capacity.
* `max_` values are independent receiver maxima. `max_reconstruct_seconds`
  covers CPU delta reconstruction, including `decode`, `decompress` and `apply`
  (not vLLM application). `max_cpu_to_device_seconds` only covers explicit transfer
  in this engine; CPU/SHM adapters may move data later. `max_engine_update_seconds`
  includes input queue waits and the adapter call. `e2e_sync_seconds` is the
  manager wall clock from abort through resuming generation, excluding CSV writing.
  These windows overlap. Never sum them or infer WAN bandwidth from them.

##### kimi_ckpt_engine detail:

In the kimi_ckpt_engine workflow, the actor first offloads the weights to the CPU, and the rollout creates a sub communication group that includes all the cards for the rollout. Then, using Mooncake transfer engine, these weights are transmitted via P2P to a specific worker in the rollout, followed by a broadcast to all other rollout workers.

<img src="https://github.com/kip-cxj/verl/blob/cxj/doc_imgs/docs/_static/kimi_ckpt_engine.png?raw=true" alt="kimi-ckpt-engine" width="50%">

This mode requires the P2P feature of checkpoint_engine. Please ensure you have installed it via pip install 'checkpoint-engine[p2p]' and that your version is 0.4.0 or higher.

In addition, during the installation of checkpoint-engine[p2p], the transfer engine will be installed. However, This library has no prebuilt packages for Ascend devices and must be compiled from source. For detailed compilation instructions, see: [transfer-engine: ascend direct](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/ascend_direct_transport.md)

Note: Important Configuration for Ascend Devices
1. In Ascend 950, you need enable whitelist to support kimi-checkpoint-engine. you should set the following environment variable and create
a json file to add your device ip addresses.

```bash
export HCCL_WHITELIST_DISABLE=0
export HCCL_WHITELIST_FILE=/path/to/whitelist.json
```

In whitelist json file, you need to add IP addresses using the following format.

```json
{ "host_ip": ["ip1"], ["ip2"] }
```

2. If you are using CANN version >= 8.5.0 on Ascend devices, you must set the following environment variable to enable intra-node ROCE:

```bash
export HCCL_INTRA_ROCE_ENABLE=1
```

### Benchmark
1. benchmark setup
- model: Qwen/Qwen3-30B-A3B-Base
- actor: fsdp world_size=2 (since Ascend 910C has 64GB of HBM, we set world_size=4)
- rollout: num_rollout=30 (only receive weight without cuda ipc to vllm/sglang)
```bash
pytest tests/checkpoint_engine/test_correctness_on_gpu.py
pytest tests/checkpoint_engine/test_correctness_on_npu.py
pytest tests/checkpoint_engine/test_special_server_adapter.py
```

2. benchmark result

| hardware | backend | time cost (s) | Bandwidth(GB/s) |
|----|----|----|----|
|4*8 H100, ConnectX-7 400 Gbps (InfiniBand)| NCCL | ~7 | 8.25|
|4*8 H100, ConnectX-7 400 Gbps (InfiniBand)| NIXL | ~7 | 8.25|
|2*16 Ascend 910C, inner suppernode| HCCL | ~11 | 5.3|
|2*16 Ascend 910C, inner suppernode| kimi_ckpt_engine | offload: 7 update: 3.5 | 16.5|
|2*8 H100, ConnectX-7 400 Gbps (InfiniBand)| mooncake | 5.93 | 9.44|
