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
"""Optional additive counters for one tensor or one complete synchronization."""

import csv
from pathlib import Path
from time import perf_counter


def add(stats, key, value):
    if stats is not None:
        stats[key] = stats.get(key, 0) + value


def finish(stats, key, started):
    """End one non-overlapping stage and return the start of the next stage."""
    if stats is not None:
        now = perf_counter()
        add(stats, key, now - started)
        return now
    return 0.0


_SENDER_MAX_KEYS = {
    "crossdc_http/sync_seconds",
    "crossdc_http/encode_wait_seconds",
    "crossdc_http/diff_seconds",
    "crossdc_http/encode_seconds",
    "crossdc_http/compress_seconds",
    "crossdc_http/pack_seconds",
    "crossdc_http/http_post_seconds",
    "crossdc_http/weight_export_seconds",
    "crossdc_http/device_to_cpu_seconds",
    "crossdc_http/count_seconds",
}

_SENDER_META_KEYS = {
    "crossdc_http/count_changes",
    "crossdc_http/encode_workers",
    "crossdc_http/decode_workers",
    "crossdc_http/tile_buffered_decode",
    "crossdc_http/seed",
}


def summarize_senders(senders):
    """Aggregate metrics across P parallel actor senders into a single global view."""
    results = [row for row in senders if isinstance(row, dict) and row]
    if not results:
        return {}
    if len(results) == 1:
        return dict(results[0])

    merged = {}
    for key in results[0]:
        vals = [row[key] for row in results if key in row]
        if key in _SENDER_MAX_KEYS:
            merged[key] = max(vals)
        elif key in _SENDER_META_KEYS:
            merged[key] = max(vals)
        elif key in ("crossdc_http/compression_ratio", "crossdc_http/effective_mbps"):
            continue
        else:
            merged[key] = sum(vals)

    raw_mb = merged.get("crossdc_http/raw_mb", 0.0)
    wire_mb = merged.get("crossdc_http/wire_mb", 0.0)
    elapsed = max(1e-6, float(merged.get("crossdc_http/sync_seconds", 0.0)))
    merged["crossdc_http/compression_ratio"] = (wire_mb / raw_mb) if raw_mb > 0 else 1.0
    merged["crossdc_http/effective_mbps"] = (wire_mb * 8.0) / elapsed
    return merged


def summarize_receivers(receivers):
    """Maximum per phase across receivers. Maxima may come from different ranks."""
    results = [row for row in receivers if isinstance(row, dict)]
    if not results:
        return {}
    return {f"crossdc_http/max_{key}": max(row[key] for row in results) for key in results[0]}


def append_profile(path, step, config, metrics):
    """Single manager writer, one row per successful sync. Never truncate an existing run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "step": step,
        "codec": config.get("delta_codec", "overwrite_zlib") if config.get("enable_delta") else "full",
        "forward_mode": config.get("forward_mode", "tree"),
        **{
            key.removeprefix("crossdc_http/"): metrics[key]
            for key in sorted(metrics)
            if key.startswith("crossdc_http/")
        },
    }
    with path.open("a+", newline="", encoding="utf-8") as stream:
        stream.seek(0)
        header = next(csv.reader(stream), None)
        if header is not None and header != list(row):
            raise ValueError(f"Incompatible profile CSV header in {path}; choose a new output path")
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if header is None:
            writer.writeheader()
        writer.writerow(row)
