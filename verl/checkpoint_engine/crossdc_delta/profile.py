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
