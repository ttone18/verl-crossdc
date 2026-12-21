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
"""CLI and paired input tests for the synthetic CPU benchmark."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/benchmark_crossdc_delta.py"


def test_paired_csv(tmp_path):
    dest = tmp_path / "paired.csv"
    command = [
        sys.executable,
        str(SCRIPT),
        "--output",
        str(dest),
        "--sizes-mib",
        "1",
        "--rates",
        "0",
        "0.01",
        "--warmup",
        "1",
        "--repeats",
        "2",
    ]
    subprocess.run(command, cwd=tmp_path, check=True)
    with dest.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 32
    assert {r["codec"] for r in rows} == {"xor_zlib", "overwrite_zlib", "sparse_element", "tile_uint16"}
    for r in rows:
        k = round(524288 * float(r["target_rate"]))
        assert int(r["changed_elements"]) == k
        assert k <= int(r["changed_bytes"]) <= 2 * k
        assert r["verified_bitwise"] == "1"
        assert int(r["wire_bytes"]) == min(int(r["candidate_bytes"]), int(r["raw_bytes"]))
        if r["codec"] == "tile_uint16":
            assert int(r["wire_bytes"]) == 13 + 4 * 8 + 4 * k
            assert int(r["metadata_bytes"]) + int(r["value_bytes"]) == int(r["candidate_bytes"])
    original = dest.read_bytes()
    assert subprocess.run(command, cwd=tmp_path).returncode != 0
    assert original == dest.read_bytes()


@pytest.mark.parametrize("rate", ["nan", "-0.01", "1.1"])
def test_bad_fraction(tmp_path, rate):
    dest = tmp_path / "bad.csv"
    assert subprocess.run([sys.executable, str(SCRIPT), "--output", str(dest), "--rates", rate]).returncode != 0
    assert not dest.exists()


COUNT_SCRIPT = SCRIPT.with_name("benchmark_crossdc_tensor_count.py")


def test_tensor_count_sweep(tmp_path):
    dest = tmp_path / "split.csv"
    command = [
        sys.executable,
        str(COUNT_SCRIPT),
        "--total-mib",
        "1",
        "--counts",
        "1",
        "4",
        "8",
        "16",
        "--rates",
        "0",
        "0.01",
        "1",
        "--warmup",
        "1",
        "--repeats",
        "2",
        "--output",
        str(dest),
    ]
    subprocess.run(command, check=True, cwd=tmp_path)
    with dest.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 * 4 * 2  # Zero is shared by both patterns.
    for row in rows:
        count = int(row["tensor_count"])
        assert int(row["tensor_bytes"]) * count == 1 << 20
        tiles = max(8, count)
        assert int(row["logical_tiles"]) == tiles
        k = round(524288 * float(row["target_rate"]))
        assert int(row["changed_elements"]) == k
        assert row["verified_bitwise"] == "1"
        assert float(row["codec_wall_seconds"]) == pytest.approx(
            float(row["encode_wall_seconds"]) + float(row["decode_wall_seconds"])
        )
        if k == 524288:
            assert int(row["raw_tensors"]) == count
            assert int(row["wire_bytes"]) == 1 << 20
        else:
            assert int(row["raw_tensors"]) == 0
            assert int(row["wire_bytes"]) == 13 * count + 4 * tiles + 4 * k
    original = dest.read_bytes()
    assert subprocess.run(command, cwd=tmp_path).returncode != 0
    assert original == dest.read_bytes()


def test_parallel_matches_serial(tmp_path):
    dest = tmp_path / "parallel.csv"
    command = [
        sys.executable,
        str(COUNT_SCRIPT),
        "--total-mib",
        "1",
        "--counts",
        "4",
        "8",
        "--workers",
        "1",
        "2",
        "4",
        "--rates",
        "0.01",
        "1",
        "--warmup",
        "1",
        "--repeats",
        "2",
        "--output",
        str(dest),
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True, cwd=tmp_path)
    assert "workers=4" in result.stdout
    with dest.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 3 * 2 * 2 * 2
    cases = {}
    for row in rows:
        key = tuple(row[k] for k in ("pattern", "target_rate", "tensor_count", "repeat"))
        cases.setdefault(key, {})[row["workers"]] = tuple(
            row[k] for k in ("wire_bytes", "raw_tensors", "changed_elements")
        )
        assert row["verified_bitwise"] == "1"
        assert float(row["codec_wall_seconds"]) == pytest.approx(
            float(row["encode_wall_seconds"]) + float(row["decode_wall_seconds"])
        )
    for group in cases.values():
        assert set(group) == {"1", "2", "4"}
        assert len(set(group.values())) == 1


@pytest.mark.parametrize("workers", [["2"], ["0", "1"], ["1", "1"], ["1", "8"]])
def test_invalid_workers(tmp_path, workers):
    dest = tmp_path / "invalid.csv"
    command = [sys.executable, str(COUNT_SCRIPT), "--counts", "4", "--workers", *workers, "--output", str(dest)]
    assert subprocess.run(command, cwd=tmp_path).returncode != 0
    assert not dest.exists()


def test_partition_requires_whole_elements(tmp_path):
    dest = tmp_path / "invalid.csv"
    command = [sys.executable, str(COUNT_SCRIPT), "--total-mib", "1", "--counts", "3", "--output", str(dest)]
    assert subprocess.run(command, cwd=tmp_path).returncode != 0
    assert not dest.exists()


def test_decoder_comparison_with_output_copy(tmp_path):
    dest = tmp_path / "decoder.csv"
    command = [
        sys.executable,
        str(COUNT_SCRIPT),
        "--total-mib",
        "1",
        "--counts",
        "4",
        "--rates",
        "0",
        "0.01",
        "1",
        "--patterns",
        "uniform",
        "--workers",
        "1",
        "2",
        "--decoders",
        "legacy",
        "buffered",
        "--warmup",
        "0",
        "--repeats",
        "1",
        "--copy-output",
        "--decode-profile",
        "--output",
        str(dest),
    ]
    subprocess.run(command, cwd=tmp_path, check=True)
    with dest.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    for row in rows:
        assert row["verified_bitwise"] == "1"
        assert float(row["receiver_wall_seconds"]) == pytest.approx(
            float(row["decode_wall_seconds"]) + float(row["output_copy_wall_seconds"])
        )
        if row["decoder"] == "buffered":
            assert float(row["worker_sum_tile_serialize_seconds"]) == 0
            if float(row["target_rate"]) == 0:
                assert float(row["worker_sum_tile_base_copy_seconds"]) == 0
    for rate in (0, 0.01, 1):
        assert len({r["wire_bytes"] for r in rows if float(r["target_rate"]) == rate}) == 1
