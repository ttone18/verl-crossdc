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
