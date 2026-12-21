# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Check the real HTTP receiver and paired benchmark without a model or an accelerator."""

import csv
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch.distributed as dist


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required for control-plane barriers")
def test_paired_http(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/benchmark_crossdc_http.py"
    output = tmp_path / "results.csv"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CROSSDC_RECEIVER_IP="127.0.0.1")
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--nproc-per-node=2",
        "--master-addr=127.0.0.1",
        f"--master-port={port}",
        str(script),
        "--tensor-mib",
        "1",
        "--tensors",
        "8",
        "--bucket-mib",
        "1",
        "--full-bucket-mib",
        "4",
        "--rates",
        "0.1",
        "--patterns",
        "uniform",
        "--warmup",
        "1",
        "--repeats",
        "2",
        "--profile",
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True, env=env, cwd=tmp_path, timeout=120)
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    for step in ["0", "1"]:
        subset = [row for row in rows if row["repeat"] == step]
        assert {row["version"] for row in subset} == {step}
        assert {(row["mode"], row["encode_workers"], row["decode_workers"]) for row in subset} == {
            ("full", "1", "1"),
            ("tile_uint16", "1", "1"),
            ("tile_uint16", "2", "2"),
            ("tile_uint16", "4", "2"),
        }
        for row in subset:
            assert row["verified_bitwise"] == "1"
            assert int(row["buckets"]) == 2
            assert float(row["http_to_cpu_seconds"]) == max(
                float(row["sender_seconds"]), float(row["slowest_receiver_seconds"])
            )
            assert 0 < float(row["slowest_first_tensor_seconds"]) <= float(row["slowest_receiver_seconds"])
            assert float(row["http_post_seconds"]) > 0
            if row["mode"] == "full":
                assert int(row["wire_bytes"]) == 8 << 20
            else:
                assert int(row["wire_bytes"]) == 8 * (13 + 4 * 8) + 4 * round(0.1 * (4 << 20))
                assert int(row["delta_tensors"]) == 8
