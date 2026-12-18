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
"""CPU unit test for NexSchedulerPhaseClient against a live HTTP mock server."""

from __future__ import annotations

import importlib.util
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

VERL_ROOT = Path(__file__).resolve().parents[3]


def _load_phase_client_class():
    # Load NexSchedulerPhaseClient directly without pulling full verl/ray/torch_npu deps.
    import sys
    import types

    saved = {}
    stubs = {
        "verl": types.ModuleType("verl"),
        "verl.trainer": types.ModuleType("verl.trainer"),
        "verl.trainer.ppo": types.ModuleType("verl.trainer.ppo"),
        "verl.trainer.ppo.v1": types.ModuleType("verl.trainer.ppo.v1"),
        "verl.trainer.ppo.v1.trainer_base": types.ModuleType("verl.trainer.ppo.v1.trainer_base"),
        "verl.trainer.ppo.v1.trainer_separate_async": types.ModuleType("verl.trainer.ppo.v1.trainer_separate_async"),
        "verl.trainer.ppo.v1.trainer_sync": types.ModuleType("verl.trainer.ppo.v1.trainer_sync"),
        "verl.utils": types.ModuleType("verl.utils"),
        "verl.utils.debug": types.ModuleType("verl.utils.debug"),
    }
    stubs["verl.trainer.ppo.v1.trainer_base"].KVBatchMeta = object
    stubs["verl.trainer.ppo.v1.trainer_base"].register_trainer = lambda name: (lambda cls: cls)
    stubs["verl.trainer.ppo.v1.trainer_separate_async"].PPOTrainerSeparateAsync = type("PPOTrainerSeparateAsync", (), {})
    stubs["verl.trainer.ppo.v1.trainer_sync"].PPOTrainerSync = type("PPOTrainerSync", (), {})
    stubs["verl.utils.debug"].marked_timer = MagicMock()

    for k, v in stubs.items():
        saved[k] = sys.modules.get(k)
        sys.modules[k] = v
    try:
        spec = importlib.util.spec_from_file_location(
            "_test_trainer_nexscheduler",
            str(VERL_ROOT / "verl/trainer/ppo/v1/trainer_nexscheduler.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.NexSchedulerPhaseClient
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class NexSchedulerPhaseClientTest(unittest.TestCase):
    def test_register_acquire_complete_roundtrip(self):
        client_cls = _load_phase_client_class()
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                seen.append((self.path, body))
                if self.path == "/phase/register_job":
                    resp = {"job_id": body["job_id"], "group_id": "g1", "group_members": [body["job_id"]]}
                elif self.path == "/phase/acquire":
                    resp = {
                        "status": "granted",
                        "lease_id": "lease-abc",
                        "group_id": "g1",
                        "hrrs_score": 1.25,
                        "service_time_hint": 10.0,
                        "switch_cost": 0.0,
                    }
                elif self.path == "/phase/complete":
                    resp = {"status": "completed", "phase": "train", "free_gpus": 4}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            client = client_cls(f"http://127.0.0.1:{port}", job_id="job-a", gpu_count=4, algo="grpo")
            reg = client.register_job()
            self.assertEqual(reg["group_id"], "g1")

            timing = {}
            with client.phase_lease(step=1, phase="train", timing_raw=timing) as grant:
                self.assertEqual(grant["lease_id"], "lease-abc")
            self.assertIn("nexscheduler/wait_train", timing)

            self.assertEqual([p for p, _ in seen], ["/phase/register_job", "/phase/acquire", "/phase/complete"])
            self.assertEqual(seen[1][1]["phase"], "train")
            self.assertEqual(seen[2][1]["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
