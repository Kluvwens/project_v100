"""Offline checks of resumption, grading preflight and GPU handoffs. No server or GPU required."""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import grade_sandbox
import qwen_artifact

ROOT = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location("fixture", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Maintenance(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "fixture.ninfer"
        self.model.write_bytes(b'{"volume_id":"' + b"ab" * 16 + b'"}')
        self.output = str(self.root / "answers.jsonl")

    def test_model_identity(self):
        meta = {"name": "Qwen4-35B-A3B-Unbound-v1.3-Q4_K_M", "files": [{"payload_bytes": 20}]}
        Path(str(self.model) + ".conversion.json").write_text(json.dumps(meta))
        volume = Path(str(self.model) + ".ngram")
        volume.write_bytes(bytes(44) + bytes.fromhex("ab" * 16))
        stat = Path.stat
        def sized(p):
            if p == volume:
                return type("Volume", (), {"st_size": 21845827584})
            return stat(p)
        with patch.object(Path, "stat", sized):
            self.assertEqual(qwen_artifact.verify(self.model, "v1.3"), meta["name"])
            with self.assertRaises(ValueError):
                qwen_artifact.verify(self.model, "v1.2")
            volume.write_bytes(bytes(60))
            with self.assertRaises(ValueError):
                qwen_artifact.verify(self.model, "v1.3")

    def test_resume(self):
        bench = load("qwen4-bench/qwen4_bench.py")
        bench.big_jobs = lambda: []
        items = [{"id": "a"}, {"id": "b"}]
        with patch.dict(os.environ, BENCH_MODEL=str(self.model)):
            bench.run_items(self.output, items, lambda _: {"correct": True})
            bench.run_items(self.output, items, lambda _: self.fail("repeated generation"))
            with self.assertRaises(ValueError):
                bench.run_items(self.output, items[::-1], self.fail)
            with open(self.output, "a") as f:
                f.write('{"id":"a"}\n')
            with self.assertRaises(ValueError):
                bench.run_items(self.output, items, self.fail)
            self.model.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                bench.run_items(self.output, items, self.fail)

    def test_no_grader_fallback(self):
        with patch.object(grade_sandbox, "check_runtime", side_effect=RuntimeError), \
                patch.object(grade_sandbox.subprocess, "Popen") as run:
            with self.assertRaises(RuntimeError):
                grade_sandbox.grade("humaneval", "")
            run.assert_not_called()

    def test_gpu_idle(self):
        # Exercise the actual Python here-document with a synthetic state file and HTTP response.
        snippet = (ROOT / "gpu-handoff.sh").read_text().split("<<'PY'\n")[1].split("\nPY\n")[0]
        state = self.root / "discord-bot/state.json"
        state.parent.mkdir()
        def check(jobs, pending, lane="big"):
            state.write_text(json.dumps({"jobs": jobs}))
            reply = io.BytesIO(json.dumps({"queue_running": [], "queue_pending": pending}).encode())
            reply.headers = {"X-V100-Lane": lane}
            with patch.object(Path, "home", return_value=self.root), \
                    patch.object(sys, "argv", ["-", "big", "8188", "running"]), \
                    patch("urllib.request.urlopen", return_value=reply):
                exec(compile(snippet, "gpu-handoff.sh", "exec"), {})
        check([{"lane": "small"}], [])
        for args in (([{"lane": "big"}], []), ([], ["web"]), ([], [], "small"), ([], [], None)):
            with self.assertRaises(SystemExit):
                check(*args)


if __name__ == "__main__":
    unittest.main()
