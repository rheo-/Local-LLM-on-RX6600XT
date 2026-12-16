import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

try:
    from tests._load import load_script
except ImportError:  # when run via `unittest discover -s tests`
    from _load import load_script

bm = load_script("benchmark_models")

_DATASET = Path(__file__).resolve().parent.parent / "data" / "test_qa.jsonl"


class _FakeHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/api/generate":
            self._send_json(
                {
                    "response": "A",
                    "thinking": "",
                    "eval_count": 1,
                    "eval_duration": 1_000_000,
                    "prompt_eval_count": 10,
                    "prompt_eval_duration": 10_000_000,
                }
            )
        elif self.path == "/v1/chat/completions":
            self._send_json(
                {
                    "choices": [
                        {"message": {"content": "B", "reasoning_content": ""}}
                    ],
                    "timings": {
                        "predicted_n": 1,
                        "predicted_ms": 10.0,
                        "prompt_n": 10,
                        "prompt_ms": 100.0,
                    },
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 1,
                        "total_tokens": 11,
                    },
                }
            )
        elif self.path == "/api/show":
            self._send_json(
                {"digest": "sha256:fake-model-digest", "capabilities": ["completion"]}
            )
        elif self.path == "/api/tags":
            self._send_json(
                {"models": [{"name": "fake-model", "digest": "sha256:fake-model-digest"}]}
            )
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    do_POST = _handle
    do_GET = _handle

    def log_message(self, format, *args):  # silence test output
        pass


class TestFakeServerSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _run_benchmark(self, backend: str, tmp: Path, extra=()) -> dict:
        log_path = tmp / "results.jsonl"
        summary_path = tmp / "summary.json"
        argv = [
            "benchmark_models.py",
            "--dataset", str(_DATASET),
            "--limit", "2",
            "--backend", backend,
            "--url", self.base_url,
            "--model", "fake-model",
            "--log-file", str(log_path),
            "--summary-file", str(summary_path),
            "--scoreboard-file", str(tmp / "scoreboard.jsonl"),
            *extra,
        ]
        with mock.patch.object(sys, "argv", argv):
            with contextlib.redirect_stdout(io.StringIO()):
                bm.main()
        self.assertTrue(summary_path.is_file(), "summary file was not written")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    def test_ollama_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summary = self._run_benchmark("ollama", tmp_path)
            self.assertEqual(summary["total"], 2)
            self.assertIsInstance(summary["accuracy_pct"], (int, float))
            self.assertEqual(summary["accuracy_pct"], 50.0)  # fake always answers "A"
            self.assertEqual(summary["model_digest"], "sha256:fake-model-digest")
            vram_log = tmp_path / "results_vram.jsonl"
            self.assertTrue(vram_log.is_file(), "VRAM log file was not created")

    def test_llamacpp_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = self._run_benchmark("llama.cpp", tmp_path := Path(tmp))
            self.assertEqual(summary["total"], 2)
            self.assertIsInstance(summary["accuracy_pct"], (int, float))
            self.assertEqual(summary["accuracy_pct"], 0.0)  # fake always answers "B"
            self.assertTrue((tmp_path / "results_vram.jsonl").is_file())

    def test_resume_skips_completed_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            first = self._run_benchmark("ollama", tmp_path)
            self.assertEqual(first["total"], 2)
            log_path = tmp_path / "results.jsonl"
            ids_before = [json.loads(l)["id"] for l in log_path.read_text().splitlines() if l.strip()]
            self.assertEqual(len(ids_before), 2)

            second = self._run_benchmark("ollama", tmp_path, extra=("--resume",))
            self.assertEqual(second["total"], 2)
            ids_after = [json.loads(l)["id"] for l in log_path.read_text().splitlines() if l.strip()]
            self.assertEqual(ids_after, ids_before, "resume must not duplicate completed items")


if __name__ == "__main__":
    unittest.main()
