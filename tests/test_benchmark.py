import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from tests._load import load_script
except ImportError:  # when run via `unittest discover -s tests`
    from _load import load_script

bm = load_script("benchmark_models")
gp = load_script("generate_plots")


class TestScoring(unittest.TestCase):
    def test_extract_prediction_fullwidth_letter(self):
        self.assertEqual(bm.extract_prediction("Ｂ", "B"), "B")

    def test_extract_prediction_first_letter_word(self):
        self.assertEqual(bm.extract_prediction("The answer is B.", "B"), "B")
        self.assertEqual(bm.extract_prediction("", "B"), "")

    def test_score_prediction_case_and_width(self):
        self.assertTrue(bm.score_prediction("b", "B"))
        self.assertTrue(bm.score_prediction("Ａ", "A"))
        self.assertFalse(bm.score_prediction("A", "B"))


class TestThinkingTags(unittest.TestCase):
    def test_split_thinking_tags_closed_and_unclosed(self):
        visible, thinking = bm.split_thinking_tags("<think>reason</think>Answer")
        self.assertEqual((visible, thinking), ("Answer", "reason"))

        visible, thinking = bm.split_thinking_tags("Answer<think>reason tail")
        self.assertEqual((visible, thinking), ("Answer", "reason tail"))


class TestBoolAndBackend(unittest.TestCase):
    def test_parse_bool_arg_variants(self):
        for raw in ("true", "1", "yes", " TRUE "):
            self.assertIs(bm.parse_bool_arg(raw), True, raw)
        for raw in ("false", "0", "no"):
            self.assertIs(bm.parse_bool_arg(raw), False, raw)
        self.assertIsNone(bm.parse_bool_arg(None))
        self.assertIsNone(bm.parse_bool_arg("maybe"))

    def test_normalize_backend_aliases(self):
        self.assertEqual(bm.normalize_backend("ollama"), "ollama")
        for alias in ("llama.cpp", "llamacpp", "llama_cpp", "llama-server"):
            self.assertEqual(bm.normalize_backend(alias), "llama.cpp", alias)
        with self.assertRaises(ValueError):
            bm.normalize_backend("vllm")


class TestComputeMetrics(unittest.TestCase):
    def test_compute_metrics_ollama_fixture(self):
        resp = {
            "eval_count": 100,
            "eval_duration": 2_000_000_000,
            "prompt_eval_count": 200,
            "prompt_eval_duration": 1_000_000_000,
        }
        metrics = bm.compute_metrics(resp, 2.5, backend="ollama")
        self.assertEqual(metrics["eval_count"], 100)
        self.assertEqual(metrics["gen_seconds"], 2.0)
        self.assertEqual(metrics["gen_tokens_per_sec"], 50.0)
        self.assertEqual(metrics["prompt_eval_count"], 200)
        self.assertEqual(metrics["prompt_tokens_per_sec"], 200.0)
        self.assertEqual(metrics["wall_seconds"], 2.5)

    def test_compute_metrics_llamacpp_fixture(self):
        resp = {
            "timings": {
                "predicted_n": 50,
                "predicted_ms": 2000.0,
                "prompt_n": 300,
                "prompt_ms": 1500.0,
            },
            "usage": {},
        }
        metrics = bm.compute_metrics(resp, 4.0, backend="llama.cpp")
        self.assertEqual(metrics["eval_count"], 50)
        self.assertEqual(metrics["gen_seconds"], 2.0)
        self.assertEqual(metrics["gen_tokens_per_sec"], 25.0)
        self.assertEqual(metrics["prompt_eval_count"], 300)
        self.assertEqual(metrics["prompt_tokens_per_sec"], 200.0)


class TestExtractTexts(unittest.TestCase):
    def test_extract_texts_llamacpp_reasoning_content(self):
        resp = {
            "choices": [
                {
                    "message": {
                        "content": "B",
                        "reasoning_content": "why B",
                    }
                }
            ]
        }
        self.assertEqual(
            bm.extract_texts(resp, backend="llama.cpp", llama_api="chat"),
            ("B", "why B"),
        )

        resp_tags = {
            "choices": [
                {"message": {"content": "<think>why</think>B"}}
            ]
        }
        self.assertEqual(
            bm.extract_texts(resp_tags, backend="llama.cpp", llama_api="chat"),
            ("B", "why"),
        )


class TestVramParsing(unittest.TestCase):
    def test_extract_mb_pairs_nested(self):
        pairs = []
        obj = {
            "gpu0": {
                "VRAM Total Used Memory (B)": 1024 * 1024,
                "VRAM Total Memory (B)": 8192 * 1024 * 1024,
                "nested": {"vram_used_bytes": 512 * 1024},
            }
        }
        bm._extract_mb_pairs(obj, pairs)
        self.assertEqual(pairs[0], (1.0, 8192.0))
        self.assertIn((0.5, None), pairs)


class TestScoreboardDedup(unittest.TestCase):
    def test_deduplicate_entries_keeps_backends_separate(self):
        rows = [
            {"model": "qwen3.5:9b", "backend": "ollama", "think": False, "accuracy_pct": 70},
            {"model": "qwen3.5:9b", "backend": "llama.cpp", "think": False, "accuracy_pct": 65},
            {"model": "qwen3.5:9b", "backend": "ollama", "think": False, "accuracy_pct": 74},
        ]
        deduped = gp.deduplicate_entries(rows)
        self.assertEqual(len(deduped), 2)
        by_backend = {r["backend"]: r["accuracy_pct"] for r in deduped}
        self.assertEqual(by_backend, {"ollama": 74, "llama.cpp": 65})

    def test_head_to_head_pairs_selects_latest_six(self):
        def row(model, backend, think, acc):
            return {"model": model, "backend": backend, "think": think, "accuracy_pct": acc}

        rows = [
            row("bonsai-2:9b", "ollama", False, 62),
            row("gemma3:4b", "ollama", None, 50),  # superseded below
            row("gemma3:4b", "llama.cpp", None, 55),
            row("gemma3:4b", "ollama", None, 52),
            row("qwen3.5:9b", "ollama", False, 74),
            row("qwen3.5:9b", "llama.cpp", False, 73),  # superseded below
            row("qwen3.5:9b", "llama.cpp", False, 74),
            row("qwen3.5:9b", "ollama", True, 77),
            # qwen think=true llama.cpp missing -> pair excluded
        ]
        pairs = gp.head_to_head_pairs(rows)
        self.assertEqual(
            [(m, t) for m, t, _, _ in pairs],
            [("gemma3:4b", None), ("qwen3.5:9b", False)],
        )
        self.assertEqual(pairs[0][2]["accuracy_pct"], 52)  # latest ollama gemma
        self.assertEqual(pairs[1][3]["accuracy_pct"], 74)  # latest llama.cpp qwen OFF


class TestCompletedItemIds(unittest.TestCase):
    def _write_log(self, lines: list[str]) -> Path:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".jsonl", delete=False
        )
        with tmp:
            for line in lines:
                tmp.write(line + "\n")
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return Path(tmp.name)

    def test_completed_ids_ignores_truncated_last_line(self):
        path = self._write_log(
            [
                json.dumps({"id": "1", "correct": True}),
                json.dumps({"id": "2", "correct": False}),
                '{"id": "x", "cor',
            ]
        )
        self.assertEqual(bm.completed_item_ids(path), {"1", "2"})

    def test_completed_ids_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bm.completed_item_ids(Path(tmp) / "nope.jsonl"), set())

    def test_completed_ids_blank_lines(self):
        path = self._write_log(["", json.dumps({"id": "1"}), "  ", json.dumps({"id": "2"})])
        self.assertEqual(bm.completed_item_ids(path), {"1", "2"})


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture_payload(fn) -> dict:
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["url"] = req.full_url
        return _FakeResponse({"response": "A", "choices": [{"message": {"content": "A"}}]})

    with mock.patch.object(bm.urllib.request, "urlopen", fake_urlopen):
        fn()
    return captured["payload"]


class TestNumCtxAndMetadata(unittest.TestCase):
    def test_generate_ollama_includes_num_ctx(self):
        payload = _capture_payload(
            lambda: bm.generate(
                "http://localhost:11434", "qwen3.5:9b", "prompt",
                backend="ollama", num_ctx=8192,
            )
        )
        self.assertEqual(payload["options"]["num_ctx"], 8192)

        payload_none = _capture_payload(
            lambda: bm.generate(
                "http://localhost:11434", "qwen3.5:9b", "prompt",
                backend="ollama",
            )
        )
        self.assertNotIn("num_ctx", payload_none["options"])

    def test_generate_llamacpp_ignores_num_ctx(self):
        payload = _capture_payload(
            lambda: bm.generate(
                "http://localhost:8080", "qwen3.5:9b", "prompt",
                backend="llama.cpp", llama_api="chat", num_ctx=8192,
            )
        )
        self.assertNotIn("num_ctx", json.dumps(payload))

    def _save(self, directory: Path, stem: str, **extra):
        summary_path = directory / f"{stem}_summary.json"
        scoreboard_path = directory / f"{stem}_scoreboard.jsonl"
        bm.save_score_records(
            summary_path=summary_path,
            scoreboard_path=scoreboard_path,
            model="qwen3.5:9b",
            think=False,
            num_predict=64,
            accuracy_pct=50.0,
            correct_count=1,
            total_count=2,
            mean_tps=1.0,
            median_tps=1.0,
            mean_prompt_tps=2.0,
            median_prompt_tps=2.0,
            total_wall_seconds=3.0,
            peak_vram_mb=100.0,
            log_path=directory / "r.jsonl",
            vram_log_path=directory / "r_vram.jsonl",
            dataset_info={"dataset_path": "d", "dataset_sha256": "x", "item_count": 2},
            backend="ollama",
            **extra,
        )
        return json.loads(summary_path.read_text(encoding="utf-8"))

    def test_save_score_records_extends_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._save(
                directory, "with",
                backend_version="ollama 9.9.9",
                model_digest="sha256:abc",
                ctx_size=8192,
                gguf_sha256="deadbeef",
            )
            self.assertEqual(record["backend_version"], "ollama 9.9.9")
            self.assertEqual(record["model_digest"], "sha256:abc")
            self.assertEqual(record["ctx_size"], 8192)
            self.assertEqual(record["gguf_sha256"], "deadbeef")

            plain = self._save(directory, "plain")
            for key in ("backend_version", "model_digest", "ctx_size", "gguf_sha256"):
                self.assertNotIn(key, plain)


    def test_fetch_ollama_model_digest_falls_back_to_tags(self):
        # Ollama 0.40 /api/show omits "digest"; /api/tags carries it per model.
        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/api/tags"):
                return _FakeResponse(
                    {"models": [{"name": "gemma3:4b", "digest": "sha256:xyz"}]}
                )
            return _FakeResponse({"capabilities": []})  # /api/show without digest

        with mock.patch.object(bm.urllib.request, "urlopen", fake_urlopen):
            digest = bm.fetch_ollama_model_digest("http://localhost:11434", "gemma3:4b")
        self.assertEqual(digest, "sha256:xyz")


if __name__ == "__main__":
    unittest.main()
