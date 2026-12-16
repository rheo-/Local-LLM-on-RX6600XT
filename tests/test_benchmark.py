import unittest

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


if __name__ == "__main__":
    unittest.main()
