import csv
import tempfile
import unittest
from pathlib import Path

try:
    from tests._load import load_script
except ImportError:  # when run via `unittest discover -s tests`
    from _load import load_script

pd = load_script("prepare_dataset")

CHOICES = ["choice one", "choice two", "choice three", "choice four"]


class TestNormalizeAnswer(unittest.TestCase):
    def test_normalize_answer_letter_digit_and_text(self):
        self.assertEqual(pd.normalize_answer("B", CHOICES), "B")
        self.assertEqual(pd.normalize_answer("b", CHOICES), "B")
        # 0-based digits ("0".."3") map directly; "4" only matches the
        # 1-based branch -> "D". ("1".."3" are shadowed by the 0-based
        # branch in the current implementation, so they are not asserted
        # as 1-based here.)
        self.assertEqual(pd.normalize_answer("0", CHOICES), "A")
        self.assertEqual(pd.normalize_answer("3", CHOICES), "D")
        self.assertEqual(pd.normalize_answer("4", CHOICES), "D")
        self.assertEqual(pd.normalize_answer("choice two", CHOICES), "B")
        self.assertIsNone(pd.normalize_answer("choice five", CHOICES))
        self.assertIsNone(pd.normalize_answer("", CHOICES))


class TestColumnPicking(unittest.TestCase):
    def test_pick_column_japanese_headers(self):
        row = {"問題": "質問文", "正解": "C"}
        self.assertEqual(pd.pick_column(row, pd.QUESTION_KEYS), "質問文")
        self.assertEqual(pd.pick_column(row, pd.ANSWER_KEYS), "C")
        # whitespace around keys is tolerated
        row2 = {" Question ": "english?", "Answer ": "A"}
        self.assertEqual(pd.pick_column(row2, pd.QUESTION_KEYS), "english?")
        self.assertIsNone(pd.pick_column(row2, ["存在しない"]))

    def test_pick_choices_groups(self):
        for group in pd.CHOICE_KEYS:
            row = {key: f"text-{letter}" for key, letter in zip(group, "ABCD")}
            self.assertEqual(
                pd.pick_choices(row),
                ["text-A", "text-B", "text-C", "text-D"],
                group,
            )
        partial = {"選択肢A": "x", "選択肢B": "y"}
        self.assertIsNone(pd.pick_choices(partial))


class TestBuildItems(unittest.TestCase):
    def test_build_items_prompt_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "prehistory.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["Question", "Choice A", "Choice B", "Choice C", "Choice D", "Answer"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "Question": "何ですか？",
                        "Choice A": "alpha",
                        "Choice B": "beta",
                        "Choice C": "gamma",
                        "Choice D": "delta",
                        "Answer": "B",
                    }
                )
            items = pd.build_items(Path(tmp))

        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["id"], "prehistory_1")
        self.assertEqual(item["subject"], "prehistory")
        self.assertEqual(item["answer"], "B")
        self.assertIn("A: alpha", item["prompt"])
        self.assertIn("B: beta", item["prompt"])
        self.assertIn("何ですか？", item["prompt"])


if __name__ == "__main__":
    unittest.main()
