import tempfile
import unittest
from pathlib import Path
from sentiment import normalize, parse_conll, filtered, models


class SentimentTests(unittest.TestCase):
    def test_normalization_preserves_negation(self):
        self.assertEqual(normalize("Yaar  ACHHA nahi! @someone https://example.com"), "yaar achha nahi! user url")

    def test_pretokenized_mention(self):
        self.assertEqual(normalize("@ someone _ else good film"), "user good film")

    def test_parse_labeled_and_final_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "toy.txt"
            path.write_text("meta\t1\tpositive\nmast\tHin\nfilm\tEng\n\nmeta\t2\tnegative\nbad\tEng\n", encoding="utf-8")
            self.assertEqual(parse_conll(path), [("1", "mast film", "positive"), ("2", "bad", "negative")])

    def test_heldout_duplicates_excluded(self):
        rows = [("1", "nice", "positive"), ("2", "nice", "positive"),
                ("3", "bad", "negative")]
        kept, seen = filtered(rows, {"bad"})
        self.assertEqual(kept, [rows[0]])
        self.assertEqual(seen, {"bad", "nice"})

    def test_small_model_predicts_valid_label(self):
        m = models()["character"]
        m.fit(["mast film", "mast film!", "bekar service", "bekar service!", "meeting kal", "meeting kal hai"],
              ["positive","positive","negative","negative","neutral","neutral"])
        self.assertIn(m.predict(["mast film"])[0], ["positive", "neutral", "negative"])


if __name__ == "__main__":
    unittest.main()
