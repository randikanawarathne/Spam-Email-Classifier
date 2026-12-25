import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import evaluate
from src.predict import predict_message
from src.preprocess import preprocess
from src.train import load_dataset, load_model, split


class ClassifierTest(unittest.TestCase):
    def test_preprocess_keeps_spam_signals_as_tokens(self):
        self.assertEqual(
            preprocess("WIN £500! Call 0800123 or visit http://x.co"),
            "win moneytoken numbertoken call numbertoken or visit urltoken",
        )

    def test_no_message_is_in_both_sets(self):
        X_train, X_test, _, _ = split(load_dataset())
        self.assertFalse(set(X_train) & set(X_test))

    def test_saved_model_beats_minimum_quality_on_held_out_data(self):
        result = evaluate(load_model())
        self.assertGreater(result["precision"], 0.90)
        self.assertGreater(result["recall"], 0.85)

    def test_predicts_label_and_probability(self):
        model = load_model()
        label, probability = predict_message(model, "FREE entry! Win a £1000 prize, call 08001234567 now")
        self.assertEqual(label, "spam")
        self.assertTrue(0.5 <= probability <= 1)
        self.assertEqual(predict_message(model, "Are we still meeting for lunch tomorrow?")[0], "ham")


if __name__ == "__main__":
    unittest.main()
