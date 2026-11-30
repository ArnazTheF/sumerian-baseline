import unittest

from sumbase.metrics import extended_text_metrics, translation_diagnostics


class TranslationMetricTests(unittest.TestCase):
    def test_exact_match_and_identical_word_scores(self):
        values = extended_text_metrics(["Two sheep."], ["Two sheep."])
        self.assertEqual(values["accuracy"], values["exact_match"])
        for key in (
            "accuracy",
            "token_precision_micro",
            "token_recall_micro",
            "token_f1_micro",
            "token_f1_macro_types",
            "token_f1_macro_examples",
            "aligned_token_accuracy",
        ):
            self.assertEqual(values[key], 100.0)
        self.assertEqual(values["wer"], 0.0)

    def test_insertions_penalize_precision_alignment_and_wer(self):
        values = translation_diagnostics(["a x b c"], ["a b c"])
        self.assertEqual(values["accuracy"], 0.0)
        self.assertEqual(values["token_precision_micro"], 75.0)
        self.assertEqual(values["token_recall_micro"], 100.0)
        self.assertEqual(values["token_f1_micro"], 85.71)
        self.assertEqual(values["token_f1_macro_types"], 75.0)
        self.assertEqual(values["aligned_token_accuracy"], 75.0)
        self.assertEqual(values["wer"], 33.33)

    def test_repeated_words_are_not_deduplicated(self):
        values = translation_diagnostics(["a a a"], ["a a"])
        self.assertEqual(values["token_precision_micro"], 66.67)
        self.assertEqual(values["token_recall_micro"], 100.0)
        self.assertEqual(values["token_f1_micro"], 80.0)
        self.assertEqual(values["wer"], 50.0)

    def test_order_and_case_definitions_are_explicit(self):
        values = translation_diagnostics(["b a"], ["a b"])
        self.assertEqual(values["token_f1_micro"], 100.0)
        self.assertLess(values["aligned_token_accuracy"], 100.0)
        self.assertEqual(translation_diagnostics(["Enlil"], ["enlil"])["token_f1_micro"], 0.0)

    def test_macro_examples_differs_from_micro_on_unequal_lengths(self):
        values = translation_diagnostics(["a b c d", "z"], ["a b c d", "x"])
        self.assertEqual(values["token_f1_micro"], 80.0)
        self.assertEqual(values["token_f1_macro_examples"], 50.0)

    def test_frequent_words_do_not_dominate_macro_types(self):
        values = translation_diagnostics(["common " * 1000 + "wrong"], ["common " * 1000 + "rare"])
        self.assertEqual(values["token_f1_micro"], 99.9)
        self.assertEqual(values["token_f1_macro_types"], 33.33)

    def test_empty_predictions_and_mismatched_row_counts(self):
        values = translation_diagnostics([""], ["one sheep"])
        self.assertEqual(values["token_f1_micro"], 0.0)
        self.assertEqual(values["aligned_token_accuracy"], 0.0)
        self.assertEqual(values["wer"], 100.0)
        self.assertEqual(translation_diagnostics([""], [""])["token_f1_micro"], 100.0)
        self.assertEqual(translation_diagnostics([], [])["accuracy"], 0.0)
        with self.assertRaises(ValueError):
            translation_diagnostics(["one"], [])
