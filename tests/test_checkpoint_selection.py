import unittest

from sumbase.checkpoint_selection import DIRECTIONS, MajoritySelection


class MajoritySelectionTests(unittest.TestCase):
    def setUp(self):
        self.metrics = {"eval_" + key: 50.0 for key in DIRECTIONS}
        self.selection = MajoritySelection()
        self.assertTrue(self.selection.consider(self.metrics)["accepted"])

    def changed(self, winners):
        result = dict(self.metrics)
        for key in winners:
            result["eval_" + key] += DIRECTIONS[key]
        return result

    def test_chrf_alone_cannot_replace_weights(self):
        decision = self.selection.consider(self.changed(["chrf"]))
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["wins"], 1)

    def test_six_votes_are_required_and_ties_do_not_vote(self):
        keys = list(DIRECTIONS)
        self.assertFalse(self.selection.consider(self.changed(keys[:5]))["accepted"])
        self.assertTrue(self.selection.consider(self.changed(keys[:6]))["accepted"])

    def test_f_metrics_can_win_despite_chrf_regression(self):
        winners = [
            "bleu",
            "token_precision_micro",
            "token_recall_micro",
            "token_f1_macro_types",
            "token_f1_macro_examples",
            "aligned_token_accuracy",
        ]
        candidate = self.changed(winners)
        candidate["eval_chrf"] -= 5
        decision = self.selection.consider(candidate)
        self.assertTrue(decision["accepted"])
        self.assertIn("chrf", decision["regressed"])
        self.assertEqual(decision["wins"], 6)

    def test_loss_cer_and_wer_improve_downward(self):
        winners = ["loss", "cer", "wer", "bleu", "chrf", "token_f1_macro_types"]
        self.assertTrue(self.selection.consider(self.changed(winners))["accepted"])

    def test_accuracy_alias_and_roc_auc_do_not_add_votes(self):
        candidate = {
            **self.metrics,
            "eval_accuracy": 100.0,
            "eval_roc_auc": 1.0,
            "eval_token_f1_micro": 100.0,
        }
        decision = self.selection.consider(candidate)
        self.assertEqual(decision["wins"], 0)
        self.assertEqual(decision["required"], 6)
        self.assertFalse(decision["accepted"])

    def test_state_restores_comparison_and_patience(self):
        self.selection.consider(self.metrics)
        restored = MajoritySelection(self.selection.state())
        self.assertEqual(restored.bad_rounds, 1)
        self.assertFalse(restored.consider(self.metrics)["accepted"])
        self.assertEqual(restored.bad_rounds, 2)
        self.assertEqual(restored.version, 1)

    def test_missing_or_nonfinite_metrics_are_rejected(self):
        candidate = dict(self.metrics)
        candidate.pop("eval_wer")
        with self.assertRaises(KeyError):
            self.selection.consider(candidate)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.selection.consider({**self.metrics, "eval_loss": value})


if __name__ == "__main__":
    unittest.main()
