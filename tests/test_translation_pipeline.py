import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_native_translation import partition_validation, source_fair_take
from run_translation_pipeline import choose_generation, choose_learning_rate, make_native_config


class TranslationPipelineTests(unittest.TestCase):
    def test_related_rows_stay_in_same_validation_partition(self):
        rows = [
            {
                "id": str(i),
                "src": "text " + str(i),
                "group_ids": ["g" + str(i)],
                "provenance": [{"document": "d" + str(i)}],
                "sources": ["a"],
            }
            for i in range(30)
        ]
        rows.append({**rows[0], "id": "alias", "src": "alias", "group_ids": ["g0", "g1"]})
        tune, confirm = partition_validation(rows)
        for partition in (tune, confirm):
            ids = {r["id"] for r in partition}
            self.assertEqual("0" in ids, "1" in ids)
            self.assertEqual("0" in ids, "alias" in ids)
        self.assertTrue(tune and confirm)
        self.assertEqual(len(tune) + len(confirm), len(rows))

    def test_source_selection_never_duplicates_small_collection(self):
        rows = [
            {"id": str(i), "sources": ["a" if i < 9 else "b"], "group_ids": [str(i)]}
            for i in range(10)
        ]
        selected = source_fair_take(rows, 7)
        self.assertEqual(len({r["id"] for r in selected}), 7)
        self.assertEqual(sum(r["sources"] == ["b"] for r in selected), 1)

    def test_native_configs_keep_balancing_and_remove_new_text_tokens(self):
        plan = {
            "balance_config": "configs/mac/translation_unique_balance.yaml",
            "native_data": "native",
            "pilot_steps": 500,
            "pilot_eval_steps": 250,
            "final_epochs": 2,
            "final_eval_steps": 1000,
        }
        pilot = make_native_config(plan, "pilot", 1e-6)
        final = make_native_config(plan, "final", 1e-6, pilot=False)
        for cfg in (pilot, final):
            self.assertNotIn("feature_spec", cfg.model)
            self.assertNotIn("balance_sampler", cfg.train)
            self.assertTrue(cfg.train.balance_loss)
            self.assertTrue(cfg.train.require_full_parameters)
        self.assertEqual(pilot.train.max_steps, 500)
        self.assertNotIn("max_steps", final.train)
        self.assertTrue(final.train.evaluate_at_end)

    def test_selection_uses_validation_metrics(self):
        candidates = [
            {"learning_rate": 1e-6, "chrf": 20.0, "bleu": 7.0},
            {"learning_rate": 5e-6, "chrf": 22.0, "bleu": 5.0},
        ]
        self.assertEqual(choose_learning_rate(candidates)["learning_rate"], 5e-6)
        generations = [
            {"name": "a", "mean_chrf": 22.0, "mean_bleu": 7.0, "max_new_tokens": 256},
            {"name": "b", "mean_chrf": 21.0, "mean_bleu": 9.0, "max_new_tokens": 128},
        ]
        self.assertEqual(choose_generation(generations)["name"], "a")


if __name__ == "__main__":
    unittest.main()
