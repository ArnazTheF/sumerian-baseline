import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from sumbase.balanced_sampler import CollectionLossWeights, UniqueEpochSampler
from sumbase.weighted_loss import LossWeightCollator, weighted_sequence_loss


class UniqueBalanceTests(unittest.TestCase):
    def test_each_epoch_is_a_full_permutation(self):
        rows = [{"id": str(i), "sources": ["large" if i < 90 else "small"]} for i in range(100)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            sampler = UniqueEpochSampler(rows, audit_path=path)
            first = list(sampler)
            sampler.set_epoch(1)
            second = list(sampler)
            self.assertEqual(sorted(first), list(range(100)))
            self.assertEqual(sorted(second), list(range(100)))
            self.assertNotEqual(first, second)
            audit = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["epoch"] for r in audit], [0, 1])
            self.assertTrue(
                all(r["unique_indices"] == 100 and r["max_occurrences"] == 1 for r in audit)
            )
        with self.assertRaises(ValueError):
            UniqueEpochSampler([{"id": "same"}, {"id": "same"}])

    def test_loss_weights_preserve_collection_mass_without_duplicates(self):
        rows = [{"id": str(i), "sources": ["large" if i < 90 else "small"]} for i in range(100)]
        balance = CollectionLossWeights(rows)
        self.assertEqual(balance.quotas, {"large": 60, "small": 40})
        self.assertAlmostEqual(sum(balance.for_row(r) for r in rows), len(rows))
        losses = [2 if r["sources"][0] == "large" else 7 for r in rows]
        actual = sum(balance.for_row(r) * loss for r, loss in zip(rows, losses)) / len(rows)
        self.assertAlmostEqual(actual, 0.6 * 2 + 0.4 * 7)

    def test_length_grouping_still_visits_every_example_once(self):
        rows = [{"id": str(i), "src_bytes": i + 10, "tgt_bytes": i * 2 + 20} for i in range(37)]
        sampler = UniqueEpochSampler(rows, length_grouping=True, batch_size=8)
        first = list(sampler)
        sampler.set_epoch(1)
        self.assertEqual(sorted(first), list(range(37)))
        self.assertEqual(sorted(sampler), list(range(37)))
        self.assertNotEqual(first, list(sampler))

    def test_weight_does_not_cancel_with_batch_size_one(self):
        labels = torch.tensor([[0, -100]])
        initial = torch.zeros((1, 2, 2), requires_grad=True)
        plain = weighted_sequence_loss(initial, labels, torch.tensor([1.0]))
        plain.backward()
        gradient = initial.grad.clone()
        initial.grad = None
        weighted = weighted_sequence_loss(initial, labels, torch.tensor([3.0]))
        weighted.backward()
        self.assertAlmostEqual(weighted.item(), 3 * math.log(2), places=6)
        self.assertTrue(torch.allclose(initial.grad, 3 * gradient))
        self.assertTrue(torch.equal(initial.grad[:, 1], torch.zeros_like(initial.grad[:, 1])))

    def test_weights_are_training_only_and_not_passed_to_model(self):
        def collate(features):
            self.assertTrue(all("loss_weight" not in row for row in features))
            return {"labels": torch.tensor([r["labels"] for r in features])}

        collator = LossWeightCollator(collate)
        self.assertNotIn("loss_weights", collator([{"labels": [0]}]))
        self.assertEqual(
            collator([{"labels": [0], "loss_weight": 2.0}])["loss_weights"].tolist(), [2.0]
        )
        with self.assertRaises(ValueError):
            collator([{"labels": [0]}, {"labels": [0], "loss_weight": 2.0}])


if __name__ == "__main__":
    unittest.main()
