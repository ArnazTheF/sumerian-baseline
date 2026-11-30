"""Маскирование, нормировка и градиенты R-Drop."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from sumbase.weighted_loss import regularized_sequence_loss


class RegularizedLossTests(unittest.TestCase):
    def test_sequences_have_equal_weight(self):
        logits = torch.tensor([[[3.0, 0.0], [3.0, 0.0]], [[0.0, 3.0], [9.0, -9.0]]])
        labels = torch.tensor([[0, 0], [0, -100]])
        expected = 0.5 * (
            F.cross_entropy(logits[0], labels[0]) + F.cross_entropy(logits[1, :1], labels[1, :1])
        )
        torch.testing.assert_close(regularized_sequence_loss(logits, labels), expected)

    def test_equal_predictions_have_zero_penalty(self):
        logits = torch.tensor([[[2.0, -1.0], [-2.0, 1.0]]])
        labels = torch.tensor([[0, 1]])
        plain = regularized_sequence_loss(logits, labels, label_smoothing=0.05)
        penalized = regularized_sequence_loss(
            logits, labels, label_smoothing=0.05, second_logits=logits, rdrop_alpha=2.0
        )
        torch.testing.assert_close(plain, penalized)

    def test_padding_is_ignored_and_both_passes_receive_gradients(self):
        left = torch.tensor([[[2.0, -1.0], [-5.0, 5.0]]], requires_grad=True)
        right = torch.tensor([[[-1.0, 2.0], [5.0, -5.0]]], requires_grad=True)
        labels = torch.tensor([[0, -100]])
        value = regularized_sequence_loss(left, labels, second_logits=right, rdrop_alpha=0.5)
        swapped = regularized_sequence_loss(right, labels, second_logits=left, rdrop_alpha=0.5)
        shortened = regularized_sequence_loss(
            left[:, :1], labels[:, :1], second_logits=right[:, :1], rdrop_alpha=0.5
        )
        torch.testing.assert_close(value, swapped)
        torch.testing.assert_close(value, shortened)
        self.assertGreater(
            value.item(), regularized_sequence_loss(left, labels, second_logits=right).item()
        )
        value.backward()
        for tensor in (left, right):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad[:, :1].abs().sum().item(), 0.0)
            self.assertEqual(tensor.grad[:, 1:].abs().sum().item(), 0.0)

    def test_training_keeps_parent_if_validation_does_not_improve(self):
        import yaml

        from sumbase.checkpoint_selection import DIRECTIONS
        from sumbase.config import load_config
        from sumbase.seq2seq import build_text_model, train_text

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"SUMBASE_DEVICE": "cpu"}),
        ):
            root = Path(directory).resolve()
            for split in ("train", "valid"):
                (root / f"{split}.jsonl").write_text(
                    json.dumps({"id": split, "src": "word", "tgt": "word"}) + "\n"
                )
            cfg = dict(
                task="mt",
                run_name="rdrop_check",
                seed=42,
                paths=dict(
                    data_dir=str(root),
                    output_dir=str(root / "run"),
                    weights_dir=str(root / "weights"),
                ),
                model=dict(name="byt5-tiny-random", max_source_length=16, max_target_length=16),
                train=dict(
                    epochs=2,
                    batch_size=1,
                    lr=0.001,
                    optim="adafactor",
                    eval_strategy="epoch",
                    num_workers=0,
                    report_to="none",
                    disable_tqdm=True,
                    early_stopping_patience=0,
                    gradient_checkpointing=True,
                    gradient_checkpointing_kwargs=dict(use_reentrant=False),
                    loss=dict(name="sequence_rdrop", rdrop_alpha=0.5),
                    label_smoothing=0.05,
                    evaluate_before_training=True,
                    select_against_initial=True,
                ),
                generation=dict(batch_size=1, num_beams=1, max_new_tokens=2),
            )
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            tok, model = build_text_model(load_config(path))
            model.save_pretrained(root / "parent")
            tok.save_pretrained(root / "parent")
            cfg["model"]["name"] = str(root / "parent")
            path.write_text(yaml.safe_dump(cfg))
            metrics = [
                {
                    k: score if direction > 0 else 100.0 - score
                    for k, direction in DIRECTIONS.items()
                    if k != "loss"
                }
                for score in (10.0, 9.0, 8.0)
            ]
            with (
                patch("sumbase.seq2seq.extended_text_metrics", side_effect=metrics),
                patch(
                    "sumbase.weighted_loss.regularized_sequence_loss",
                    wraps=regularized_sequence_loss,
                ) as loss,
            ):
                result = train_text(load_config(path), run_test=False)
            self.assertEqual(sum(call.args[4] is not None for call in loss.call_args_list), 2)
            self.assertEqual(result["optimizer_steps_completed"], 2)
            self.assertEqual(result["best_metrics"]["chrf"], 10.0)
            self.assertEqual(Path(result["best_checkpoint"]), root / "parent")
            self.assertEqual((root / "run/model").resolve(), root / "parent")
            self.assertEqual(list((root / "weights").rglob("*.safetensors")), [])


if __name__ == "__main__":
    unittest.main()
