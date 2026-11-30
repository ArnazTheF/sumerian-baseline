import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_translation_pipeline import train_worker

from sumbase.corpus.acquire import checksum
from sumbase.utils import write_jsonl


class EpochRecordingTests(unittest.TestCase):
    def test_epoch_metrics_survive_without_epoch_weight_copies(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"SUMBASE_DEVICE": "cpu"}),
        ):
            root = Path(directory)
            for split, count in (("train", 16), ("valid", 2), ("confirm", 1)):
                write_jsonl(
                    [
                        {
                            "id": split + str(i),
                            "src": split + str(i),
                            "tgt": "word",
                            "group_ids": [split + str(i)],
                            "sources": ["fixture"],
                            "provenance": [],
                        }
                        for i in range(count)
                    ],
                    root / f"{split}.jsonl",
                )
            (root / "stats.json").write_text(
                json.dumps(
                    {
                        "test_not_loaded": True,
                        "sizes": {"train": 16, "valid": 2, "confirm": 1},
                        "files": {
                            name: checksum(root / f"{name}.jsonl")
                            for name in ("train", "valid", "confirm")
                        },
                    }
                )
            )
            cfg = {
                "task": "mt",
                "run_name": "epoch_recording",
                "seed": 42,
                "paths": {
                    "data_dir": str(root),
                    "output_dir": str(root / "training"),
                    "weights_dir": str(root / "weights/train"),
                    "results_dir": str(root / "results"),
                },
                "model": {
                    "name": "byt5-tiny-random",
                    "prefix": "",
                    "max_source_length": 64,
                    "max_target_length": 64,
                },
                "train": {
                    "epochs": 2,
                    "batch_size": 8,
                    "grad_accum": 2,
                    "lr": 0.001,
                    "optim": "adafactor",
                    "precision": "fp32",
                    "eval_strategy": "epoch",
                    "logging_strategy": "epoch",
                    "num_workers": 0,
                    "report_to": "none",
                    "disable_tqdm": True,
                    "require_full_parameters": True,
                    "unique_sampling": True,
                    "save_total_limit": 3,
                    "raw_validation_references": True,
                    "save_validation_predictions": True,
                    "match_generation_to_baseline": True,
                    "save_before_evaluation": True,
                    "eval_accumulation_steps": 1,
                },
                "generation": {
                    "batch_size": 2,
                    "num_beams": 1,
                    "train_eval_beams": 1,
                    "max_new_tokens": 2,
                    "min_new_tokens": 2,
                    "cache_implementation": "static",
                    "disable_compile": True,
                },
                "control": {"record_epoch_results": True},
            }
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            train_worker(path)
            with (root / "results/epoch_metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["epoch"] for r in rows], ["1", "2"])
            self.assertEqual([r["checkpoint_saved"] for r in rows], ["True", "False"])
            self.assertTrue(
                all(float(r["train_loss"]) > 0 and float(r["val_loss"]) > 0 for r in rows)
            )
            self.assertTrue((Path(rows[0]["checkpoint"]) / "model.safetensors").exists())
            self.assertFalse(Path(rows[1]["checkpoint"]).exists())
            self.assertEqual(
                len(list((root / "weights/train/checkpoints").glob("checkpoint-*"))), 1
            )
            self.assertTrue((root / "training/model").is_symlink())
            self.assertEqual(len(list((root / "training").rglob("model.safetensors"))), 0)
            self.assertEqual(len(list((root / "weights").rglob("model.safetensors"))), 1)
            old = root / "training"
            checkpoint = root / "weights/train/checkpoints/checkpoint-1"
            state = json.loads((checkpoint / "trainer_state.json").read_text())
            best_step = int(Path(state["best_model_checkpoint"]).name.split("-")[-1])
            resumed = root / "resumed"
            resumed.mkdir()
            shutil.copyfile(
                old / f"validation_step_{best_step}.jsonl",
                resumed / f"validation_step_{best_step}.jsonl",
            )
            cfg["paths"].update(
                output_dir=str(resumed),
                results_dir=str(root / "resumed_results"),
                weights_dir=str(root / "weights/resumed"),
            )
            cfg["train"].update(epochs=3, resume_from_checkpoint=str(checkpoint))
            path.write_text(yaml.safe_dump(cfg))
            train_worker(path)
            with (root / "resumed_results/epoch_metrics.csv").open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual([r["epoch"] for r in records], ["2", "3"])
            summary = json.loads((resumed / "train_summary.json").read_text())
            self.assertEqual(summary["optimizer_steps_completed"], 2)
            self.assertAlmostEqual(
                summary["train_loss"], sum(float(r["train_loss"]) for r in records) / 2, places=3
            )

    def test_validation_failure_does_not_save_unmeasured_weights(self):
        from transformers import Seq2SeqTrainer

        from sumbase.config import load_config
        from sumbase.seq2seq import train_text

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"SUMBASE_DEVICE": "cpu"}),
        ):
            root = Path(directory)
            for split in ("train", "valid"):
                write_jsonl([{"id": split, "src": "word", "tgt": "word"}], root / f"{split}.jsonl")
            cfg = {
                "task": "mt",
                "run_name": "validation_failure",
                "seed": 42,
                "paths": {
                    "data_dir": str(root),
                    "output_dir": str(root / "training"),
                    "weights_dir": str(root / "weights"),
                },
                "model": {
                    "name": "byt5-tiny-random",
                    "max_source_length": 16,
                    "max_target_length": 16,
                },
                "train": {
                    "epochs": 1,
                    "batch_size": 1,
                    "lr": 0.001,
                    "optim": "adafactor",
                    "eval_strategy": "epoch",
                    "save_before_evaluation": True,
                    "eval_accumulation_steps": 1,
                    "num_workers": 0,
                    "report_to": "none",
                    "disable_tqdm": True,
                },
                "generation": {"batch_size": 1, "num_beams": 1, "max_new_tokens": 2},
            }
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            with patch.object(
                Seq2SeqTrainer, "evaluate", side_effect=RuntimeError("validation failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "validation failed"):
                    train_text(load_config(path), run_test=False)
            self.assertEqual(list(root.rglob("*.safetensors")), [])
            self.assertEqual(list(root.rglob("optimizer.pt")), [])
            timed = load_config(path)
            timed.train["max_validation_seconds"] = 1e-9
            with self.assertRaisesRegex(TimeoutError, "Валидация превысила"):
                train_text(timed, run_test=False)
            self.assertEqual(list(root.rglob("*.safetensors")), [])

    def test_only_strict_improvement_replaces_checkpoint(self):
        from transformers import TrainerCallback

        from sumbase.config import load_config
        from sumbase.seq2seq import train_text

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"SUMBASE_DEVICE": "cpu"}),
        ):
            root = Path(directory)
            for split in ("train", "valid"):
                write_jsonl([{"id": split, "src": "word", "tgt": "word"}], root / f"{split}.jsonl")
            cfg = {
                "task": "mt",
                "run_name": "best_only",
                "seed": 42,
                "paths": {
                    "data_dir": str(root),
                    "output_dir": str(root / "training"),
                    "weights_dir": str(root / "weights"),
                },
                "model": {
                    "name": "byt5-tiny-random",
                    "max_source_length": 16,
                    "max_target_length": 16,
                },
                "train": {
                    "epochs": 6,
                    "batch_size": 1,
                    "lr": 0.001,
                    "optim": "adafactor",
                    "eval_strategy": "epoch",
                    "metric_for_best": "chrf",
                    "num_workers": 0,
                    "report_to": "none",
                    "disable_tqdm": True,
                    "save_total_limit": 1,
                    "early_stopping_patience": 2,
                },
                "generation": {"batch_size": 1, "num_beams": 1, "max_new_tokens": 2},
            }
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            saved_steps = []

            class Saves(TrainerCallback):
                def on_save(self, args, state, control, **kwargs):
                    saved_steps.append(state.global_step)
                    self_outer.assertEqual(
                        len(list((root / "weights/checkpoints").glob("checkpoint-*"))), 1
                    )

            self_outer = self
            from sumbase.checkpoint_selection import DIRECTIONS

            metrics = [
                {
                    key: score if direction > 0 else 100.0 - score
                    for key, direction in DIRECTIONS.items()
                    if key != "loss"
                }
                for score in (1.0, 3.0, 2.0, 3.0)
            ]
            with patch("sumbase.seq2seq.extended_text_metrics", side_effect=metrics):
                summary = train_text(load_config(path), run_test=False, extra_callbacks=[Saves()])
            self.assertEqual(saved_steps, [1, 2])
            self.assertEqual(summary["optimizer_steps_completed"], 4)
            self.assertEqual(summary["best_metrics"]["chrf"], 3.0)
            self.assertEqual(summary["best_metric"], 2.0)
            self.assertEqual(Path(summary["best_checkpoint"]).name, "checkpoint-2")
            self.assertEqual(
                (root / "training/model").resolve(), Path(summary["best_checkpoint"]).resolve()
            )
            self.assertEqual(len(list((root / "training").rglob("model.safetensors"))), 0)
            self.assertEqual(len(list((root / "weights").rglob("model.safetensors"))), 1)
            self.assertEqual(
                json.loads((Path(summary["best_checkpoint"]) / "trainer_state.json").read_text())[
                    "global_step"
                ],
                2,
            )


if __name__ == "__main__":
    unittest.main()
