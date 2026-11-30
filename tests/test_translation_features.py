import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from transformers import ByT5Tokenizer

from sumbase.balanced_sampler import BalancedCollectionSampler
from sumbase.config import Config
from sumbase.line_context import aligned_neighbors
from sumbase.seq2seq import build_text_model, load_trained, train_text
from sumbase.text_features import (
    decode_plain,
    encode_plain,
    encode_source,
    make_spec,
    quality_flags,
    render,
)
from sumbase.utils import set_seed, write_jsonl


class TranslationFeatureTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByT5Tokenizer()
        self.rows = [
            {
                "id": str(i),
                "src": "{d}en-lil2 2(disz) udu",
                "tgt": "Enlil: two sheep",
                "sources": ["a"],
            }
            for i in range(3)
        ]
        self.spec = make_spec(self.rows, self.tokenizer)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": self.spec["special_tokens"]}
        )

    def test_codec_roundtrip_and_literal_escape(self):
        spec = {
            **self.spec,
            "supported_ascii": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,!?-",
        }
        text = "Šulgi {d}Enlil — ½ [restored] ZZU000161ZZ"
        encoded = encode_plain(text, spec)
        self.assertEqual(decode_plain(encoded), text)
        self.assertEqual(
            self.tokenizer.decode(self.tokenizer(encoded)["input_ids"], skip_special_tokens=True),
            encoded,
        )
        self.assertEqual(decode_plain("ZZUFFFFFFZZ"), "ZZUFFFFFFZZ")

    def test_indices_and_phonetic_complements_are_not_relabelled(self):
        result = encode_source("{d}en-lil2 e2 2(disz) udu {+a}", self.spec)
        self.assertIn("<det:d>en-lil2 e2 <NUM>2(disz)</NUM>", result)
        self.assertNotIn("<det:+a>", result)
        self.assertIn("{+a}", result)
        self.assertEqual(self.spec["lexicon"], {"enlil": "Enlil"})

    def test_context_requires_alignment_language_and_same_surface(self):
        lines = [
            {"id": "1", "text": "a", "language": "sux", "surface": "o"},
            {"id": "2", "text": "b", "language": "sux", "surface": "o"},
            {"id": "3", "text": "c", "language": "akk", "surface": "o"},
        ]
        self.assertEqual(aligned_neighbors(lines, ["2"], "b"), {"context_previous": "a"})
        self.assertEqual(aligned_neighbors(lines, [], "b"), {})
        self.assertEqual(aligned_neighbors(lines, ["1", "3"], "a c"), {})
        self.assertEqual(aligned_neighbors(lines, ["2"], "wrong"), {})
        lines[0]["surface"] = "r"
        self.assertEqual(aligned_neighbors(lines, ["2"], "b"), {})

    def test_quality_separates_transliterated_formula_and_restoration(self):
        self.assertIn(
            "transliterated_incantation_not_english",
            quality_flags({"src": "EN2 x", "tgt": "[Incantation: ara tu’e muntum]"}),
        )
        self.assertIn(
            "mostly_restored_target_without_input",
            quality_flags({"src": "x-e", "tgt": "[The complete lost sentence in English]"}),
        )
        self.assertEqual(quality_flags({"src": "2(disz) udu", "tgt": "two sheep"}), [])

    def test_sampler_rotation_covers_pool_and_caps_repetition(self):
        rows = [{"id": str(i), "sources": ["large" if i < 90 else "small"]} for i in range(100)]
        sampler = BalancedCollectionSampler(rows)
        first = list(sampler)
        self.assertEqual(len(first), 100)
        self.assertEqual(sum(i < 90 for i in first), 60)
        self.assertLessEqual(max(Counter(first).values()), 12)
        sampler.set_epoch(1)
        second = list(sampler)
        self.assertEqual(len(set(first + second)), 100)
        self.assertNotEqual(first, second)
        with self.assertRaises(ValueError):
            BalancedCollectionSampler(rows, max_collection_fraction=0.4)

    def test_full_training_saves_base_weights_and_raw_references(self):
        import torch

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"SUMBASE_DEVICE": "cpu"}),
        ):
            root = Path(directory)
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(self.spec))
            rows = [
                {
                    **r,
                    "src_focus": r["src"],
                    "tgt_original": "Šulgi: two sheep",
                    "src": render(r, self.tokenizer, self.spec),
                    "tgt": encode_plain("Šulgi: two sheep", self.spec),
                }
                for r in self.rows
            ]
            write_jsonl(rows, root / "train.jsonl")
            write_jsonl(rows[:1], root / "valid.jsonl")
            cfg = Config(
                task="mt",
                run_name="tiny",
                seed=42,
                paths=Config(
                    data_dir=str(root),
                    output_dir=str(root / "run"),
                    weights_dir=str(root / "weights"),
                ),
                model=Config(
                    name="byt5-tiny-random",
                    feature_spec=str(spec_path),
                    prefix="",
                    max_source_length=128,
                    max_target_length=128,
                ),
                train=Config(
                    epochs=1,
                    max_steps=2,
                    batch_size=1,
                    lr=0.001,
                    optim="adafactor",
                    precision="fp32",
                    eval_strategy="steps",
                    eval_steps=3,
                    evaluate_at_end=True,
                    logging_steps=1,
                    num_workers=0,
                    report_to="none",
                    disable_tqdm=True,
                    require_full_parameters=True,
                    balance_loss={"max_collection_fraction": 1.0},
                    pad_to_multiple_of=8,
                    gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                    raw_validation_references=True,
                    save_validation_predictions=True,
                    match_generation_to_baseline=True,
                ),
                generation=Config(batch_size=1, num_beams=1, train_eval_beams=1, max_new_tokens=4),
            )
            torch.set_num_threads(1)
            set_seed(42)
            _, initial = build_text_model(cfg)
            before = initial.get_input_embeddings().weight.detach().clone()
            del initial
            summary = train_text(cfg, run_test=False)
            _, trained = load_trained(root / "run")
            self.assertFalse(torch.equal(before, trained.get_input_embeddings().weight))
            self.assertEqual(summary["parameters"]["total"], summary["parameters"]["trainable"])
            records = [
                json.loads(line)
                for line in (root / "run/validation_step_2.jsonl").read_text().splitlines()
            ]
            self.assertEqual(records[0]["tgt"], "Šulgi: two sheep")
            self.assertTrue((root / "run/model/model.safetensors").exists())
            self.assertFalse((root / "run/model/adapter_model.safetensors").exists())
            audit = [
                json.loads(line)
                for line in (root / "run/sampling_audit.jsonl").read_text().splitlines()
            ]
            self.assertTrue(audit)
            self.assertTrue(
                all(row["planned_examples"] == row["unique_indices"] == 3 for row in audit)
            )


if __name__ == "__main__":
    unittest.main()
