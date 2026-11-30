#!/usr/bin/env python3
"""Проверка длинной генерации и смены кэша на Metal."""
import argparse
import gc
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch
from train_translation_mac import save_json
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    StoppingCriteria,
)

from sumbase.config import load_config
from sumbase.seq2seq import build_text_model, encode_rows
from sumbase.utils import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--beams", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    beams = args.beams or int(cfg.generation.get("train_eval_beams", cfg.generation.num_beams))
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": "loading",
        "batch_size": args.batch,
        "num_beams": beams,
        "cache": "static",
        "test_used": False,
    }

    def save():
        save_json(root / "status.json", report)

    save()
    try:
        assert torch.backends.mps.is_available()
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(cfg.train.mps_memory_fraction)
        tok, model = build_text_model(cfg)
        model.to("mps").eval()
        rows = read_jsonl(Path(cfg.paths.data_dir) / "valid.jsonl")
        sources = sorted(rows, key=lambda r: len(r["src"].encode()), reverse=True)
        targets = sorted(rows, key=lambda r: len(r["tgt"].encode()), reverse=True)
        longest = list({r["id"]: r for pair in zip(sources, targets) for r in pair}.values())[
            : args.batch
        ]
        shortest = sorted(rows, key=lambda r: len(r["src"].encode()))[: args.batch]
        short_inputs = tok(
            [cfg.model.prefix + r["src"] for r in shortest], padding=True, return_tensors="pt"
        ).to("mps")
        options = {
            "num_beams": beams,
            "max_new_tokens": 32,
            "min_new_tokens": 32,
            "disable_compile": True,
            "length_penalty": cfg.generation.length_penalty,
        }
        with torch.inference_mode():
            dynamic = model.generate(**short_inputs, **options)
            static = model.generate(**short_inputs, **options, cache_implementation="static")
        assert torch.equal(dynamic, static), "Результаты двух реализаций кэша различаются"
        del dynamic, static, short_inputs, model._cache
        gc.collect()
        torch.mps.empty_cache()
        report.update(phase="long_generation", short_outputs_equal=True, generated_bytes=0)
        save()
        started = time.monotonic()

        class Progress(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                length = input_ids.shape[-1] - 1
                if length % 32 == 0:
                    report.update(
                        generated_bytes=length,
                        seconds=round(time.monotonic() - started, 1),
                        metal_gib=round(torch.mps.driver_allocated_memory() / 2**30, 2),
                    )
                    save()
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        class ProbeTrainer(Seq2SeqTrainer):
            def prediction_step(self, *args, **kwargs):
                result = super().prediction_step(*args, **kwargs)
                if hasattr(self.model, "_cache"):
                    del self.model._cache
                torch.mps.empty_cache()
                return result

        training_args = Seq2SeqTrainingArguments(
            output_dir=str(root),
            per_device_eval_batch_size=args.batch,
            predict_with_generate=True,
            eval_accumulation_steps=1,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            report_to="none",
            disable_tqdm=True,
        )
        trainer = ProbeTrainer(
            model=model,
            args=training_args,
            processing_class=tok,
            data_collator=DataCollatorForSeq2Seq(tok, model=model, pad_to_multiple_of=8),
        )
        dataset, stats = encode_rows(longest, tok, cfg, drop_long=False)
        assert stats["truncated"] == 0
        prediction = trainer.predict(
            dataset,
            num_beams=beams,
            max_new_tokens=cfg.generation.max_new_tokens,
            min_new_tokens=cfg.generation.max_new_tokens,
            cache_implementation="static",
            disable_compile=True,
            stopping_criteria=[Progress()],
        )
        assert prediction.predictions.shape == (len(longest), cfg.generation.max_new_tokens + 1)
        assert torch.isfinite(torch.tensor(prediction.metrics["test_loss"]))
        assert not hasattr(model, "_cache")
        short_dataset, _ = encode_rows(shortest, tok, cfg, drop_long=False)
        trainer.predict(
            short_dataset,
            num_beams=beams,
            max_new_tokens=32,
            cache_implementation="static",
            disable_compile=True,
        )
        report.update(
            phase="complete",
            generated_bytes=cfg.generation.max_new_tokens,
            long_generation_seconds=prediction.metrics["test_runtime"],
            teacher_forced_loss=prediction.metrics["test_loss"],
            cache_released=True,
        )
        save()
    except BaseException as error:
        report.update(phase="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
