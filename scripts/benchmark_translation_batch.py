#!/usr/bin/env python3
"""Проверка памяти и скорости на длинных и случайных примерах."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import torch
from transformers import Adafactor, DataCollatorForSeq2Seq

from sumbase.balanced_sampler import UniqueEpochSampler
from sumbase.config import load_config
from sumbase.seq2seq import build_text_model, encode_rows
from sumbase.utils import read_jsonl, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=[4, 8], required=True)
    parser.add_argument("--config", default="configs/mac/translation_small_balanced.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO / "legacy/training/batch_benchmark")
    parser.add_argument("--steps", type=int, default=9)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Нужно минимум два шага")
    cfg = load_config(args.config)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    report = {
        "batch_size": args.batch,
        "gradient_accumulation": 16 // args.batch,
        "effective_batch": 16,
        "status": "running",
        "test_used": False,
    }
    path = root / f"batch_{args.batch}.json"

    def save():
        path.write_text(json.dumps(report, indent=2))

    save()
    try:
        assert torch.backends.mps.is_available()
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(cfg.train.mps_memory_fraction)
        set_seed(cfg.seed)
        tok, model = build_text_model(cfg)
        assert all(p.requires_grad for p in model.parameters())
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.to("mps").train()
        optimizer = Adafactor(
            model.parameters(),
            lr=float(cfg.train.lr),
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
            weight_decay=cfg.train.weight_decay,
        )
        rows = read_jsonl(Path(cfg.paths.data_dir) / "train.jsonl")
        dataset, stats = encode_rows(rows, tok, cfg, drop_long=True)
        assert stats["kept"] == len(rows) and not stats["dropped_long"]
        collator = DataCollatorForSeq2Seq(
            tok, model=model, pad_to_multiple_of=cfg.train.get("pad_to_multiple_of", 64)
        )
        worst = sorted(
            range(len(dataset)),
            key=lambda i: len(dataset[i]["input_ids"]) * len(dataset[i]["labels"]),
            reverse=True,
        )
        longest_source = max(range(len(dataset)), key=lambda i: len(dataset[i]["input_ids"]))
        longest_target = max(range(len(dataset)), key=lambda i: len(dataset[i]["labels"]))
        worst = list(dict.fromkeys([longest_source, longest_target, *worst]))
        order = list(UniqueEpochSampler(rows, seed=cfg.seed))
        timings, memory = [], []
        for step in range(args.steps):
            indices = worst[:16] if step == 0 else order[(step - 1) * 16 : step * 16]
            started = time.monotonic()
            for start in range(0, 16, args.batch):
                batch = {
                    key: value.to("mps")
                    for key, value in collator(
                        [dataset[i] for i in indices[start : start + args.batch]]
                    ).items()
                }
                loss = model(**batch).loss
                assert torch.isfinite(loss)
                (loss / (16 // args.batch)).backward()
                memory.append(torch.mps.driver_allocated_memory() / 2**30)
                del loss, batch
                torch.mps.empty_cache()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            assert torch.isfinite(norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.mps.synchronize()
            if step:
                timings.append(time.monotonic() - started)
            report.update(completed_steps=step + 1, max_observed_driver_gib=max(memory))
            save()
        report.update(
            training_status="passed",
            examples_per_second=16 / statistics.median(timings),
            median_optimizer_step_seconds=statistics.median(timings),
            training_pool=len(rows),
        )
        save()
        model.eval()
        valid = read_jsonl(Path(cfg.paths.data_dir) / "valid.jsonl")
        evaluation_batch = int(cfg.generation.get("batch_size", 4))
        for members in (
            sorted(valid, key=lambda r: len(r["src"]), reverse=True)[:evaluation_batch],
            sorted(valid, key=lambda r: len(r["src"]))[:evaluation_batch],
        ):
            batch = tok(
                [cfg.model.prefix + r["src"] for r in members], return_tensors="pt", padding=True
            ).to("mps")
            with torch.inference_mode():
                options = {
                    key: cfg.generation[key]
                    for key in (
                        "cache_implementation",
                        "disable_compile",
                        "length_penalty",
                        "no_repeat_ngram_size",
                    )
                    if key in cfg.generation
                }
                prediction = model.generate(
                    **batch,
                    num_beams=int(cfg.generation.get("train_eval_beams", cfg.generation.num_beams)),
                    max_new_tokens=int(cfg.generation.max_new_tokens),
                    use_cache=True,
                    **options,
                )
            assert prediction.shape[0] == len(members)
            memory.append(torch.mps.driver_allocated_memory() / 2**30)
            del prediction, batch
            if hasattr(model, "_cache"):
                del model._cache
            torch.mps.empty_cache()
        report.update(
            status="passed",
            validation_batch_size=evaluation_batch,
            validation_status="passed",
            max_observed_driver_gib=max(memory),
        )
        save()
        print(json.dumps(report), flush=True)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
