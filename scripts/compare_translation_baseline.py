#!/usr/bin/env python3
"""Проверка исходной модели на зафиксированном тесте LoRA."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sumbase.config import load_config
from sumbase.metrics import text_metrics
from sumbase.seq2seq import build_text_model, write_predictions
from sumbase.utils import read_jsonl, set_seed


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    import torch

    cfg = load_config(REPO / "configs/mac/translation_source_holdout.yaml")
    run = REPO / cfg.paths.output_dir
    output = run / "base_model_evaluation"
    output.mkdir(exist_ok=True)
    status = {"phase": "loading", "pid": os.getpid(), "device": "mps"}
    save(output / "status.json", status)
    try:
        assert torch.backends.mps.is_available(), "Metal недоступен"
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(float(cfg.train.mps_memory_fraction))
        set_seed(cfg.seed)
        protocol = json.loads((run / "data_protocol.json").read_text())
        frozen = REPO / cfg.data.source_dir / "test.jsonl"
        assert hashlib.sha256(frozen.read_bytes()).hexdigest() == protocol["source_sha256"]["test"]
        test_path = run / "prepared/test.jsonl"
        rows = read_jsonl(test_path)
        fine = json.loads((run / "metrics_test.json").read_text())
        assert len(rows) == fine["n"] == 375
        with (run / "predictions_test.tsv").open(encoding="utf-8") as stream:
            previous = {
                row["id"]: row
                for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            }
        assert set(previous) == {row["id"] for row in rows}

        def escaped(value):
            text = value.replace("\t", " ").replace("\n", " \\n ")
            return "".join(char for char in text if char.isprintable() or char == " ")

        assert all(
            previous[row["id"]]["source"] == escaped(row["src"])
            and previous[row["id"]]["reference"] == escaped(row["tgt"])
            for row in rows
        )
        tok, model = build_text_model(cfg)
        from transformers import AutoTokenizer

        fine_tok = AutoTokenizer.from_pretrained(run / "model", local_files_only=True)
        assert tok.get_vocab() == fine_tok.get_vocab()
        assert tok.special_tokens_map == fine_tok.special_tokens_map
        model.to("mps").eval()
        manifest = {
            "operation": "inference_only_no_training",
            "model": dict(cfg.model),
            "generation": dict(cfg.generation),
            "test_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
            "examples": len(rows),
            "device": "mps",
        }
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text()) == manifest
        save(manifest_path, manifest)
        checkpoint = output / "predictions.jsonl"
        cached = {r["id"]: r for r in read_jsonl(checkpoint)} if checkpoint.exists() else {}
        assert set(cached) <= {r["id"] for r in rows}
        start = time.monotonic()
        with checkpoint.open("a", encoding="utf-8") as stream, torch.inference_mode():
            for row in sorted(rows, key=lambda r: len(r["src"])):
                if row["id"] not in cached:
                    batch = tok(
                        [cfg.model.prefix + row["src"]],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    ).to("mps")
                    assert batch.input_ids.shape[1] <= cfg.model.max_source_length
                    generated = model.generate(
                        **batch,
                        num_beams=cfg.generation.num_beams,
                        max_new_tokens=cfg.generation.max_new_tokens,
                    )
                    prediction = tok.batch_decode(generated, skip_special_tokens=True)[0]
                    record = {
                        "id": row["id"],
                        "src": row["src"],
                        "tgt": row["tgt"],
                        "prediction": prediction,
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    cached[row["id"]] = record
                assert (cached[row["id"]]["src"], cached[row["id"]]["tgt"]) == (
                    row["src"],
                    row["tgt"],
                )
                done = len(cached)
                if done % 10 == 0 or done == 1 or done == len(rows):
                    status.update(
                        phase="evaluating",
                        completed=done,
                        total=len(rows),
                        elapsed_seconds=round(time.monotonic() - start, 1),
                        mps_driver_gb=round(torch.mps.driver_allocated_memory() / 2**30, 2),
                        updated_at=datetime.now(timezone.utc).isoformat(),
                    )
                    save(output / "status.json", status)
                    print(json.dumps(status), flush=True)
        predictions = [cached[row["id"]]["prediction"] for row in rows]
        metrics = text_metrics(predictions, [row["tgt"] for row in rows])
        save(output / "metrics.json", metrics)
        human = REPO / cfg.paths.results_dir
        write_predictions(rows, predictions, human / "base_model_predictions.tsv")
        with (human / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "base_model", "LoRA", "delta_LoRA_minus_base"])
            for key in ("n", "bleu", "chrf", "cer", "exact_match"):
                writer.writerow([key, metrics[key], fine[key], round(fine[key] - metrics[key], 2)])
        status.update(
            phase="complete",
            metrics=metrics,
            finetuned_metrics=fine,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        save(output / "status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
    except BaseException as error:
        status.update(phase="failed", error=f"{type(error).__name__}: {error}")
        save(output / "status.json", status)
        raise


if __name__ == "__main__":
    os.chdir(REPO)
    main()
