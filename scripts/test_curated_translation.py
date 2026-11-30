#!/usr/bin/env python3
"""Сравнение исходной и дообученной моделей на замороженном test."""
import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main():
    import torch

    from sumbase.config import load_config
    from sumbase.metrics import extended_text_metrics
    from sumbase.seq2seq import build_text_model, generate_texts, load_trained, write_predictions
    from sumbase.utils import read_jsonl, set_seed, write_json

    os.chdir(REPO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/mac/translation_cuneiform_reviewed_balanced.yaml"
    )
    parser.add_argument("--baseline-run", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run = Path(cfg.paths.output_dir)
    status_path = run / "test_status.json"
    status = dict(pid=os.getpid(), phase="preparing")
    write_json(status, status_path)
    try:
        assert torch.backends.mps.is_available(), "Metal недоступен"
        assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(float(cfg.train.mps_memory_fraction))
        set_seed(cfg.seed)
        folder = Path("data/collection/ready/mt_test")
        expected = json.loads((folder / "stats.json").read_text())
        digest = hashlib.sha256((folder / "test.jsonl").read_bytes()).hexdigest()
        assert digest == expected["sha256"]
        rows = read_jsonl(folder / "test.jsonl")
        assert len(rows) == expected["size"] == len({r["id"] for r in rows})
        summary = json.loads((run / "train_summary.json").read_text())
        assert (run / "model").resolve() == Path(summary["best_checkpoint"]).resolve()
        results = {}
        for name in ("base", "finetuned"):
            if name == "base" and args.baseline_run:
                previous = args.baseline_run
                manifest = json.loads((previous / "test_base_protocol.json").read_text())
                assert manifest["test_sha256"] == digest and manifest["examples"] == len(rows)
                assert manifest["checkpoint"]["name"] == cfg.model.source_name
                assert (
                    manifest["batch_size"],
                    manifest["num_beams"],
                    manifest["max_new_tokens"],
                    manifest["source_truncations"],
                ) == (8, 1, 256, 0)
                with (previous / "test_base_predictions.tsv").open() as stream:
                    cached = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
                assert {r["id"] for r in cached} == {r["id"] for r in rows} and len(cached) == len(
                    rows
                )
                for suffix in ("protocol.json", "metrics.json", "predictions.tsv"):
                    shutil.copyfile(previous / f"test_base_{suffix}", run / f"test_base_{suffix}")
                results[name] = json.loads((run / "test_base_metrics.json").read_text())
                continue
            tok, model = build_text_model(cfg) if name == "base" else load_trained(run)
            lengths = [
                len(ids)
                for ids in tok([cfg.model.prefix + r["src"] for r in rows], truncation=False)[
                    "input_ids"
                ]
            ]
            # Полный тест без исключения длинных примеров.
            max_source = max(int(cfg.model.max_source_length), max(lengths))
            manifest = dict(
                test_sha256=digest,
                examples=len(rows),
                model=name,
                checkpoint=summary["best_checkpoint"] if name == "finetuned" else dict(cfg.model),
                batch_size=8,
                num_beams=1,
                max_new_tokens=256,
                max_source_length=max_source,
                source_truncations=0,
                device="mps",
            )
            write_json(manifest, run / f"test_{name}_protocol.json")
            predictions = []
            started = time.monotonic()
            order = sorted(range(len(rows)), key=lambda i: lengths[i])
            indexed = {}
            for start in range(0, len(order), 8):
                indexes = order[start : start + 8]
                batch_predictions = generate_texts(
                    model,
                    tok,
                    [rows[i]["src"] for i in indexes],
                    prefix=cfg.model.prefix,
                    batch_size=8,
                    num_beams=1,
                    max_new_tokens=256,
                    max_source_length=max_source,
                    device="mps",
                    generation_kwargs=dict(
                        use_cache=True,
                        length_penalty=1.0,
                        no_repeat_ngram_size=0,
                        cache_implementation="dynamic",
                    ),
                )
                indexed.update(zip(indexes, batch_predictions))
                status.update(
                    phase="evaluating",
                    model=name,
                    completed=len(indexed),
                    total=len(rows),
                    seconds=round(time.monotonic() - started, 1),
                )
                write_json(status, status_path)
            predictions = [indexed[i] for i in range(len(rows))]
            metrics = extended_text_metrics(
                predictions, [r.get("tgt_original", r["tgt"]) for r in rows]
            )
            metrics["seconds"] = round(time.monotonic() - started, 1)
            results[name] = metrics
            write_json(metrics, run / f"test_{name}_metrics.json")
            write_predictions(rows, predictions, run / f"test_{name}_predictions.tsv")
            del model, tok
            gc.collect()
            torch.mps.empty_cache()
        with (run / "test_comparison.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "base", "finetuned", "delta"])
            for key in results["base"]:
                if key not in {"seconds", "n"}:
                    a, b = results["base"][key], results["finetuned"][key]
                    writer.writerow([key, a, b, round(b - a, 4)])
        status.update(phase="complete", results=results)
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(status, status_path)


if __name__ == "__main__":
    main()
