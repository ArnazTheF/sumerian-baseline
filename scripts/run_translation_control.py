#!/usr/bin/env python3
"""Ограниченный пилот LoRA с исходной моделью как контрольной точкой."""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from train_translation_mac import progress_callback, save_json

from sumbase.config import load_config
from sumbase.corpus.acquire import checksum
from sumbase.corpus.holdout import overlap
from sumbase.metrics import text_metrics
from sumbase.seq2seq import build_text_model, train_text, write_predictions
from sumbase.utils import read_jsonl, set_seed


def worker(cfg):
    import torch

    root = REPO / cfg.paths.output_dir
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "pid": os.getpid(),
        "phase": "checking_data",
        "test_used": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(root / "status.json", state)
    try:
        assert torch.backends.mps.is_available()
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(cfg.train.mps_memory_fraction)
        set_seed(cfg.seed)
        source = REPO / cfg.paths.data_dir
        manifest = json.loads((source / "stats.json").read_text())
        assert manifest["test_not_loaded"] and not (source / "test.jsonl").exists()
        for name, digest in manifest["files"].items():
            assert checksum(source / f"{name}.jsonl") == digest
        train, valid = read_jsonl(source / "train.jsonl"), read_jsonl(source / "valid.jsonl")
        assert not any(overlap(train, valid).values())
        protocol = {
            "config": dict(cfg),
            "dataset_manifest_sha256": checksum(source / "stats.json"),
            "train": len(train),
            "valid": len(valid),
            "maximum_steps": cfg.train.max_steps,
            "test_used": False,
            "decision": "LoRA only if validation chrF gain >= 0.5",
        }
        previous = root / "protocol.json"
        if previous.exists():
            assert json.loads(previous.read_text()) == protocol
        save_json(previous, protocol)
        state.update(phase="base_validation", completed=0, total=len(valid))
        save_json(root / "status.json", state)
        tok, model = build_text_model(cfg)
        model.to("mps").eval()
        checkpoint = root / "base_validation_predictions.jsonl"
        cache = {r["id"]: r for r in read_jsonl(checkpoint)} if checkpoint.exists() else {}
        assert set(cache) <= {r["id"] for r in valid}
        batch = ids = None
        with checkpoint.open("a") as stream, torch.inference_mode():
            for row in sorted(valid, key=lambda r: len(r["src"])):
                if row["id"] not in cache:
                    batch = tok(
                        [cfg.model.prefix + row["src"]],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    ).to("mps")
                    assert batch.input_ids.shape[1] <= cfg.model.max_source_length
                    ids = model.generate(
                        **batch,
                        num_beams=cfg.generation.num_beams,
                        max_new_tokens=cfg.generation.max_new_tokens,
                    )
                    item = {
                        "id": row["id"],
                        "src": row["src"],
                        "tgt": row["tgt"],
                        "prediction": tok.batch_decode(ids, skip_special_tokens=True)[0],
                    }
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                    stream.flush()
                    cache[row["id"]] = item
                    if len(cache) % 8 == 0:
                        torch.mps.empty_cache()
                        state.update(
                            completed=len(cache), updated_at=datetime.now(timezone.utc).isoformat()
                        )
                        save_json(root / "status.json", state)
                        print(json.dumps(state), flush=True)
                assert (cache[row["id"]]["src"], cache[row["id"]]["tgt"]) == (
                    row["src"],
                    row["tgt"],
                )
        base = text_metrics(
            [cache[r["id"]]["prediction"] for r in valid], [r["tgt"] for r in valid]
        )
        save_json(root / "base_validation_metrics.json", base)
        human = REPO / cfg.paths.results_dir
        write_predictions(
            valid,
            [cache[r["id"]]["prediction"] for r in valid],
            human / "base_validation_predictions.tsv",
        )
        state.update(phase="training", baseline_validation=base)
        save_json(root / "status.json", state)
        print("BASE_VALIDATION", json.dumps(base), flush=True)
        del model, tok, batch, ids
        gc.collect()
        torch.mps.empty_cache()
        summary = train_text(cfg, run_test=False, extra_callbacks=[progress_callback(root, state)])
        best = Path(summary["best_checkpoint"])
        step = int(best.name.rsplit("-", 1)[1])
        records = read_jsonl(root / f"validation_step_{step}.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in valid]
        assert all(r["tgt"] == v["tgt"] and r["src"] == v["src"] for r, v in zip(records, valid))
        fine = text_metrics([r["prediction"] for r in records], [r["tgt"] for r in valid])
        assert fine["chrf"] == summary["best_metrics"]["chrf"]
        assert checksum(root / "model/adapter_model.safetensors") == checksum(
            best / "adapter_model.safetensors"
        )
        save_json(root / "finetuned_validation_metrics.json", fine)
        write_predictions(
            valid,
            [r["prediction"] for r in records],
            human / "finetuned_validation_predictions.tsv",
        )
        with (human / "validation_comparison.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "base_model", "LoRA", "delta"])
            for key in ("n", "bleu", "chrf", "cer", "exact_match"):
                writer.writerow([key, base[key], fine[key], round(fine[key] - base[key], 2)])
        gain = round(fine["chrf"] - base["chrf"], 2)
        state.update(
            phase="complete",
            baseline_validation=base,
            finetuned_validation=fine,
            best_step=step,
            chrf_gain=gain,
            selected_model=(
                "LoRA_candidate" if gain >= cfg.control.minimum_chrf_gain else "base_model"
            ),
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        state.pop("estimated_training_seconds_remaining", None)
        save_json(root / "status.json", state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
    except BaseException as error:
        state.update(phase="failed", error=f"{type(error).__name__}: {error}")
        save_json(root / "status.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    cfg = load_config("configs/mac/translation_balanced_control.yaml")
    root = REPO / cfg.paths.output_dir
    if args.launch:
        root.mkdir(parents=True, exist_ok=True)
        if (root / "status.json").exists():
            raise RuntimeError("Пилот уже запускался; проверьте status.json")
        env = os.environ.copy()
        env.update(
            SUMBASE_DEVICE="mps",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
            PYTORCH_MPS_FAST_MATH="0",
            PYTORCH_MPS_PREFER_METAL="1",
            PYTORCH_ENABLE_MPS_FALLBACK="0",
        )
        with (root / "control.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve())],
                env=env,
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        keep_awake = subprocess.Popen(
            ["/usr/bin/caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        print(
            json.dumps(
                {
                    "pid": process.pid,
                    "caffeinate_pid": keep_awake.pid,
                    "log": str(root / "control.log"),
                }
            )
        )
    else:
        worker(cfg)


if __name__ == "__main__":
    main()
