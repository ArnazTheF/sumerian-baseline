#!/usr/bin/env python3
"""Полное дообучение с фиксированным val и проверкой признаков."""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import json
import os
import shutil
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
from sumbase.seq2seq import (
    build_text_model,
    generate_texts,
    load_trained,
    train_text,
    write_predictions,
)
from sumbase.text_features import fidelity_metrics, render
from sumbase.utils import read_jsonl, set_seed

CONFIG = "configs/mac/translation_full_features.yaml"


def metrics(predictions, rows, spec):
    return {
        **text_metrics(predictions, [r["tgt_original"] for r in rows]),
        **fidelity_metrics(predictions, rows, spec),
    }


def export_metrics(path, entries):
    keys = list(next(iter(entries.values())))
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model"] + keys)
        for name, values in entries.items():
            writer.writerow([name] + [values.get(key, "") for key in keys])


def worker(cfg):
    import torch
    from transformers import TrainerCallback

    root, human = REPO / cfg.paths.output_dir, REPO / cfg.paths.results_dir
    root.mkdir(parents=True, exist_ok=True)
    human.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "pid": os.getpid(),
        "phase": "checking_data",
        "method": "full_finetuning",
        "test_used": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(root / "status.json", state)
    try:
        assert torch.backends.mps.is_available()
        assert cfg.train.require_full_parameters and not cfg.train.get("lora")
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(cfg.train.mps_memory_fraction)
        set_seed(cfg.seed)
        source = REPO / cfg.paths.data_dir
        manifest = json.loads((source / "stats.json").read_text())
        assert manifest["test_not_loaded"] and not (source / "test.jsonl").exists()
        for name, digest in manifest["files"].items():
            assert checksum(source / f"{name}.jsonl") == digest
        assert checksum(Path(cfg.model.feature_spec)) == manifest["feature_spec_sha256"]
        train, valid = read_jsonl(source / "train.jsonl"), read_jsonl(source / "valid.jsonl")
        assert not any(overlap(train, valid).values())
        spec = json.loads(Path(cfg.model.feature_spec).read_text())
        comparison = None
        reference = cfg.control.get("comparison_run")
        if reference:
            reference = REPO / reference
            previous = json.loads((reference / "protocol.json").read_text())
            assert json.loads((reference / "status.json").read_text())["phase"] == "complete"
            assert previous["dataset_manifest_sha256"] == checksum(source / "stats.json")
            for field in ("model", "generation", "seed"):
                assert previous["config"][field] == cfg[field]
            ignore = {"balance_sampler", "balance_loss"}
            assert {k: v for k, v in previous["config"]["train"].items() if k not in ignore} == {
                k: v for k, v in cfg.train.items() if k not in ignore
            }
            comparison = json.loads((reference / "final_metrics.json").read_text())[
                "full_finetuning_all_features"
            ]
            cache = root / "feature_baseline_predictions.jsonl"
            if not cache.exists():
                shutil.copyfile(reference / cache.name, cache)
            save_json(
                root / "comparison_provenance.json",
                {
                    "reference_run": str(reference),
                    "reference_protocol_sha256": checksum(reference / "protocol.json"),
                    "reference_metrics_sha256": checksum(reference / "final_metrics.json"),
                    "baseline_predictions_sha256": checksum(cache),
                },
            )
        protocol = {
            "config": dict(cfg),
            "dataset_manifest_sha256": checksum(source / "stats.json"),
            "train": len(train),
            "valid": len(valid),
            "test_used": False,
            "selection": "maximum validation chrF; report native baseline gain; minimum +0.5 chrF",
            "ablations": "same trained checkpoint, validation only; not independent training experiments",
            "fidelity": "surface diagnostics against published references, not philological accuracy",
        }
        save_json(root / "protocol.json", protocol)
        with (human / "run_parameters.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["parameter", "value"])
            writer.writerows(
                [
                    ("model", cfg.model.name),
                    ("method", "full_finetuning"),
                    ("train_pairs", len(train)),
                    ("validation_pairs", len(valid)),
                    ("epochs", cfg.train.epochs),
                    ("learning_rate", cfg.train.lr),
                    ("batch_size", cfg.train.batch_size),
                    ("gradient_accumulation", cfg.train.grad_accum),
                    ("context_train_pairs", manifest["context_in_model_input"]["train"]),
                    ("test_used", False),
                ]
            )
        if cfg.train.get("balance_loss"):
            from sumbase.balanced_sampler import CollectionLossWeights, UniqueEpochSampler

            balance = CollectionLossWeights(train, **dict(cfg.train.balance_loss))
            for epoch in range(int(cfg.train.epochs)):
                sampler = UniqueEpochSampler(train, seed=cfg.seed)
                sampler.set_epoch(epoch)
                indices = list(sampler)
                assert len(indices) == len(set(indices)) == len(train)
            if reference:
                old_plan = json.loads((reference / "sampler_plan.json").read_text())
                assert old_plan["pool"] == balance.counts and old_plan["quota"] == balance.quotas
            with (human / "dataset_balance.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "collection",
                        "unique_pairs_per_epoch",
                        "max_occurrences_per_epoch",
                        "loss_weight",
                        "weighted_share_percent",
                    ]
                )
                for name, count in sorted(balance.counts.items()):
                    writer.writerow(
                        [
                            name,
                            count,
                            1,
                            balance.weights[name],
                            round(100 * balance.quotas[name] / len(train), 4),
                        ]
                    )
        cache_path = REPO / "legacy/technical_runs/new_data/mt/predictions.jsonl"
        native_cache = {
            r["id"]: r
            for r in read_jsonl(cache_path)
            if r.get("cohort") == "external" and r.get("status") == "ok"
        }
        assert all(
            (native_cache[r["id"]]["src"], native_cache[r["id"]]["tgt"])
            == (r["src_focus"], r["tgt_original"])
            for r in valid
        )
        native_predictions = [native_cache[r["id"]]["prediction"] for r in valid]
        entries = {"original_model_original_input": metrics(native_predictions, valid, spec)}
        if comparison:
            entries["previous_oversampling_run"] = comparison
        save_json(
            root / "native_baseline.json",
            {"cache_sha256": checksum(cache_path), "metrics": entries},
        )
        write_predictions(valid, native_predictions, human / "original_model_predictions.tsv")
        export_metrics(human / "validation_metrics.csv", entries)
        state.update(
            phase="feature_baseline",
            completed=0,
            total=len(valid),
            train_pairs=len(train),
            valid_pairs=len(valid),
            baseline_metrics=dict(entries),
        )
        save_json(root / "status.json", state)
        tok, model = build_text_model(cfg)
        predictions = {}
        path = root / "feature_baseline_predictions.jsonl"
        if path.exists():
            predictions = {r["id"]: r["prediction"] for r in read_jsonl(path)}
        assert set(predictions) <= {r["id"] for r in valid}
        for row in sorted(valid, key=lambda r: len(r["src"])):
            if row["id"] in predictions:
                continue
            value = generate_texts(
                model,
                tok,
                [row["src"]],
                prefix=cfg.model.prefix,
                batch_size=1,
                num_beams=cfg.generation.num_beams,
                max_new_tokens=cfg.generation.max_new_tokens,
                max_source_length=cfg.model.max_source_length,
                device="mps",
            )[0]
            predictions[row["id"]] = value
            with path.open("a") as stream:
                stream.write(
                    json.dumps({"id": row["id"], "prediction": value}, ensure_ascii=False) + "\n"
                )
            state.update(
                completed=len(predictions), updated_at=datetime.now(timezone.utc).isoformat()
            )
            save_json(root / "status.json", state)
            torch.mps.empty_cache()
        entries["original_weights_feature_input"] = metrics(
            [predictions[r["id"]] for r in valid], valid, spec
        )
        save_json(root / "baseline_metrics.json", entries)
        export_metrics(human / "validation_metrics.csv", entries)
        del model, tok, train, native_cache
        gc.collect()
        torch.mps.empty_cache()

        class ValidationExport(TrainerCallback):
            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                path = human / "validation_curve.csv"
                existed = path.exists()
                with path.open("a", newline="") as stream:
                    writer = csv.writer(stream)
                    if not existed:
                        writer.writerow(
                            [
                                "step",
                                "epoch",
                                "loss",
                                "BLEU",
                                "chrF",
                                "CER_percent",
                                "exact_match_percent",
                            ]
                        )
                    values = metrics or {}
                    writer.writerow(
                        [state.global_step, state.epoch]
                        + [
                            values.get("eval_" + key, "")
                            for key in ("loss", "bleu", "chrf", "cer", "exact_match")
                        ]
                    )

        state.update(phase="training", baseline_metrics=dict(entries))
        state.pop("completed", None)
        state.pop("total", None)
        save_json(root / "status.json", state)
        summary = train_text(
            cfg,
            run_test=False,
            extra_callbacks=[progress_callback(root, state), ValidationExport()],
        )
        best = Path(summary["best_checkpoint"])
        assert checksum(root / "model/model.safetensors") == checksum(best / "model.safetensors")
        step = int(best.name.rsplit("-", 1)[1])
        records = read_jsonl(root / f"validation_step_{step}.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in valid]
        assert all(
            (r["src"], r["tgt"]) == (v["src"], v["tgt_original"]) for r, v in zip(records, valid)
        )
        entries["full_finetuning_all_features"] = metrics(
            [r["prediction"] for r in records], valid, spec
        )
        write_predictions(
            valid, [r["prediction"] for r in records], human / "finetuned_predictions.tsv"
        )
        export_metrics(human / "validation_metrics.csv", entries)
        state.update(phase="validation_ablations", best_step=step)
        save_json(root / "status.json", state)
        gc.collect()
        torch.mps.empty_cache()
        tok, model = load_trained(root)
        variants = {
            "without_context": {"context": False},
            "without_name_hints": {"names": False},
            "without_number_markers": {"numbers": False},
            "without_determinative_markers": {"determinatives": False},
        }
        if not cfg.control.get("run_ablations", True):
            variants = {}
        for name, options in variants.items():
            sources = [
                render(row, tok, spec, cfg.model.max_source_length, cfg.model.prefix, **options)
                for row in valid
            ]
            values = generate_texts(
                model,
                tok,
                sources,
                prefix=cfg.model.prefix,
                batch_size=1,
                num_beams=cfg.generation.num_beams,
                max_new_tokens=cfg.generation.max_new_tokens,
                max_source_length=cfg.model.max_source_length,
                device="mps",
            )
            entries[name] = metrics(values, valid, spec)
            write_predictions(valid, values, human / f"{name}_predictions.tsv")
            export_metrics(human / "validation_metrics.csv", entries)
            torch.mps.empty_cache()
        gain = round(
            entries["full_finetuning_all_features"]["chrf"]
            - entries["original_model_original_input"]["chrf"],
            2,
        )
        save_json(root / "final_metrics.json", entries)
        state.update(
            phase="complete",
            metrics=entries,
            chrf_gain=gain,
            selected_model=(
                "full_finetuning_candidate"
                if gain >= cfg.control.minimum_chrf_gain
                else "original_model"
            ),
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        if comparison:
            state["chrf_gain_vs_previous"] = round(
                entries["full_finetuning_all_features"]["chrf"] - comparison["chrf"], 2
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
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    os.chdir(REPO)
    cfg = load_config(args.config)
    root = REPO / cfg.paths.output_dir
    if not args.launch:
        worker(cfg)
        return
    root.mkdir(parents=True, exist_ok=True)
    if (root / "status.json").exists():
        raise RuntimeError("Запуск уже существует: проверьте status.json")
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
    with (root / "training.log").open("x") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--config", args.config],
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
                "log": str(root / "training.log"),
            }
        )
    )


if __name__ == "__main__":
    main()
