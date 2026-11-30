#!/usr/bin/env python3
"""Фоновое дообучение перевода на Metal с сохранением состояния."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prepare_data(cfg, tokenizer):
    from sumbase.utils import read_jsonl, write_jsonl

    source = Path(cfg.data.source_dir)
    destination = Path(cfg.paths.data_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows = {name: read_jsonl(source / f"{name}.jsonl") for name in ("train", "valid", "test")}
    protocol = {
        "source_sha256": {
            name: hashlib.sha256((source / f"{name}.jsonl").read_bytes()).hexdigest()
            for name in rows
        },
        "model": dict(cfg.model),
        "splits": {},
    }
    source_manifest = source / "stats.json"
    if source_manifest.exists():
        manifest = json.loads(source_manifest.read_text())
        if manifest.get("frozen_test") and protocol["source_sha256"] != manifest["files"]:
            raise ValueError("Нарушена целостность зафиксированных выборок")
    previous = Path(cfg.paths.output_dir) / "data_protocol.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["source_sha256"] != protocol["source_sha256"] or old["model"] != protocol["model"]:
            raise ValueError("Изменились данные или модель; нужен отдельный каталог запуска")
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        for key in ("id", "src", "src_hash", "group_ids"):

            def values(name):
                return {
                    item
                    for row in rows[name]
                    for item in (row.get(key, []) if key == "group_ids" else [row.get(key)])
                    if item
                }

            if values(left) & values(right):
                raise ValueError(f"Пересечение {left}/{right}: {key}")
    for name, members in rows.items():
        source_ids = tokenizer(
            [cfg.model.prefix + row["src"] for row in members], truncation=False, verbose=False
        )["input_ids"]
        target_ids = tokenizer(
            text_target=[row["tgt"] for row in members], truncation=False, verbose=False
        )["input_ids"]
        kept, skipped = [], []
        for row, src, tgt in zip(members, source_ids, target_ids):
            reason = None
            if name != "test" and row["tgt"].strip().lower() in {"", "xxx", "..."}:
                reason = "placeholder_target"
            elif len(src) > cfg.model.max_source_length:
                reason = f"input_exceeds_{cfg.model.max_source_length}_tokens"
            elif name != "test" and len(tgt) > cfg.model.max_target_length:
                reason = f"target_exceeds_{cfg.model.max_target_length}_tokens"
            if reason:
                skipped.append({"id": row["id"], "reason": reason})
            else:
                kept.append(row)
        if name == "valid":
            kept.sort(
                key=lambda row: hashlib.sha256(("valid:42:" + row["id"]).encode()).hexdigest()
            )
        write_jsonl(kept, destination / f"{name}.jsonl")
        write_jsonl(skipped, destination / f"{name}_skipped.jsonl")
        protocol["splits"][name] = {
            "source": len(members),
            "kept": len(kept),
            "skipped": len(skipped),
        }
    protocol["validation_during_training"] = min(
        cfg.train.max_valid_during_train, protocol["splits"]["valid"]["kept"]
    )
    save_json(previous, protocol)
    return protocol


def progress_callback(run_dir, status):
    import psutil
    import torch
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        def __init__(self):
            self.started = time.monotonic()
            self.first_step = None
            self.validation_batches = 0
            self.validation_started = None
            self.validation_seconds = 0.0

        def update(self, state, phase="training", **extra):
            elapsed = time.monotonic() - self.started
            status.update(
                phase=phase,
                step=state.global_step,
                total_steps=state.max_steps,
                epoch=state.epoch,
                elapsed_seconds=round(elapsed, 1),
                rss_gb=round(psutil.Process().memory_info().rss / 2**30, 2),
                mps_driver_gb=(
                    round(torch.mps.driver_allocated_memory() / 2**30, 2)
                    if torch.backends.mps.is_available()
                    else None
                ),
                updated_at=datetime.now(timezone.utc).isoformat(),
                **extra,
            )
            if "resume_global_step" in status:
                status["additional_steps_completed"] = max(
                    0, state.global_step - status["resume_global_step"]
                )
                status["additional_steps_total"] = max(
                    0, state.max_steps - status["resume_global_step"]
                )
            if self.first_step is not None and state.global_step > self.first_step[0]:
                ongoing = (
                    time.monotonic() - self.validation_started if self.validation_started else 0.0
                )
                training_seconds = (
                    time.monotonic() - self.first_step[1] - self.validation_seconds - ongoing
                )
                step_time = max(0.0, training_seconds) / (state.global_step - self.first_step[0])
                status["estimated_training_seconds_remaining"] = round(
                    step_time * (state.max_steps - state.global_step)
                )
            save_json(run_dir / "status.json", status)

        def on_train_begin(self, args, state, control, **kwargs):
            self.update(state)

        def on_step_end(self, args, state, control, **kwargs):
            if self.first_step is None:
                self.first_step = (state.global_step, time.monotonic())
            if state.global_step == 1 or state.global_step % 10 == 0:
                self.update(state)
            if (run_dir / "STOP").exists():
                control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            metrics = {
                key: float(value)
                for key, value in (logs or {}).items()
                if isinstance(value, (int, float)) or hasattr(value, "item")
            }
            if any(not math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(f"Неконечная метрика: {metrics}")
            self.update(state, last_metrics=metrics)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if self.validation_started:
                self.validation_seconds += time.monotonic() - self.validation_started
            self.validation_started = None
            self.update(state, phase="validation_complete", validation=metrics)
            self.validation_batches = 0

        def on_epoch_end(self, args, state, control, **kwargs):
            if control.should_evaluate:
                self.validation_started = time.monotonic()

        def on_prediction_step(self, args, state, control, **kwargs):
            self.validation_batches += 1
            dataloader = kwargs.get("eval_dataloader")
            total = len(dataloader) if dataloader is not None else None
            seconds = time.monotonic() - self.validation_started if self.validation_started else 0.0
            remaining = (
                seconds * (total - self.validation_batches) / self.validation_batches
                if total
                else None
            )
            self.update(
                state,
                phase="validating",
                validation_batches_completed=self.validation_batches,
                validation_batches_total=total,
                validation_elapsed_seconds=round(seconds, 1),
                estimated_validation_seconds_remaining=(
                    round(remaining) if remaining is not None else None
                ),
            )

        def on_save(self, args, state, control, **kwargs):
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            selection_path = checkpoint / "selection_state.json"
            if selection_path.exists():
                from sumbase.checkpoint_selection import RULE_NAME

                selection = json.loads(selection_path.read_text())
                self.update(
                    state,
                    checkpoint=str(checkpoint),
                    best_metrics=selection["best"],
                    selected_version=selection["version"],
                    selection_rule=RULE_NAME,
                )
            else:
                self.update(
                    state,
                    checkpoint=str(checkpoint),
                    best_validation_metric=state.best_metric,
                    best_metric_name=args.metric_for_best_model,
                )

    return Progress()


def export_results(run_dir, metrics, output_dir=None):
    output = REPO / (output_dir or "runs/finetuned_translation")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["model", "n", "BLEU", "chrF", "CER_percent", "exact_match_percent"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "model": "praeclarum/cuneiform + LoRA",
                "n": metrics["n"],
                "BLEU": metrics["bleu"],
                "chrF": metrics["chrf"],
                "CER_percent": metrics["cer"],
                "exact_match_percent": metrics["exact_match"],
            }
        )
    shutil.copyfile(run_dir / "predictions_test.tsv", output / "translation_predictions.tsv")


def worker(cfg, resume):
    import gc

    import torch
    from transformers import AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint

    from sumbase.seq2seq import evaluate_text, train_text

    run_dir = Path(cfg.paths.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = (run_dir / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_dir / "train_summary.json").exists():
        raise RuntimeError("Обучение уже завершено; используйте другой каталог")
    status = {
        "pid": os.getpid(),
        "phase": "preparing",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": cfg.model.name,
        "revision": cfg.model.revision,
        "device": "mps",
        "method": "LoRA" if cfg.train.get("lora") else "full_finetuning",
    }
    save_json(run_dir / "status.json", status)
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal недоступен; запустите вне песочницы")
        torch.set_num_threads(4)
        torch.mps.set_per_process_memory_fraction(float(cfg.train.mps_memory_fraction))
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.name, revision=cfg.model.revision, local_files_only=True
        )
        protocol = prepare_data(cfg, tokenizer)
        status["data"] = protocol["splits"]
        status["validation_during_training"] = protocol["validation_during_training"]
        save_json(run_dir / "status.json", status)
        print(json.dumps(protocol, ensure_ascii=False), flush=True)
        if resume:
            from sumbase.model_storage import training_weights

            checkpoint = get_last_checkpoint(str(training_weights(cfg) / "checkpoints"))
            if not checkpoint:
                raise RuntimeError("Нет чекпоинта для возобновления")
            cfg.train["resume_from_checkpoint"] = checkpoint
        summary = train_text(
            cfg, run_test=False, extra_callbacks=[progress_callback(run_dir, status)]
        )
        if (run_dir / "STOP").exists():
            status.update(phase="stopped", summary=summary)
        else:
            gc.collect()
            torch.mps.empty_cache()
            status.update(phase="evaluating_test", summary=summary)
            save_json(run_dir / "status.json", status)
            metrics = evaluate_text(cfg, run_dir, split="test")
            export_results(run_dir, metrics, cfg.paths.get("results_dir"))
            status.update(phase="complete", test_metrics=metrics)
        status.pop("estimated_training_seconds_remaining", None)
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        status["updated_at"] = status["finished_at"]
        save_json(run_dir / "status.json", status)
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        save_json(run_dir / "status.json", status)
        raise


def launch(config_path, cfg, resume):
    run_dir = Path(cfg.paths.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "train_summary.json").exists():
        raise RuntimeError("Обучение уже завершено; используйте другой каталог")
    status_path = run_dir / "status.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        if previous.get("phase") not in {"failed", "stopped", "complete"}:
            try:
                os.kill(previous["pid"], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f"Процесс {previous['pid']} уже запущен")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(REPO / "src"),
        SUMBASE_DEVICE="mps",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        PYTORCH_MPS_FAST_MATH="0",
        PYTORCH_MPS_PREFER_METAL="1",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        OMP_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
    )
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(config_path)]
    if resume:
        command.append("--resume")
    logs = run_dir / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / ("train_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".log")
    with log_path.open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    caffeinate = subprocess.Popen(
        ["/usr/bin/caffeinate", "-i", "-w", str(process.pid)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    latest = run_dir / "train.log"
    if latest.is_symlink():
        latest.unlink()
    elif latest.exists():
        latest.rename(logs / f"previous_{time.time_ns()}.log")
    latest.symlink_to(log_path.relative_to(run_dir))
    result = {
        "pid": process.pid,
        "caffeinate_pid": caffeinate.pid,
        "run_dir": str(run_dir),
        "log": str(log_path),
    }
    save_json(run_dir / "launch.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    from sumbase.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/mac/translation.yaml")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    config_path = args.config.resolve()
    cfg = load_config(config_path)
    if args.launch:
        launch(config_path, cfg, args.resume)
    else:
        worker(cfg, args.resume)


if __name__ == "__main__":
    main()
