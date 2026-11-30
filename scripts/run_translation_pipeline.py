#!/usr/bin/env python3
"""Последовательные прогоны балансировки, исходного формата и настроек перевода."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from prepare_native_translation import prepare
from train_translation_mac import progress_callback, save_json

from sumbase.config import load_config, save_config
from sumbase.corpus.acquire import checksum
from sumbase.corpus.holdout import overlap
from sumbase.metrics import text_metrics, translation_diagnostics
from sumbase.seq2seq import (
    build_text_model,
    generate_texts,
    load_trained,
    train_text,
    write_predictions,
)
from sumbase.utils import pick_device, read_jsonl, set_seed

PLAN = "configs/mac/translation_pipeline.yaml"
DEFAULT_GENERATION = {
    "num_beams": 4,
    "max_new_tokens": 256,
    "length_penalty": 1.0,
    "no_repeat_ngram_size": 0,
}


def setup_device(cfg):
    import torch

    torch.set_num_threads(4)
    set_seed(int(cfg.seed))
    if pick_device() == "mps":
        assert torch.backends.mps.is_available()
        torch.mps.set_per_process_memory_fraction(float(cfg.train.mps_memory_fraction))


def export_metrics(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def verify_data(cfg):
    data = REPO / cfg.paths.data_dir
    manifest = json.loads((data / "stats.json").read_text())
    assert manifest["test_not_loaded"] and not (data / "test.jsonl").exists()
    for split, digest in manifest["files"].items():
        assert checksum(data / f"{split}.jsonl") == digest
    train, valid = read_jsonl(data / "train.jsonl"), read_jsonl(data / "valid.jsonl")
    assert not any(overlap(train, valid).values())
    return data, manifest


def train_worker(config):
    from transformers import TrainerCallback

    cfg = load_config(config)
    setup_device(cfg)
    root = REPO / cfg.paths.output_dir
    human = REPO / cfg.paths.results_dir
    root.mkdir(parents=True, exist_ok=True)
    human.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "pid": os.getpid(),
        "phase": "checking_data",
        "test_used": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    if cfg.train.get("resume_from_checkpoint"):
        saved = json.loads(
            (Path(cfg.train.resume_from_checkpoint) / "trainer_state.json").read_text()
        )
        state.update(
            resume_global_step=saved["global_step"],
            initial_epochs=saved["epoch"],
            requested_additional_epochs=float(cfg.train.epochs) - saved["epoch"],
        )
    save_json(root / "status.json", state)
    try:
        data, manifest = verify_data(cfg)
        assert not cfg.model.get("feature_spec") and cfg.train.require_full_parameters
        save_json(
            root / "protocol.json",
            {
                "config": dict(cfg),
                "data_sha256": checksum(data / "stats.json"),
                "test_used": False,
                "confirmation_used_for_selection": False,
                "dataset_sizes": manifest["sizes"],
            },
        )
        record_epochs = cfg.get("control", {}).get("record_epoch_results", False)

        class Curve(TrainerCallback):
            def __init__(self):
                self.train_loss = self.learning_rate = None
                self.epoch_path = human / "epoch_metrics.csv"
                self.epoch_rows = {}
                if record_epochs:
                    if self.epoch_path.exists():
                        with self.epoch_path.open() as stream:
                            self.epoch_rows = {
                                int(float(r["epoch"])): r for r in csv.DictReader(stream)
                            }
                    else:
                        self.write_epochs()

            def write_epochs(self):
                keys = [
                    "epoch",
                    "step",
                    "train_loss",
                    "val_loss",
                    "BLEU",
                    "chrF",
                    "CER_percent",
                    "exact_match_percent",
                    "learning_rate",
                    "checkpoint",
                    "checkpoint_saved",
                    "accuracy",
                    "token_precision_micro",
                    "token_recall_micro",
                    "token_f1_micro",
                    "token_f1_macro_types",
                    "token_f1_macro_examples",
                    "aligned_token_accuracy",
                    "wer",
                ]
                for row in self.epoch_rows.values():
                    checkpoint = Path(row["checkpoint"])
                    row["checkpoint_saved"] = all(
                        (checkpoint / name).exists()
                        for name in ("model.safetensors", "optimizer.pt", "trainer_state.json")
                    )
                temporary = self.epoch_path.with_suffix(".tmp")
                with temporary.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=keys)
                    writer.writeheader()
                    writer.writerows(self.epoch_rows[key] for key in sorted(self.epoch_rows))
                temporary.replace(self.epoch_path)

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    self.train_loss = logs["loss"]
                    self.learning_rate = logs.get("learning_rate")

            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                if not record_epochs:
                    path = human / f"{cfg.run_name}_curve.csv"
                    existed = path.exists()
                    with path.open("a", newline="") as stream:
                        writer = csv.writer(stream)
                        if not existed:
                            writer.writerow(["step", "loss", "BLEU", "chrF", "CER_percent"])
                        writer.writerow(
                            [state.global_step]
                            + [
                                (metrics or {}).get("eval_" + key, "")
                                for key in ("loss", "bleu", "chrf", "cer")
                            ]
                        )
                if record_epochs:
                    epoch = int(round(state.epoch))
                    assert abs(state.epoch - epoch) < 1e-6
                    values = metrics or {}
                    self.epoch_rows[epoch] = {
                        "epoch": epoch,
                        "step": state.global_step,
                        "train_loss": self.train_loss,
                        "val_loss": values.get("eval_loss"),
                        "BLEU": values.get("eval_bleu"),
                        "chrF": values.get("eval_chrf"),
                        "CER_percent": values.get("eval_cer"),
                        "exact_match_percent": values.get("eval_exact_match"),
                        "learning_rate": self.learning_rate,
                        "checkpoint": str(
                            Path(args.output_dir) / f"checkpoint-{state.global_step}"
                        ),
                        "checkpoint_saved": False,
                    }
                    for key in translation_diagnostics([], []):
                        self.epoch_rows[epoch][key] = values.get("eval_" + key, "")
                    self.write_epochs()

            def on_save(self, args, state, control, **kwargs):
                if not record_epochs:
                    return
                epoch = int(round(state.epoch))
                row = self.epoch_rows[epoch]
                checkpoint = Path(row["checkpoint"])
                assert all(
                    (checkpoint / name).exists()
                    for name in ("model.safetensors", "optimizer.pt", "trainer_state.json")
                )
                row["checkpoint_saved"] = True
                self.write_epochs()

        summary = train_text(
            cfg, run_test=False, extra_callbacks=[progress_callback(root, state), Curve()]
        )
        best = Path(summary["best_checkpoint"])
        assert checksum(root / "model/model.safetensors") == checksum(best / "model.safetensors")
        step = int(best.name.rsplit("-", 1)[1])
        records = read_jsonl(root / f"validation_step_{step}.jsonl")
        valid = read_jsonl(data / "valid.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in valid]
        assert all((r["src"], r["tgt"]) == (v["src"], v["tgt"]) for r, v in zip(records, valid))
        values = text_metrics([r["prediction"] for r in records], [r["tgt"] for r in valid])
        values.update(
            translation_diagnostics([r["prediction"] for r in records], [r["tgt"] for r in valid])
        )
        assert all(
            values[key] == value for key, value in summary["best_metrics"].items() if key != "loss"
        )
        save_json(root / "validation_metrics.json", values)
        save_json(
            root / "validation_diagnostics.json",
            translation_diagnostics([r["prediction"] for r in records], [r["tgt"] for r in valid]),
        )
        write_predictions(
            valid, [r["prediction"] for r in records], human / f"{cfg.run_name}_predictions.tsv"
        )
        state.update(
            phase="complete",
            metrics=values,
            best_step=step,
            test_used=False,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        state.pop("estimated_training_seconds_remaining", None)
        save_json(root / "status.json", state)
    except BaseException as error:
        state.update(phase="failed", error=f"{type(error).__name__}: {error}")
        save_json(root / "status.json", state)
        raise


def infer_worker(job_file):
    job = json.loads(Path(job_file).read_text())
    cfg = load_config(job["config"])
    setup_device(cfg)
    data, _ = verify_data(cfg)
    source_file = data / f"{job['split']}.jsonl"
    if job["split"] == "test":
        source_file = REPO / job["test_file"]
        assert checksum(source_file) == job["test_sha256"]
        protected = (
            read_jsonl(data / "train.jsonl")
            + read_jsonl(data / "valid.jsonl")
            + read_jsonl(data / "confirm.jsonl")
        )
        rows = read_jsonl(source_file)
        assert not any(overlap(protected, rows).values())
    else:
        rows = read_jsonl(source_file)
    prefix = REPO / job["output"]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    gen = job["generation"]
    source = job["model"]
    checkpoint = REPO / job["checkpoint"] if job.get("checkpoint") else None
    model_sha = (
        checksum(checkpoint / "model.safetensors")
        if checkpoint
        else (
            cfg.model.get("revision")
            if source == "original"
            else checksum(REPO / source / "model/model.safetensors")
        )
    )
    metadata = {
        "data_sha256": checksum(source_file),
        "model": source,
        "model_sha256": model_sha,
        "generation": gen,
        "prefix": cfg.model.get("prefix", ""),
    }
    if checkpoint:
        metadata["checkpoint"] = str(checkpoint)
    if job["split"] == "test":
        metadata.update(
            test_used=True, max_source_length=cfg.model.max_source_length, input_truncation=True
        )
    metadata_path = prefix.with_suffix(".protocol.json")
    if metadata_path.exists():
        assert json.loads(metadata_path.read_text()) == metadata
    else:
        assert not prefix.with_suffix(".jsonl").exists()
        save_json(metadata_path, metadata)
    cache = (
        {r["id"]: r for r in read_jsonl(prefix.with_suffix(".jsonl"))}
        if prefix.with_suffix(".jsonl").exists()
        else {}
    )
    assert set(cache) <= {r["id"] for r in rows}
    if (
        source == "original"
        and cfg.model.name == "praeclarum/cuneiform"
        and gen == DEFAULT_GENERATION
        and cfg.generation.get("batch_size", 1) == 1
    ):
        path = REPO / "legacy/technical_runs/new_data/mt/predictions.jsonl"
        saved = {
            r["id"]: r
            for r in read_jsonl(path)
            if r.get("cohort") == "external" and r.get("status") == "ok"
        }
        assert all(
            (saved[r["id"]]["src"], saved[r["id"]]["tgt"]) == (r["src"], r["tgt"]) for r in rows
        )
        cache = {
            r["id"]: {
                "id": r["id"],
                "src": r["src"],
                "tgt": r["tgt"],
                "prediction": saved[r["id"]]["prediction"],
            }
            for r in rows
        }
        from sumbase.utils import write_jsonl

        write_jsonl(cache.values(), prefix.with_suffix(".jsonl"))
        save_json(
            prefix.with_suffix(".cache_source.json"),
            {"verified_saved_predictions_sha256": checksum(path)},
        )
    missing = [r for r in rows if r["id"] not in cache]
    if missing:
        if checkpoint:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True)
        else:
            tok, model = (
                build_text_model(cfg) if source == "original" else load_trained(REPO / source)
            )
        ordered = sorted(missing, key=lambda r: len(r["src"]))
        batch_size = int(cfg.generation.get("batch_size", 1))
        for start in range(0, len(ordered), batch_size):
            members = ordered[start : start + batch_size]
            options = {k: v for k, v in gen.items() if k not in {"num_beams", "max_new_tokens"}}
            predictions = generate_texts(
                model,
                tok,
                [row["src"] for row in members],
                prefix=cfg.model.get("prefix", ""),
                batch_size=batch_size,
                num_beams=gen["num_beams"],
                max_new_tokens=gen["max_new_tokens"],
                max_source_length=cfg.model.max_source_length,
                device=pick_device(),
                generation_kwargs=options,
            )
            with prefix.with_suffix(".jsonl").open("a") as stream:
                for row, prediction in zip(members, predictions):
                    item = {
                        "id": row["id"],
                        "src": row["src"],
                        "tgt": row["tgt"],
                        "prediction": prediction,
                    }
                    cache[row["id"]] = item
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            save_json(
                prefix.with_suffix(".status.json"),
                {"completed": len(cache), "total": len(rows), "pid": os.getpid()},
            )
            if pick_device() == "mps":
                import torch

                torch.mps.empty_cache()
    assert all((cache[r["id"]]["src"], cache[r["id"]]["tgt"]) == (r["src"], r["tgt"]) for r in rows)
    predictions = [cache[r["id"]]["prediction"] for r in rows]
    values = text_metrics(predictions, [r["tgt"] for r in rows])
    values["outputs_over_3x_reference_words"] = sum(
        len(p.split()) > 3 * max(1, len(r["tgt"].split())) for p, r in zip(predictions, rows)
    )
    save_json(prefix.with_suffix(".metrics.json"), values)
    save_json(
        prefix.with_suffix(".diagnostics.json"),
        translation_diagnostics(predictions, [r["tgt"] for r in rows]),
    )
    write_predictions(rows, predictions, prefix.with_suffix(".tsv"))
    by_source = defaultdict(list)
    for i, row in enumerate(rows):
        by_source[row["sources"][0]].append(i)
    export_metrics(
        prefix.with_suffix(".collections.csv"),
        [
            {
                "collection": key,
                **text_metrics([predictions[i] for i in ids], [rows[i]["tgt"] for i in ids]),
            }
            for key, ids in sorted(by_source.items())
        ],
    )
    if job["split"] == "test":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.name,
            local_files_only=True,
            **({"revision": cfg.model.revision} if cfg.model.get("revision") else {}),
        )
        lengths = tokenizer(
            [cfg.model.get("prefix", "") + r["src"] for r in rows], truncation=False, verbose=False
        )["input_ids"]
        target_lengths = tokenizer(
            text_target=[r["tgt"] for r in rows], truncation=False, verbose=False
        )["input_ids"]
        truncated = [len(ids) > cfg.model.max_source_length for ids in lengths]
        cohorts = []
        for name, ids in (
            ("all", list(range(len(rows)))),
            ("input_within_limit", [i for i, t in enumerate(truncated) if not t]),
            ("input_truncated", [i for i, t in enumerate(truncated) if t]),
        ):
            if ids:
                cohorts.append(
                    {
                        "cohort": name,
                        **text_metrics(
                            [predictions[i] for i in ids], [rows[i]["tgt"] for i in ids]
                        ),
                    }
                )
        export_metrics(prefix.with_suffix(".cohorts.csv"), cohorts)
        save_json(
            prefix.with_suffix(".length_policy.json"),
            {
                "total": len(rows),
                "inputs_truncated": sum(truncated),
                "max_source_tokens": cfg.model.max_source_length,
                "max_generated_tokens": gen["max_new_tokens"],
                "targets_longer_than_generation_budget": sum(
                    len(ids) > gen["max_new_tokens"] for ids in target_lengths
                ),
                "references_truncated": False,
            },
        )


def make_native_config(plan, name, lr, pilot=True):
    cfg = load_config(plan["balance_config"])
    cfg.train.pop("resume_from_checkpoint", None)
    cfg["run_name"] = name
    cfg.model.pop("feature_spec", None)
    cfg.paths.update(
        data_dir=plan["native_data"],
        output_dir=str(Path(plan.get("native_output_root", "legacy/training")) / name),
        results_dir=(
            plan.get("tuning_results", "runs/native_tuning")
            if pilot
            else plan.get("final_results", "runs/native_finetuning")
        ),
    )
    cfg.train.update(
        lr=float(lr),
        evaluate_at_end=True,
        eval_steps=plan["pilot_eval_steps"] if pilot else plan["final_eval_steps"],
    )
    if pilot:
        cfg.train["max_steps"] = plan["pilot_steps"]
    else:
        cfg.train.pop("max_steps", None)
        cfg.train["epochs"] = plan["final_epochs"]
    cfg["control"] = {"test_policy": "closed"}
    return cfg


def choose_learning_rate(candidates):
    return max(candidates, key=lambda row: (row["chrf"], row["bleu"], -row["learning_rate"]))


def choose_generation(candidates):
    return max(
        candidates, key=lambda row: (row["mean_chrf"], row["mean_bleu"], -row["max_new_tokens"])
    )


def pipeline(plan_file):
    plan = yaml.safe_load(Path(plan_file).read_text())
    root = REPO / plan["root"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "STOP").exists():
        raise RuntimeError("Очередь остановлена пользователем; нужен новый план и каталог")
    lock = (root / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "pid": os.getpid(),
        "phase": "preparing",
        "test_used": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(root / "status.json", state)
    frozen_plan = root / "plan.json"
    if frozen_plan.exists():
        assert json.loads(frozen_plan.read_text()) == plan
    else:
        save_json(frozen_plan, plan)
    scripts = root / "jobs"
    scripts.mkdir(exist_ok=True)

    def run(stage, args, current_run=None):
        state.update(
            stage=stage,
            phase="running",
            current_run=current_run,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        with (root / f"{stage}.log").open("a") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", *args],
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            state["child_pid"] = child.pid
            save_json(root / "status.json", state)
            print(json.dumps(state, ensure_ascii=False), flush=True)
            code = child.wait()
        if code:
            raise RuntimeError(
                f"Этап {stage} завершился с кодом {code}; см. {root / (stage + '.log')}"
            )

    def train_job(config_path, stage):
        cfg = load_config(config_path)
        status = REPO / cfg.paths.output_dir / "status.json"
        if status.exists() and json.loads(status.read_text())["phase"] == "complete":
            return
        run(
            stage,
            [str(Path(__file__).resolve()), "--train", str(config_path)],
            cfg.paths.output_dir,
        )

    def infer_job(stage, cfgpath, model, generation, split="valid", output=None):
        output = output or str(root / "evaluations" / stage)
        job = {
            "config": str(cfgpath),
            "model": model,
            "generation": generation,
            "split": split,
            "output": output,
        }
        job_file = scripts / f"{stage}.json"
        save_json(job_file, job)
        result = (REPO / output).with_suffix(".metrics.json")
        if not result.exists():
            run(stage, [str(Path(__file__).resolve()), "--infer", str(job_file)], output)
        return json.loads(result.read_text())

    try:
        balance = load_config(plan["balance_config"])
        balance_status = REPO / balance.paths.output_dir / "status.json"
        if (
            not balance_status.exists()
            or json.loads(balance_status.read_text())["phase"] != "complete"
        ):
            if plan.get("initial_worker") == "native":
                run(
                    "small_balanced",
                    [str(Path(__file__).resolve()), "--train", plan["balance_config"]],
                    balance.paths.output_dir,
                )
            else:
                run(
                    "unique_balance",
                    [
                        str(REPO / "scripts/run_full_translation.py"),
                        "--config",
                        plan["balance_config"],
                    ],
                    balance.paths.output_dir,
                )
        stats = (
            prepare()
            if plan.get("prepare_native", True)
            else json.loads((REPO / plan["native_data"] / "stats.json").read_text())
        )
        save_json(root / "dataset_manifest.json", stats)
        tuning = REPO / plan.get("tuning_results", "runs/native_tuning")
        tuning.mkdir(parents=True, exist_ok=True)
        pilots = []
        for index, lr in enumerate(plan["learning_rates"]):
            name = f"translation_native_lr_{index + 1}"
            cfg = make_native_config(plan, name, lr)
            cfgpath = scripts / f"{name}.yaml"
            save_config(cfg, cfgpath)
            train_job(cfgpath, name)
            values = json.loads(
                (REPO / cfg.paths.output_dir / "validation_metrics.json").read_text()
            )
            pilots.append({"run": name, "learning_rate": float(lr), **values})
            export_metrics(tuning / "learning_rates.csv", pilots)
        best = choose_learning_rate(pilots)
        best_cfg = scripts / f"{best['run']}.yaml"
        candidate_model = load_config(best_cfg).paths.output_dir
        save_json(root / "learning_rate_selection.json", best)
        generation_rows, generation_scores = [], []
        for entry in plan["generation_grid"]:
            gen = {k: v for k, v in entry.items() if k != "name"}
            scores = []
            for model_name, model in (("original", "original"), ("candidate", candidate_model)):
                values = infer_job(f"decode_{entry['name']}_{model_name}", best_cfg, model, gen)
                scores.append(values)
                generation_rows.append({"generation": entry["name"], "model": model_name, **values})
                export_metrics(tuning / "generation_settings.csv", generation_rows)
            generation_scores.append(
                {
                    **entry,
                    "mean_chrf": sum(r["chrf"] for r in scores) / 2,
                    "mean_bleu": sum(r["bleu"] for r in scores) / 2,
                }
            )
        generation = choose_generation(generation_scores)
        save_json(
            root / "generation_selection.json",
            {
                "criterion": "same configuration for both models; mean validation chrF",
                "selected": generation,
                "candidates": generation_scores,
            },
        )
        final = make_native_config(
            plan, "translation_native_final", best["learning_rate"], pilot=False
        )
        chosen_gen = {
            k: v for k, v in generation.items() if k not in {"name", "mean_chrf", "mean_bleu"}
        }
        final.generation.update(chosen_gen, train_eval_beams=chosen_gen["num_beams"])
        final_path = scripts / "translation_native_final.yaml"
        save_config(final, final_path)
        train_job(final_path, "native_full_training")
        report = REPO / final.paths.results_dir
        report.mkdir(parents=True, exist_ok=True)
        result_rows = []
        for split in ("valid", "confirm"):
            for name, model in (("original", "original"), ("finetuned", final.paths.output_dir)):
                values = infer_job(
                    f"final_{split}_{name}",
                    final_path,
                    model,
                    chosen_gen,
                    split=split,
                    output=str(report / f"{split}_{name}"),
                )
                result_rows.append({"split": split, "model": name, **values})
                export_metrics(report / "comparison.csv", result_rows)
        state.update(
            phase="complete",
            stage="complete",
            selected_learning_rate=best["learning_rate"],
            selected_generation=chosen_gen,
            metrics=result_rows,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        state.pop("child_pid", None)
        save_json(root / "status.json", state)
    except BaseException as error:
        state.update(phase="failed", error=f"{type(error).__name__}: {error}")
        save_json(root / "status.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--plan", default=PLAN)
    parser.add_argument("--train")
    parser.add_argument("--infer")
    args = parser.parse_args()
    os.chdir(REPO)
    if args.train:
        train_worker(args.train)
        return
    if args.infer:
        infer_worker(args.infer)
        return
    if not args.launch:
        pipeline(args.plan)
        return
    plan = yaml.safe_load(Path(args.plan).read_text())
    root = REPO / plan["root"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "status.json").exists() or (root / "pipeline.log").exists():
        raise RuntimeError("Очередь уже запускалась: проверьте status.json")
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
    with (root / "pipeline.log").open("x") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--plan", args.plan],
            cwd=REPO,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    awake = subprocess.Popen(
        ["/usr/bin/caffeinate", "-i", "-w", str(process.pid)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(
        json.dumps(
            {"pid": process.pid, "caffeinate_pid": awake.pid, "status": str(root / "status.json")}
        )
    )


if __name__ == "__main__":
    main()
