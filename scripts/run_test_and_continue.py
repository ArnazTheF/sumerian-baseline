#!/usr/bin/env python3
"""Замороженный test двух моделей и ещё три эпохи по val."""
import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from train_translation_mac import save_json

from sumbase.config import load_config
from sumbase.corpus.acquire import checksum
from sumbase.metrics import translation_diagnostics
from sumbase.model_storage import training_weights
from sumbase.utils import read_jsonl

PLAN = "configs/mac/test_and_extra3.json"


def worker(plan_file):
    plan = json.loads(Path(plan_file).read_text())
    root = REPO / plan["root"]
    human = REPO / plan["results"]
    root.mkdir(parents=True, exist_ok=True)
    human.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "pid": os.getpid(),
        "phase": "running",
        "test_used": True,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(root / "status.json", state)
    assert checksum(REPO / plan["test_file"]) == plan["test_sha256"]
    frozen = root / "plan.json"
    if frozen.exists():
        assert json.loads(frozen.read_text()) == plan
    else:
        save_json(frozen, plan)
    rows = []

    def run(stage, args, current_run):
        with (root / f"{stage}.log").open("a") as stream:
            process = subprocess.Popen(
                [sys.executable, "-u", *args],
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            state.update(
                stage=stage,
                child_pid=process.pid,
                current_run=current_run,
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
            save_json(root / "status.json", state)
            print(json.dumps(state), flush=True)
            code = process.wait()
        if code:
            raise RuntimeError(f"Этап {stage} завершился с кодом {code}")

    def evaluate(label, model, checkpoint=None):
        output = root / "evaluations" / label
        job = {
            "config": plan["config"],
            "model": model,
            "generation": plan["generation"],
            "split": "test",
            "test_file": plan["test_file"],
            "test_sha256": plan["test_sha256"],
            "output": str(output),
        }
        if checkpoint:
            job["checkpoint"] = checkpoint
        path = root / f"{label}.json"
        save_json(path, job)
        if not output.with_suffix(".metrics.json").exists():
            run(
                label,
                [str(REPO / "scripts/run_translation_pipeline.py"), "--infer", str(path)],
                str(output),
            )
        metrics = json.loads(output.with_suffix(".metrics.json").read_text())
        records = read_jsonl(output.with_suffix(".jsonl"))
        metrics.update(
            translation_diagnostics([r["prediction"] for r in records], [r["tgt"] for r in records])
        )
        for suffix, name in (
            (".tsv", label + ".tsv"),
            (".cohorts.csv", label + "_cohorts.csv"),
            (".collections.csv", label + "_collections.csv"),
        ):
            shutil.copyfile(output.with_suffix(suffix), human / name)
        policy = json.loads(output.with_suffix(".length_policy.json").read_text())
        with (human / "protocol.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["parameter", "value"])
            writer.writerows(
                list(policy.items())
                + list(plan["generation"].items())
                + [("test_sha256", plan["test_sha256"])]
            )
        rows.append({"model": label, **metrics})
        with (human / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    try:
        evaluate("original", "original")
        evaluate(
            plan.get("initial_label", "trained_2_epochs_best_val"),
            plan["initial_model"],
            checkpoint=plan.get("initial_checkpoint"),
        )
        cfg = load_config(plan["config"])
        continuation = REPO / cfg.paths.output_dir
        state_file = continuation / "status.json"
        if not state_file.exists() or json.loads(state_file.read_text())["phase"] != "complete":
            run(
                plan.get("training_stage", "additional_3_epochs"),
                [str(REPO / "scripts/run_translation_pipeline.py"), "--train", plan["config"]],
                cfg.paths.output_dir,
            )
        final_state = json.loads(state_file.read_text())
        target = plan.get("target_global_step", 1695)
        assert final_state["step"] == final_state["total_steps"] == target and final_state[
            "epoch"
        ] == plan.get("target_epochs", 5)
        last = training_weights(cfg) / "checkpoints" / f"checkpoint-{target}"
        if (last / "model.safetensors").exists():
            evaluate(
                plan.get("last_label", "trained_5_epochs_last"),
                plan["continuation_model"],
                checkpoint=str(last),
            )
        evaluate(
            plan.get("best_label", "trained_up_to_5_epochs_best_val"), plan["continuation_model"]
        )
        state.update(
            phase="complete",
            stage="complete",
            metrics=rows,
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
    args = parser.parse_args()
    os.chdir(REPO)
    if not args.launch:
        worker(args.plan)
        return
    plan = json.loads(Path(args.plan).read_text())
    root = REPO / plan["root"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "status.json").exists() or (root / "queue.log").exists():
        raise RuntimeError("Очередь уже запускалась; проверьте status.json")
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
    with (root / "queue.log").open("x") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--plan", args.plan],
            cwd=REPO,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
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
