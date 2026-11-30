#!/usr/bin/env python3
"""Обучение на проверенных парах; test остаётся закрытым."""
import argparse
import fcntl
import hashlib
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


def worker(cfg):
    import torch
    from transformers import TrainerCallback

    from sumbase.corpus.philology import reviewed_candidates
    from sumbase.seq2seq import train_text
    from sumbase.utils import read_jsonl

    run = Path(cfg.paths.output_dir)
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / "train_summary.json").exists():
        raise RuntimeError("Запуск уже завершён")
    status = dict(
        pid=os.getpid(),
        phase="preparing",
        model=cfg.model.name,
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    save_json(run / "status.json", status)
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal недоступен")
        torch.set_num_threads(4)
        folder = Path(cfg.paths.data_dir)
        stats = json.loads((folder / "stats.json").read_text())
        for split in ("train", "valid"):
            assert (
                hashlib.sha256((folder / f"{split}.jsonl").read_bytes()).hexdigest()
                == stats["files"][split]
            )
        train = read_jsonl(folder / "train.jsonl")
        approved = reviewed_candidates(
            train,
            read_jsonl(REPO / "data/collection/curation/train_release.jsonl"),
            read_jsonl(REPO / "data/collection/curation/editorial_decisions.jsonl"),
        )
        assert len(approved) == len(train)
        save_json(
            run / "data_protocol.json",
            dict(
                files=stats["files"],
                sizes=stats["sizes"],
                release=stats["training_review_release"],
                test_policy="closed",
            ),
        )

        class Metrics(TrainerCallback):
            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                parent_epoch = int(cfg.get("control", {}).get("parent_cumulative_epoch", 0))
                with (run / "validation_metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                epoch=state.epoch,
                                step=state.global_step,
                                cumulative_epoch=parent_epoch + (state.epoch or 0),
                                metrics=metrics,
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        summary = train_text(
            cfg, run_test=False, extra_callbacks=[progress_callback(run, status), Metrics()]
        )
        status.update(phase="complete", summary=summary)
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_json(run / "status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    cfg = load_config(args.config)
    if not args.launch:
        worker(cfg)
        return
    run = Path(cfg.paths.output_dir)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "launch.json").exists():
        raise RuntimeError("Этот запуск уже создан; проверьте его статус")
    env = dict(
        os.environ,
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
    with (run / "train.log").open("x") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", __file__, "--config", str(args.config.resolve())],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    keeper = subprocess.Popen(
        ["/usr/bin/caffeinate", "-i", "-w", str(process.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    result = dict(pid=process.pid, caffeinate_pid=keeper.pid, run_dir=str(run))
    save_json(run / "launch.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
