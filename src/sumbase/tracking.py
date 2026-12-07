"""Логирование экспериментов в MLflow и построение графиков обучения."""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from .utils import get_logger

log = get_logger(__name__)


def git_commit() -> str | None:
    """Короткий хеш текущего коммита (версия кода для записи в эксперимент)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


def _reachable(uri: str, timeout: float = 2.0) -> bool:
    parsed = urlparse(uri)
    host, port = parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def configure_mlflow(mlflow_cfg: dict, run_dir: Path) -> str:
    """Готовит окружение MLflow. Если сервер недоступен, пишет в локальный sqlite."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    uri = mlflow_cfg.get("tracking_uri") or "http://127.0.0.1:8080"
    if uri.startswith("http") and not _reachable(uri):
        uri = "sqlite:///mlflow.db"
        log.warning("MLflow сервер недоступен; пишу локально в %s", uri)
    os.environ["MLFLOW_TRACKING_URI"] = uri
    os.environ["MLFLOW_EXPERIMENT_NAME"] = mlflow_cfg.get("experiment_name", "sumerian-translation")
    return uri


class GitCommitCallback:
    """Записывает версию кода (git commit) в активный прогон MLflow."""

    def __new__(cls):
        from transformers import TrainerCallback

        class _Callback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                import mlflow

                commit = git_commit()
                if mlflow.active_run() and commit:
                    mlflow.set_tag("git_commit", commit)
                    mlflow.log_param("git_commit", commit)
                return control

        return _Callback()


def _series(log_history: list[dict], key: str, step_key: str):
    points = [(entry[step_key], entry[key]) for entry in log_history if key in entry]
    return [step for step, _ in points], [value for _, value in points]


def save_training_plots(log_history: list[dict], out_dir: Path, run_name: str) -> list[Path]:
    """Строит графики loss и метрик обучения в каталоге plots/."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib не установлен (extra 'train'); графики не построены")
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = [
        ("loss", "step", "Train loss", "train_loss.png"),
        ("eval_chrf", "epoch", "Validation chrF", "eval_chrf.png"),
        ("eval_bleu", "epoch", "Validation BLEU", "eval_bleu.png"),
        ("eval_cer", "epoch", "Validation CER", "eval_cer.png"),
    ]
    saved: list[Path] = []
    for key, step_key, title, filename in panels:
        xs, ys = _series(log_history, key, step_key)
        if not xs:
            continue
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.plot(xs, ys, marker="o")
        axis.set_title(f"{title} ({run_name})")
        axis.set_xlabel(step_key)
        axis.set_ylabel(key)
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        path = out_dir / filename
        figure.savefig(path, dpi=120)
        plt.close(figure)
        saved.append(path)
    log.info("Сохранены графики: %s", [str(path) for path in saved])
    return saved


def log_artifacts_to_mlflow(paths: list[Path], artifact_path: str = "plots") -> None:
    if not paths:
        return
    try:
        import mlflow

        if mlflow.active_run() is None:
            return
        for path in paths:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
    except Exception as error:  # noqa: BLE001 - логирование не должно ронять обучение
        log.warning("Не удалось отправить артефакты в MLflow: %s", error)
