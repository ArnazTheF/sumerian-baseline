"""Каталоги весов и кэша моделей."""
from pathlib import Path
import os
import time

WEIGHTS_ROOT = Path(__file__).resolve().parents[2] / "weights"
MODEL_CACHE = WEIGHTS_ROOT / "pretrained/hub"


def training_weights(cfg) -> Path:
    return Path(cfg.paths.get("weights_dir", WEIGHTS_ROOT / "trained" / cfg.run_name))


def link_best_model(run_dir: Path, checkpoint: str | Path) -> None:
    destination = run_dir / "model"
    if destination.exists() and not destination.is_symlink():
        raise FileExistsError(f"Каталог модели уже занят: {destination}")
    temporary = run_dir / f".model-{time.time_ns()}"
    temporary.symlink_to(os.path.relpath(Path(checkpoint).resolve(), run_dir.resolve()), target_is_directory=True)
    temporary.replace(destination)


class BestCheckpointTrainerMixin:
    def _determine_best_metric(self, metrics, trial):
        improved = super()._determine_best_metric(metrics, trial)
        if improved:
            self.state.best_global_step = self.state.global_step
        return improved

    def _save_checkpoint(self, model, trial):
        if self.state.best_global_step != self.state.global_step:
            return
        self.state.best_model_checkpoint = str(Path(self._get_output_dir(trial)) /
                                               f"checkpoint-{self.state.global_step}")
        super()._save_checkpoint(model, trial)
