from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..utils import get_logger

log = get_logger(__name__)

SPLITS = ("train", "valid", "test")


def prepare(cfg: Config) -> dict:
    from .prepare_mt import prepare_mt

    return prepare_mt(cfg)


def download_data(cfg: Config) -> dict:
    """Скачивает параллельный корпус из открытого источника (CDLI) и готовит JSONL.

    Используется как резервный путь для локального DVC-хранилища: когда данных
    нет и их нельзя получить через `dvc pull`, корпус скачивается напрямую из
    открытого репозитория CDLI (см. configs/data/cdli.yaml).
    """
    return prepare(cfg)


def _dvc_pull(target: Path) -> bool:
    """Пытается восстановить данные через DVC. Возвращает True при успехе."""
    pointer = target.with_suffix(target.suffix + ".dvc")
    if not pointer.exists():
        return False
    try:
        from dvc.repo import Repo
    except ImportError:
        log.info("DVC не установлен (extra 'data'); использую открытый источник")
        return False
    try:
        with Repo() as repo:
            repo.pull(targets=[str(pointer)])
        return all((target / f"{split}.jsonl").exists() for split in SPLITS)
    except Exception as error:  # noqa: BLE001 - любой сбой DVC => откат к скачиванию
        log.warning("dvc pull не удался (%s); использую открытый источник", error)
        return False


def ensure_data(cfg: Config) -> dict:
    """Гарантирует наличие подготовленных данных перед обучением/оценкой.

    Порядок: уже готовые файлы → `dvc pull` → скачивание из открытого источника.
    """
    data_dir = Path(cfg.paths.data_dir)
    if all((data_dir / f"{split}.jsonl").exists() for split in SPLITS):
        return {"status": "present", "data_dir": str(data_dir)}
    if _dvc_pull(data_dir):
        log.info("Данные восстановлены через dvc pull: %s", data_dir)
        return {"status": "dvc_pull", "data_dir": str(data_dir)}
    log.info("Скачиваю данные из открытого источника в %s", data_dir)
    stats = download_data(cfg)
    return {"status": "downloaded", "data_dir": str(data_dir), **stats}
