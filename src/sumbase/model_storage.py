"""Каталоги для кэша скачанных предобученных моделей."""

from pathlib import Path

WEIGHTS_ROOT = Path(__file__).resolve().parents[2] / "weights"
MODEL_CACHE = WEIGHTS_ROOT / "pretrained/hub"
