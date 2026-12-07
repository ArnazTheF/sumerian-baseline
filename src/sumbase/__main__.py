from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import click


def dispatch(args):
    if args.cmd == "info":
        from .utils import device_summary

        print(json.dumps(device_summary(), ensure_ascii=False, indent=2))
        return
    if args.cmd == "predict":
        from .predict import run_predict

        run_predict(args)
        return

    from .config import load_config

    cfg = load_config(args.config, args.override)
    if args.cmd == "download":
        from .data import ensure_data

        result = ensure_data(cfg)
    elif args.cmd == "prepare":
        from .data import prepare

        result = prepare(cfg)
    elif args.cmd == "train":
        from .seq2seq import train_text

        result = train_text(cfg, run_test=not args.no_test)
    elif args.cmd == "evaluate":
        from .seq2seq import evaluate_text

        result = evaluate_text(cfg, cfg.paths.output_dir, args.split)
    else:
        from . import baselines

        maker = baselines.translation_memory if args.kind == "tm" else baselines.zeroshot
        result = maker(cfg, args.split)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


@click.group()
def cli():
    """Подготовка данных, обучение и предсказание для перевода шумерских текстов."""


def config_options(function):
    function = click.option("--override", "-o", multiple=True, help="Hydra key=value")(function)
    return click.option("--config", "-c", required=True, type=click.Path(exists=True))(function)


def invoke(command, **kwargs):
    dispatch(SimpleNamespace(cmd=command, **kwargs))


@cli.command()
def info():
    """Показать устройство (CPU/GPU/MPS) и версию torch."""
    invoke("info")


@cli.command()
@config_options
def download(**kwargs):
    """Получить данные: готовые файлы, иначе dvc pull, иначе открытый источник."""
    invoke("download", **kwargs)


@cli.command()
@config_options
def prepare(**kwargs):
    """Скачать и подготовить параллельный корпус."""
    invoke("prepare", **kwargs)


@cli.command()
@config_options
@click.option("--no-test", is_flag=True)
def train(**kwargs):
    """Обучить модель перевода."""
    invoke("train", **kwargs)


@cli.command()
@config_options
@click.option("--split", type=click.Choice(["valid", "test"]), default="test")
def evaluate(**kwargs):
    """Посчитать метрики на valid или test."""
    invoke("evaluate", **kwargs)


@cli.command()
@config_options
@click.option("--split", type=click.Choice(["valid", "test"]), default="test")
@click.option("--kind", type=click.Choice(["tm", "zeroshot"]), default="tm")
def baseline(**kwargs):
    """Контрольный бейзлайн: translation memory или zero-shot."""
    invoke("baseline", **kwargs)


@cli.command()
@click.option("--run", type=click.Path(), help="Каталог запуска с обученной моделью")
@click.option("--text", multiple=True, help="Входная строка (можно повторять)")
@click.option("--input", type=click.Path(exists=True), help="Файл UTF-8, один пример на строку")
@click.option("--num-beams", type=int)
@click.option("--output", type=click.Path(), help="Куда записать TSV с предсказаниями")
def predict(**kwargs):
    """Перевести новые строки обученной моделью."""
    invoke("predict", **kwargs)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    cli.main(args=argv, prog_name="sumbase")


if __name__ == "__main__":
    main()
