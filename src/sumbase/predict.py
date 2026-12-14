from __future__ import annotations

from pathlib import Path

from .config import load_config
from .normalize import clean_ws, protect_markers
from .utils import get_logger

log = get_logger(__name__)


def _run_config(run_dir: str | Path):
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Нет {path}: укажите каталог запуска, например runs/mt_byt5_small")
    return load_config(path)


def predict_texts(run_dir: str | Path, texts: list[str], num_beams: int | None = None) -> list[str]:
    from .seq2seq import generate_texts, load_trained

    cfg = _run_config(run_dir)
    tok, model = load_trained(run_dir)
    texts = [protect_markers(clean_ws(text)) for text in texts]
    return generate_texts(
        model,
        tok,
        texts,
        prefix=cfg.model.get("prefix", "") or "",
        batch_size=int(cfg.generation.get("batch_size", 32)),
        num_beams=num_beams or int(cfg.generation.get("num_beams", 4)),
        max_new_tokens=int(cfg.generation.get("max_new_tokens", 256)),
        max_source_length=int(cfg.model.max_source_length),
    )


def run_predict(args) -> None:
    if not args.run:
        raise SystemExit("Укажите --run runs/<имя_запуска>")
    inputs = list(args.text or [])
    if args.input:
        inputs += [
            line
            for line in Path(args.input).read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
    if not inputs:
        raise SystemExit("Нет входа: используйте --text или --input")
    preds = predict_texts(args.run, inputs, args.num_beams)
    text = "\n".join(f"{source}\t{prediction}" for source, prediction in zip(inputs, preds))
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        log.info("Сохранено в %s", args.output)
    print(text)
