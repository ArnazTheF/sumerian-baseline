from __future__ import annotations

import contextlib
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .config import Config, save_config
from .metrics import extended_text_metrics
from .model_storage import MODEL_CACHE
from .utils import (
    device_summary,
    get_logger,
    peak_vram_gb,
    pick_device,
    read_jsonl,
    resolve_precision,
    set_seed,
    write_json,
)

log = get_logger(__name__)

TINY_RANDOM = "byt5-tiny-random"  # Случайные веса для смоук-теста, без скачивания.


def build_text_model(cfg: Config):
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        ByT5Tokenizer,
        T5Config,
        T5ForConditionalGeneration,
    )

    name = cfg.model.name
    if name == TINY_RANDOM:
        tok = ByT5Tokenizer()
        conf = T5Config(
            vocab_size=384,
            d_model=64,
            d_ff=128,
            d_kv=16,
            num_heads=4,
            num_layers=2,
            num_decoder_layers=1,
            feed_forward_proj="gated-gelu",
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
            tie_word_embeddings=False,
        )
        return tok, T5ForConditionalGeneration(conf)
    options = {key: cfg.model[key] for key in ("revision", "local_files_only") if key in cfg.model}
    options["cache_dir"] = str(MODEL_CACHE)
    tok = AutoTokenizer.from_pretrained(name, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, **options)
    return tok, model


def model_family(model) -> str:
    return "t5" if model.config.model_type in {"t5", "mt5", "umt5"} else "other"


def load_trained(run_dir: str | Path):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_dir = Path(run_dir) / "model"
    if not model_dir.exists():
        raise FileNotFoundError(f"Нет обученной модели в {model_dir}. Сначала запустите train.")
    return (
        AutoTokenizer.from_pretrained(model_dir),
        AutoModelForSeq2SeqLM.from_pretrained(model_dir),
    )


class EncodedDataset(Dataset):
    def __init__(self, items: list[dict], rows=None):
        self.items, self.rows = items, rows

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def encode_rows(rows: list[dict], tok, cfg: Config, drop_long: bool) -> tuple[EncodedDataset, dict]:
    prefix = cfg.model.get("prefix", "") or ""
    max_src, max_tgt = int(cfg.model.max_source_length), int(cfg.model.max_target_length)
    sources = tok([prefix + row["src"] for row in rows], truncation=False)["input_ids"]
    targets = tok(text_target=[row["tgt"] for row in rows], truncation=False)["input_ids"]
    items, kept_rows, dropped, truncated = [], [], 0, 0
    for row, source, target in zip(rows, sources, targets):
        too_long = len(source) > max_src or len(target) > max_tgt
        if too_long and drop_long:
            dropped += 1
            continue
        if too_long:
            truncated += 1
            if len(source) > max_src:
                source = source[: max_src - 1] + [tok.eos_token_id]
            if len(target) > max_tgt:
                target = target[: max_tgt - 1] + [tok.eos_token_id]
        items.append({"input_ids": source, "attention_mask": [1] * len(source), "labels": target})
        kept_rows.append(row)
    stats = {"kept": len(items), "dropped_long": dropped, "truncated": truncated}
    return EncodedDataset(items, kept_rows), stats


@torch.no_grad()
def generate_texts(
    model,
    tok,
    sources: list[str],
    prefix: str = "",
    batch_size: int = 32,
    num_beams: int = 4,
    max_new_tokens: int = 256,
    max_source_length: int = 512,
    device: str | None = None,
) -> list[str]:
    device = device or pick_device()
    model.to(device).eval()
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    outputs: list[tuple[int, str]] = []
    order = sorted(range(len(sources)), key=lambda index: len(sources[index]))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = tok(
            [prefix + sources[index] for index in indices],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        ).to(device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )
        with autocast:
            generated = model.generate(**batch, num_beams=num_beams, max_new_tokens=max_new_tokens)
        decoded = tok.batch_decode(generated, skip_special_tokens=True)
        outputs.extend(zip(indices, decoded))
    return [text for _, text in sorted(outputs)]


def _training_args(cfg: Config, run_dir: Path, bf16: bool, fp16: bool, report_to: str):
    from transformers import Seq2SeqTrainingArguments

    train, generation = cfg.train, cfg.generation
    strategy = train.get("eval_strategy", "epoch")
    device = pick_device()
    # Многопроцессный DataLoader с воркерами надёжно работает только на CUDA;
    # на MPS/CPU (в т.ч. macOS) включённые воркеры приводят к ошибкам шаринга.
    num_workers = int(train.get("num_workers", 2)) if device == "cuda" else 0
    return Seq2SeqTrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        overwrite_output_dir=True,
        per_device_train_batch_size=int(train.batch_size),
        per_device_eval_batch_size=int(generation.get("batch_size", train.batch_size)),
        gradient_accumulation_steps=int(train.get("grad_accum", 1)),
        learning_rate=float(train.lr),
        weight_decay=float(train.get("weight_decay", 0.0)),
        num_train_epochs=float(train.epochs),
        max_steps=int(train.get("max_steps", -1)),
        warmup_ratio=float(train.get("warmup_ratio", 0.0)),
        lr_scheduler_type=train.get("scheduler", "linear"),
        label_smoothing_factor=float(train.get("label_smoothing", 0.0)),
        optim=train.get("optim", "adamw_torch"),
        logging_steps=int(train.get("logging_steps", 50)),
        logging_first_step=True,
        eval_strategy=strategy,
        eval_steps=int(train.get("eval_steps", 500)) if strategy == "steps" else None,
        save_strategy=strategy,
        save_steps=int(train.get("eval_steps", 500)) if strategy == "steps" else None,
        save_total_limit=int(train.get("save_total_limit", 1)),
        load_best_model_at_end=True,
        metric_for_best_model=train.get("metric_for_best", "chrf"),
        greater_is_better=train.get("metric_for_best", "chrf") not in {"cer", "wer", "loss"},
        predict_with_generate=True,
        generation_max_length=int(generation.get("max_new_tokens", cfg.model.max_target_length)),
        generation_num_beams=int(generation.get("train_eval_beams", 1)),
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=bool(train.get("gradient_checkpointing", False)),
        dataloader_num_workers=num_workers,
        report_to=report_to,
        logging_dir=str(run_dir / "logs"),
        seed=int(cfg.seed),
        remove_unused_columns=False,
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        disable_tqdm=bool(train.get("disable_tqdm", False)),
    )


def _build_compute_metrics(tok, valid_rows):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred.predictions, eval_pred.label_ids
        if isinstance(preds, tuple):
            preds = preds[0]
        preds, labels = preds.copy(), labels.copy()
        preds[preds < 0] = tok.pad_token_id
        labels[labels < 0] = tok.pad_token_id
        decoded = tok.batch_decode(preds, skip_special_tokens=True)
        references = [row["tgt"] for row in valid_rows]
        return extended_text_metrics(decoded, references)

    return compute_metrics


def train_text(cfg: Config, run_test: bool = True) -> dict:
    from transformers import (
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Seq2SeqTrainer,
    )

    from .data import ensure_data

    set_seed(int(cfg.seed))
    ensure_data(cfg)
    data_dir, run_dir = Path(cfg.paths.data_dir), Path(cfg.paths.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    log.info("Устройство: %s", device_summary())

    tok, model = build_text_model(cfg)
    family = model_family(model)
    bf16, fp16 = resolve_precision(cfg.train.get("precision", "auto"), family)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    log.info(
        "Модель %s: %.1fM параметров, bf16=%s fp16=%s",
        cfg.model.name,
        parameter_count / 1e6,
        bf16,
        fp16,
    )

    train_rows = read_jsonl(data_dir / "train.jsonl")
    valid_rows = read_jsonl(data_dir / "valid.jsonl")
    if cfg.train.get("max_valid_during_train"):
        valid_rows = valid_rows[: int(cfg.train.max_valid_during_train)]
    train_ds, train_stats = encode_rows(train_rows, tok, cfg, drop_long=True)
    valid_ds, valid_stats = encode_rows(valid_rows, tok, cfg, drop_long=False)
    valid_rows = valid_ds.rows
    log.info("train: %s | valid: %s", train_stats, valid_stats)

    collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)
    callbacks = []
    patience = int(cfg.train.get("early_stopping_patience", 0))
    if patience:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    mlflow_cfg = cfg.get("logging", {})
    report_to = cfg.train.get("report_to", "none")
    mlflow_on = False
    if mlflow_cfg.get("enabled"):
        try:
            from .tracking import GitCommitCallback, configure_mlflow

            configure_mlflow(mlflow_cfg, run_dir)
            callbacks.append(GitCommitCallback())
            report_to, mlflow_on = "mlflow", True
        except Exception as error:  # noqa: BLE001 - логирование не должно ронять обучение
            log.warning("MLflow отключён из-за ошибки настройки: %s", error)

    trainer = Seq2SeqTrainer(
        model=model,
        args=_training_args(cfg, run_dir, bf16, fp16, report_to),
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tok,
        data_collator=collator,
        compute_metrics=_build_compute_metrics(tok, valid_rows),
        callbacks=callbacks,
    )

    started = time.time()
    result = trainer.train()
    model_dir = run_dir / "model"
    trainer.save_model(str(model_dir))
    tok.save_pretrained(str(model_dir))

    summary = {
        "train_minutes": round((time.time() - started) / 60, 1),
        "train_loss": round(result.training_loss, 4),
        "optimizer_steps": trainer.state.global_step,
        "best_metric": trainer.state.best_metric,
        "metric_for_best": cfg.train.get("metric_for_best", "chrf"),
        "peak_vram_gb_train": peak_vram_gb(),
        "train_examples": train_stats,
        "parameters": parameter_count,
        "device": device_summary(),
    }
    write_json(summary, run_dir / "train_summary.json")
    log.info("Обучение завершено: %s", summary)

    if run_test:
        summary["test"] = evaluate_text(cfg, run_dir, split="test", model=trainer.model, tok=tok)

    from .tracking import log_artifacts_to_mlflow, save_training_plots

    plots = save_training_plots(
        trainer.state.log_history, Path("plots") / cfg.run_name, cfg.run_name
    )
    summary["plots"] = [str(path) for path in plots]
    if mlflow_on:
        log_artifacts_to_mlflow(plots)
    write_json(summary, run_dir / "train_summary.json")
    return summary


def evaluate_text(
    cfg: Config, run_dir: str | Path, split: str = "test", model=None, tok=None
) -> dict:
    from .data import ensure_data

    run_dir = Path(run_dir)
    ensure_data(cfg)
    if model is None:
        tok, model = load_trained(run_dir)
    rows = read_jsonl(Path(cfg.paths.data_dir) / f"{split}.jsonl")
    generation = cfg.generation
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    preds = generate_texts(
        model,
        tok,
        [row["src"] for row in rows],
        prefix=cfg.model.get("prefix", "") or "",
        batch_size=int(generation.get("batch_size", 32)),
        num_beams=int(generation.get("num_beams", 4)),
        max_new_tokens=int(generation.get("max_new_tokens", 256)),
        max_source_length=int(cfg.model.max_source_length),
    )
    metrics = extended_text_metrics(preds, [row["tgt"] for row in rows])
    metrics.update(
        split=split,
        num_beams=int(generation.get("num_beams", 4)),
        seconds=round(time.time() - started, 1),
        peak_vram_gb_inference=peak_vram_gb(),
    )
    write_predictions(rows, preds, run_dir / f"predictions_{split}.tsv")
    write_json(metrics, run_dir / f"metrics_{split}.json")
    log.info("Метрики на %s: %s", split, metrics)
    return metrics


def write_predictions(rows: list[dict], preds: list[str], path: Path) -> None:
    def escape(value: str) -> str:
        value = str(value).replace("\t", " ").replace("\n", " \\n ")
        return "".join(ch for ch in value if ch.isprintable() or ch == " ")

    with open(path, "w", encoding="utf-8") as stream:
        stream.write("id\tsource\treference\tprediction\n")
        for row, prediction in zip(rows, preds):
            stream.write(
                f"{escape(row.get('id', ''))}\t{escape(row.get('src', ''))}\t"
                f"{escape(row.get('tgt', ''))}\t{escape(prediction)}\n"
            )
