from __future__ import annotations

import contextlib
import gc
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .checkpoint_selection import RULE_NAME, MajoritySelection
from .config import Config, save_config
from .metrics import extended_text_metrics
from .model_storage import (
    MODEL_CACHE,
    BestCheckpointTrainerMixin,
    link_best_model,
    training_weights,
)
from .utils import (
    apply_vram_cap,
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

TINY_RANDOM = "byt5-tiny-random"  # Случайные веса для смоук-теста.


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
        model = T5ForConditionalGeneration(conf)
    else:
        options = {
            key: cfg.model[key] for key in ("revision", "local_files_only") if key in cfg.model
        }
        options["cache_dir"] = str(MODEL_CACHE)
        tok = AutoTokenizer.from_pretrained(name, **options)
        model = AutoModelForSeq2SeqLM.from_pretrained(name, **options)
    if cfg.model.get("feature_spec"):
        spec = json.loads(Path(cfg.model.feature_spec).read_text())
        old_size = model.get_input_embeddings().weight.shape[0]
        first_added = len(tok)
        added = tok.add_special_tokens({"additional_special_tokens": spec["special_tokens"]})
        if added:
            model.resize_token_embeddings(max(len(tok), old_size), mean_resizing=False)
            with torch.no_grad():
                seen = set()
                for embedding in (model.get_input_embeddings(), model.get_output_embeddings()):
                    weight = embedding.weight
                    if weight.data_ptr() not in seen:
                        weight[first_added:] = weight[:first_added].mean(0)
                        seen.add(weight.data_ptr())
        model.config.sumerian_feature_spec = spec
    return tok, model


def model_family(model) -> str:
    return "t5" if model.config.model_type in {"t5", "mt5", "umt5"} else "other"


def load_trained(run_dir: str | Path):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_dir = Path(run_dir) / "model"
    if not model_dir.exists():
        raise FileNotFoundError(f"Нет обученной модели в {model_dir}. Сначала запустите train.")
    return AutoTokenizer.from_pretrained(model_dir), AutoModelForSeq2SeqLM.from_pretrained(
        model_dir
    )


class EncodedDataset(Dataset):
    def __init__(self, items: list[dict], rows=None):
        self.items, self.rows = items, rows

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def encode_rows(rows: list[dict], tok, cfg: Config, drop_long: bool) -> tuple[EncodedDataset, dict]:
    prefix = cfg.model.get("prefix", "") or ""
    max_src, max_tgt = int(cfg.model.max_source_length), int(cfg.model.max_target_length)
    src = tok([prefix + r["src"] for r in rows], truncation=False)["input_ids"]
    tgt = tok(text_target=[r["tgt"] for r in rows], truncation=False)["input_ids"]
    items, kept, dropped, truncated = [], [], 0, 0
    for row, s, t in zip(rows, src, tgt):
        too_long = len(s) > max_src or len(t) > max_tgt
        if too_long and drop_long:
            dropped += 1
            continue
        if too_long:
            truncated += 1
            s = s[: max_src - 1] + [tok.eos_token_id] if len(s) > max_src else s
            t = t[: max_tgt - 1] + [tok.eos_token_id] if len(t) > max_tgt else t
        items.append({"input_ids": s, "attention_mask": [1] * len(s), "labels": t})
        kept.append(row)
    return EncodedDataset(items, kept), {
        "kept": len(items),
        "dropped_long": dropped,
        "truncated": truncated,
    }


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
    generation_kwargs: dict | None = None,
) -> list[str]:
    device = device or pick_device()
    model.to(device).eval()
    spec = getattr(model.config, "sumerian_feature_spec", None)
    if spec:
        from .text_features import render

        sources = [
            (
                s
                if s.startswith("<FOCUS>")
                else render({"src": s}, tok, spec, max_source_length, prefix)
            )
            for s in sources
        ]
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    outputs: list[str] = []
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = tok(
            [prefix + sources[i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        ).to(device)
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )
        with ctx:
            gen = model.generate(
                **batch,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                **(generation_kwargs or {}),
            )
        outputs.extend(zip(idx, tok.batch_decode(gen, skip_special_tokens=True)))
    result = [text for _, text in sorted(outputs)]
    if spec:
        from .text_features import decode_plain

        result = [decode_plain(text) for text in result]
    return result


def _training_args(cfg: Config, run_dir: Path, bf16: bool, fp16: bool, metric: str, greater: bool):
    from transformers import Seq2SeqTrainingArguments

    tr, gen = cfg.train, cfg.generation
    strategy = tr.get("eval_strategy", "epoch")
    return Seq2SeqTrainingArguments(
        output_dir=str(training_weights(cfg) / "checkpoints"),
        per_device_train_batch_size=int(tr.batch_size),
        per_device_eval_batch_size=int(gen.get("batch_size", tr.batch_size)),
        eval_accumulation_steps=tr.get("eval_accumulation_steps"),
        gradient_accumulation_steps=int(tr.get("grad_accum", 1)),
        learning_rate=float(tr.lr),
        weight_decay=float(tr.get("weight_decay", 0.0)),
        num_train_epochs=float(tr.epochs),
        max_steps=int(tr.get("max_steps", -1)),
        warmup_ratio=float(tr.get("warmup_ratio", 0.0)),
        lr_scheduler_type=tr.get("scheduler", "linear"),
        lr_scheduler_kwargs=dict(tr.get("scheduler_kwargs", {})),
        label_smoothing_factor=float(tr.get("label_smoothing", 0.0)),
        optim=tr.get("optim", "adamw_torch"),
        logging_steps=int(tr.get("logging_steps", 50)),
        logging_strategy=tr.get("logging_strategy", "steps"),
        logging_first_step=True,
        disable_tqdm=bool(tr.get("disable_tqdm", False)),
        eval_strategy=strategy,
        save_strategy="best",
        eval_steps=int(tr.get("eval_steps", 500)) if strategy == "steps" else None,
        eval_delay=float(tr.get("eval_delay", 0)),
        save_steps=int(tr.get("eval_steps", 500)) if strategy == "steps" else None,
        save_total_limit=int(tr.get("save_total_limit", 1)),
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        greater_is_better=greater,
        predict_with_generate=bool(tr.get("predict_with_generate", True)),
        generation_max_length=(
            None
            if tr.get("match_generation_to_baseline")
            else int(gen.get("max_new_tokens", cfg.model.max_target_length))
        ),
        generation_num_beams=int(gen.get("train_eval_beams", 1)),
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", False)),
        gradient_checkpointing_kwargs=tr.get("gradient_checkpointing_kwargs"),
        dataloader_num_workers=int(tr.get("num_workers", 2)),
        report_to=tr.get("report_to", "tensorboard"),
        logging_dir=str(run_dir / "logs"),
        seed=int(cfg.seed),
        remove_unused_columns=False,
        use_cpu=pick_device() == "cpu",
        dataloader_pin_memory=pick_device() == "cuda",
        torch_empty_cache_steps=tr.get("torch_empty_cache_steps"),
    )


def train_text(cfg: Config, run_test: bool = True, extra_callbacks: list | None = None) -> dict:
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, TrainerCallback

    custom_loss = cfg.train.get("loss", {})
    if custom_loss and custom_loss.get("name") != "sequence_rdrop":
        raise ValueError("Неизвестная функция потерь")
    if float(custom_loss.get("rdrop_alpha", 0.0)) < 0:
        raise ValueError("Коэффициент R-Drop должен быть неотрицательным")
    compare_initial = bool(cfg.train.get("select_against_initial"))
    if compare_initial and (
        not cfg.train.get("evaluate_before_training")
        or not Path(cfg.model.name).is_dir()
        or cfg.train.get("resume_from_checkpoint")
    ):
        raise ValueError(
            "Сравнение со стартом требует локальных весов, начальной валидации и нового оптимизатора"
        )
    if cfg.train.get("balance_sampler") and cfg.train.balance_sampler.get("max_repeats", 12) > 1:
        raise ValueError("Повторное сэмплирование отключено: используйте balance_loss")
    if cfg.train.get("require_gpu_validation"):
        if pick_device() != "mps" or not torch.backends.mps.is_available():
            raise RuntimeError("Для этого запуска нужен Metal")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise RuntimeError("Переход операций Metal на CPU должен быть отключён до запуска")
    set_seed(int(cfg.seed))
    data_dir, run_dir = Path(cfg.paths.data_dir), Path(cfg.paths.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.train["metric_for_best"] = RULE_NAME
    save_config(cfg, run_dir / "config.yaml")
    log.info("Устройство: %s", device_summary())
    apply_vram_cap(cfg)

    tok, model = build_text_model(cfg)
    if cfg.train.get("lora"):
        from peft import LoraConfig, TaskType, get_peft_model

        settings = cfg.train.lora
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=int(settings.get("rank", 8)),
                lora_alpha=int(settings.get("alpha", 16)),
                lora_dropout=float(settings.get("dropout", 0.05)),
                target_modules=list(settings.get("target_modules", ["q", "v"])),
                revision=cfg.model.get("revision"),
            ),
        )
        if cfg.train.get("gradient_checkpointing"):
            model.enable_input_require_grads()
        log.info("LoRA: обучаемых параметров %s из %s", *model.get_nb_trainable_parameters())
    parameter_counts = {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if cfg.train.get("require_full_parameters"):
        assert (
            not cfg.train.get("lora") and parameter_counts["total"] == parameter_counts["trainable"]
        )
    write_json(parameter_counts, run_dir / "parameters.json")
    family = model_family(model)
    if cfg.train.get("match_generation_to_baseline"):
        model.generation_config.max_new_tokens = int(cfg.generation.max_new_tokens)
        model.generation_config.num_beams = int(cfg.generation.get("train_eval_beams", 1))
        for key in (
            "length_penalty",
            "no_repeat_ngram_size",
            "early_stopping",
            "repetition_penalty",
            "min_new_tokens",
            "cache_implementation",
            "disable_compile",
        ):
            if key in cfg.generation:
                setattr(model.generation_config, key, cfg.generation[key])
    bf16, fp16 = resolve_precision(cfg.train.get("precision", "auto"), family)
    log.info(
        "Модель %s: %.1fM параметров, bf16=%s fp16=%s",
        cfg.model.name,
        sum(p.numel() for p in model.parameters()) / 1e6,
        bf16,
        fp16,
    )

    train_rows, valid_rows = read_jsonl(data_dir / "train.jsonl"), read_jsonl(
        data_dir / "valid.jsonl"
    )
    if cfg.train.get("max_valid_during_train"):
        valid_rows = valid_rows[: int(cfg.train.max_valid_during_train)]
    train_ds, tr_stats = encode_rows(train_rows, tok, cfg, drop_long=True)
    valid_ds, va_stats = encode_rows(valid_rows, tok, cfg, drop_long=False)
    if cfg.train.get("raw_validation_references") and va_stats["truncated"]:
        raise ValueError("Нельзя обрезать эталоны контрольной валидации")
    log.info("train: %s | valid: %s", tr_stats, va_stats)
    if cfg.train.get("balance_loss"):
        if cfg.train.get("balance_sampler"):
            raise ValueError("Веса loss нельзя сочетать с повторным сэмплированием")
        from .balanced_sampler import CollectionLossWeights

        balance = CollectionLossWeights(train_ds.rows, **dict(cfg.train.balance_loss))
        for item, row in zip(train_ds.items, train_ds.rows):
            item["loss_weight"] = balance.for_row(row)
        write_json(
            {
                "mode": "unique_epoch_weighted_loss",
                "pool": balance.counts,
                "weighted_mass": balance.quotas,
                "weights": balance.weights,
                "examples_per_epoch": len(train_ds),
                "max_occurrences_per_epoch": 1,
            },
            run_dir / "sampler_plan.json",
        )
    elif cfg.train.get("unique_sampling"):
        from collections import Counter

        write_json(
            {
                "mode": "unique_epoch_no_loss_weights",
                "examples_per_epoch": len(train_ds),
                "pool": dict(Counter(row.get("sources", ["unknown"])[0] for row in train_ds.rows)),
                "max_occurrences_per_epoch": 1,
            },
            run_dir / "sampler_plan.json",
        )

    if not cfg.train.get("predict_with_generate", True):
        raise ValueError("Для выбора большинством метрик нужна генерация на validation")
    selection_state = None
    if cfg.train.get("resume_from_checkpoint"):
        selection_path = Path(cfg.train.resume_from_checkpoint) / "selection_state.json"
        selection_state = json.loads(selection_path.read_text())
    selection = MajoritySelection(selection_state)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred.predictions, eval_pred.label_ids
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = preds.copy()
        labels = labels.copy()
        preds[preds < 0] = tok.pad_token_id
        labels[labels < 0] = tok.pad_token_id
        decoded = tok.batch_decode(preds, skip_special_tokens=True)
        if getattr(model.config, "sumerian_feature_spec", None):
            from .text_features import decode_plain

            decoded = [decode_plain(text) for text in decoded]
        references = (
            [row.get("tgt_original", row["tgt"]) for row in valid_rows]
            if cfg.train.get("raw_validation_references")
            else tok.batch_decode(labels, skip_special_tokens=True)
        )
        assert len(decoded) == len(references)
        if cfg.train.get("save_validation_predictions"):
            from .utils import write_jsonl

            write_jsonl(
                [
                    {
                        "id": row["id"],
                        "src": row["src"],
                        "tgt": row.get("tgt_original", row["tgt"]),
                        "prediction": prediction,
                    }
                    for row, prediction in zip(valid_rows, decoded)
                ],
                run_dir / f"validation_step_{trainer.state.global_step}.jsonl",
            )
        return extended_text_metrics(decoded, references)

    args = _training_args(cfg, run_dir, bf16, fp16, "selection_version", True)
    callbacks = list(extra_callbacks or [])
    if cfg.train.get("evaluate_at_end"):

        class FinalEvaluation(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == state.max_steps:
                    control.should_evaluate = True
                    control.should_save = True

        callbacks.append(FinalEvaluation())

    class ValidationDeadline:
        def __init__(self, started, seconds):
            self.started, self.seconds = started, seconds

        def __call__(self, input_ids, scores, **kwargs):
            if time.monotonic() - self.started > self.seconds:
                raise TimeoutError(
                    "Валидация превысила лимит времени; частичные метрики не сохраняются"
                )
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    class BalancedTrainer(BestCheckpointTrainerMixin, Seq2SeqTrainer):
        def _determine_best_metric(self, metrics, trial):
            decision = selection.consider(metrics)
            decision.update(step=self.state.global_step, epoch=self.state.epoch)
            with (run_dir / "selection_history.jsonl").open("a") as stream:
                stream.write(json.dumps(decision, ensure_ascii=False) + "\n")
            write_json(selection.state(), run_dir / "selection_state.json")
            if decision["accepted"]:
                self.state.best_global_step = self.state.global_step
                self.state.best_metric = float(selection.version)
            patience = int(cfg.train.get("early_stopping_patience", 0))
            if patience and selection.bad_rounds >= patience:
                self.control.should_training_stop = True
            return decision["accepted"]

        def _save_checkpoint(self, model, trial):
            super()._save_checkpoint(model, trial)
            write_json(
                selection.state(), Path(self.state.best_model_checkpoint) / "selection_state.json"
            )
            link_best_model(run_dir, self.state.best_model_checkpoint)

        def _evaluate(self, trial, ignore_keys_for_eval, skip_scheduler=False):
            self.validation_started = time.monotonic()
            if cfg.train.get("empty_cache_during_eval") and pick_device() == "mps":
                gc.collect()
                torch.mps.synchronize()
                torch.mps.empty_cache()
            return super()._evaluate(trial, ignore_keys_for_eval, skip_scheduler=skip_scheduler)

        def prediction_step(
            self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs
        ):
            seconds = float(cfg.train.get("max_validation_seconds", 0))
            if seconds:
                options = dict(getattr(self, "_gen_kwargs", {}))
                options.update(gen_kwargs)
                options["stopping_criteria"] = list(options.get("stopping_criteria") or []) + [
                    ValidationDeadline(self.validation_started, seconds)
                ]
                gen_kwargs = options
            result = super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
            )
            if cfg.generation.get("cache_implementation") == "static" and hasattr(
                self.model, "_cache"
            ):
                del self.model._cache
            if cfg.train.get("empty_cache_during_eval") and pick_device() == "mps":
                torch.mps.empty_cache()
            return result

        def _get_train_sampler(self, train_dataset=None):
            if cfg.train.get("balance_loss") or cfg.train.get("unique_sampling"):
                from .balanced_sampler import UniqueEpochSampler

                dataset = train_dataset if train_dataset is not None else self.train_dataset
                return UniqueEpochSampler(
                    dataset.rows,
                    seed=int(cfg.seed),
                    audit_path=run_dir / "sampling_audit.jsonl",
                    length_grouping=bool(cfg.train.get("length_grouping")),
                    batch_size=int(cfg.train.batch_size),
                )
            if cfg.train.get("balance_sampler"):
                from .balanced_sampler import BalancedCollectionSampler

                dataset = train_dataset if train_dataset is not None else self.train_dataset
                sampler = BalancedCollectionSampler(
                    dataset.rows, seed=int(cfg.seed), **dict(cfg.train.balance_sampler)
                )
                write_json(
                    {
                        "pool": {k: len(v) for k, v in sampler.buckets.items()},
                        "quota": sampler.quotas,
                    },
                    run_dir / "sampler_plan.json",
                )
                return sampler
            return super()._get_train_sampler(train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            weights = inputs.pop("loss_weights", None)
            if custom_loss:
                from .weighted_loss import regularized_sequence_loss

                forward_inputs = (
                    {k: v for k, v in inputs.items() if k != "labels"}
                    if "decoder_input_ids" in inputs
                    else inputs
                )
                outputs = model(**forward_inputs)
                alpha = float(custom_loss.get("rdrop_alpha", 0.0))
                second = (
                    model(**forward_inputs).logits
                    if alpha and model.training and torch.is_grad_enabled()
                    else None
                )
                loss = regularized_sequence_loss(
                    outputs.logits,
                    inputs["labels"],
                    weights,
                    float(cfg.train.get("label_smoothing", 0.0)),
                    second,
                    alpha,
                )
                return (loss, outputs) if return_outputs else loss
            if weights is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            from .weighted_loss import weighted_sequence_loss

            outputs = model(**inputs)
            loss = weighted_sequence_loss(
                outputs.logits,
                inputs["labels"],
                weights,
                float(cfg.train.get("label_smoothing", 0.0)),
            )
            return (loss, outputs) if return_outputs else loss

    from .weighted_loss import LossWeightCollator

    collator = DataCollatorForSeq2Seq(
        tok,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=cfg.train.get("pad_to_multiple_of"),
    )
    trainer = BalancedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tok,
        data_collator=LossWeightCollator(collator) if cfg.train.get("balance_loss") else collator,
        compute_metrics=compute_metrics if args.predict_with_generate else None,
        callbacks=callbacks,
    )
    if cfg.train.get("balance_loss") or custom_loss:
        trainer.model_accepts_loss_kwargs = False
    if cfg.train.get("evaluate_before_training"):
        trainer.validation_started = time.monotonic()
        baseline = trainer.evaluate()
        write_json(baseline, run_dir / "baseline_validation.json")
        if compare_initial:
            selection.consider(baseline)
            write_json(selection.state(), run_dir / "selection_state.json")
    initial_step = 0
    if cfg.train.get("resume_from_checkpoint"):
        initial_step = json.loads(
            (Path(cfg.train.resume_from_checkpoint) / "trainer_state.json").read_text()
        )["global_step"]
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=cfg.train.get("resume_from_checkpoint"))
    if trainer.state.best_model_checkpoint:
        link_best_model(run_dir, trainer.state.best_model_checkpoint)
    elif compare_initial:
        trainer.state.best_model_checkpoint = str(Path(cfg.model.name).resolve())
        trainer.state.best_metric = float(selection.version)
        trainer._load_best_model()
        link_best_model(run_dir, trainer.state.best_model_checkpoint)
    else:
        final_dir = training_weights(cfg) / "model"
        trainer.save_model(str(final_dir))
        tok.save_pretrained(str(final_dir))
        link_best_model(run_dir, final_dir)
    completed_steps = trainer.state.global_step - initial_step
    current_loss = (
        result.training_loss * trainer.state.global_step / completed_steps
        if completed_steps
        else None
    )
    summary = {
        "train_minutes": round((time.time() - t0) / 60, 1),
        "train_loss": round(current_loss, 4) if current_loss is not None else None,
        "initial_global_step": initial_step,
        "optimizer_steps_completed": completed_steps,
        "best_metric": trainer.state.best_metric,
        "best_metrics": selection.best,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "checkpoint_policy": RULE_NAME,
        "peak_vram_gb_train": peak_vram_gb(),
        "train_examples": tr_stats,
        "device": device_summary(),
        "parameters": parameter_counts,
    }
    write_json(summary, run_dir / "train_summary.json")
    log.info("Обучение завершено: %s", summary)
    if run_test:
        summary["test"] = evaluate_text(cfg, run_dir, split="test", model=trainer.model, tok=tok)
    return summary


def evaluate_text(
    cfg: Config, run_dir: str | Path, split: str = "test", model=None, tok=None
) -> dict:
    run_dir = Path(run_dir)
    if model is None:
        tok, model = load_trained(run_dir)
    rows = read_jsonl(Path(cfg.paths.data_dir) / f"{split}.jsonl")
    gen = cfg.generation
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    preds = generate_texts(
        model,
        tok,
        [r["src"] for r in rows],
        prefix=cfg.model.get("prefix", "") or "",
        batch_size=int(gen.get("batch_size", 32)),
        num_beams=int(gen.get("num_beams", 4)),
        max_new_tokens=int(gen.get("max_new_tokens", 256)),
        max_source_length=int(cfg.model.max_source_length),
    )
    metrics = extended_text_metrics(preds, [r.get("tgt_original", r["tgt"]) for r in rows])
    metrics.update(
        split=split,
        num_beams=int(gen.get("num_beams", 4)),
        seconds=round(time.time() - t0, 1),
        peak_vram_gb_inference=peak_vram_gb(),
    )
    write_predictions(rows, preds, run_dir / f"predictions_{split}.tsv")
    write_json(metrics, run_dir / f"metrics_{split}.json")
    log.info("Метрики на %s: %s", split, metrics)
    return metrics


def write_predictions(rows: list[dict], preds: list[str], path: Path) -> None:
    def esc(x: str) -> str:
        x = str(x).replace("\t", " ").replace("\n", " \\n ")
        return "".join(ch for ch in x if ch.isprintable() or ch == " ")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("id\tsource\treference\tprediction\n")
        for r, p in zip(rows, preds):
            fh.write(
                f"{esc(r['id'])}\t{esc(r.get('src_focus', r.get('src', r.get('image', ''))))}\t{esc(r.get('tgt_original', r['tgt']))}\t{esc(p)}\n"
            )
