#!/usr/bin/env python3
"""Новые метрики по готовым предсказаниям без повторного запуска моделей."""
import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sumbase.metrics import text_metrics, translation_diagnostics
from sumbase.utils import read_jsonl

ROOT = REPO / "legacy/training/metric_refresh"
SOURCES = [("test_and_extra3", "test_comparison"), ("test_and_extra10", "test_after15")]
DEFINITIONS = [
    ("accuracy", "0..100", "Полное совпадение строки после strip; совпадает с exact_match."),
    (
        "token_precision_micro",
        "0..100",
        "Совпавшие слова / предсказанные слова; повторы учитываются мультимножествами внутри каждой пары.",
    ),
    ("token_recall_micro", "0..100", "Совпавшие слова / слова эталона."),
    (
        "token_f1_micro",
        "0..100",
        "Гармоническое среднее token precision и recall по общим счётчикам всех пар.",
    ),
    (
        "token_f1_macro_types",
        "0..100",
        "Средний F1 по типам слов; каждый тип имеет равный вес. Порядок слов не учитывается.",
    ),
    (
        "token_f1_macro_examples",
        "0..100",
        "Средний F1 по парам переводов; каждая строка имеет равный вес.",
    ),
    (
        "aligned_token_accuracy",
        "0..100",
        "Совпавшие токены / колонки минимального редакционного выравнивания; вставки и пропуски штрафуются.",
    ),
    ("wer", "0..infinity", "100 * (замены + вставки + удаления слов) / число слов эталона."),
    (
        "tokenization",
        "SacreBLEU 13a",
        "Регистр и пунктуация сохраняются; лемматизация и удаление артиклей не применяются.",
    ),
    (
        "roc_auc",
        "N/A",
        "Нет целевых классов качества перевода и вероятностных оценок; по одним строкам ROC-AUC не определяется.",
    ),
    (
        "interpretation",
        "diagnostic",
        "Совпадение слов с одним эталоном не заменяет оценку смысла и допустимых парафразов.",
    ),
]


def atomic_csv(path, rows, keys=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def refresh_tests():
    count = 0
    for technical, human in SOURCES:
        root = REPO / "legacy/training" / technical / "evaluations"
        results = []
        for metrics_file in sorted(root.glob("*.metrics.json")):
            label = metrics_file.name.removesuffix(".metrics.json")
            records = read_jsonl(root / f"{label}.jsonl")
            old = json.loads(metrics_file.read_text())
            assert len(records) == len({r["id"] for r in records}) == old["n"]
            predictions, references = [r["prediction"] for r in records], [
                r["tgt"] for r in records
            ]
            core = text_metrics(predictions, references)
            assert all(core[key] == old[key] for key in core)
            extra = translation_diagnostics(predictions, references)
            assert extra["accuracy"] == core["exact_match"]
            (root / f"{label}.diagnostics.json").write_text(json.dumps(extra, indent=2))
            results.append({"model": label, "n": len(records), **extra, "roc_auc": "N/A"})
        if results:
            atomic_csv(REPO / "runs" / human / "classification_metrics.csv", results)
        count += len(results)
    return count


def refresh_epochs():
    path = REPO / "runs/batch8_plus10/epoch_metrics.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    valid = read_jsonl(REPO / "data/collection/work/historical_translation/valid.jsonl")
    for row in rows:
        step = int(row["step"])
        checkpoint = REPO / row["checkpoint"]
        records = read_jsonl(checkpoint.parent.parent / f"validation_step_{step}.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in valid]
        assert all(r["tgt"] == v["tgt"] for r, v in zip(records, valid))
        predictions, references = [r["prediction"] for r in records], [r["tgt"] for r in valid]
        core = text_metrics(predictions, references)
        assert core["bleu"] == float(row["BLEU"]) and core["chrf"] == float(row["chrF"])
        row.update(translation_diagnostics(predictions, references))
    status = json.loads(
        (REPO / "legacy/training/translation_native_plus10/status.json").read_text()
    )
    target = (
        path
        if status["phase"] == "complete"
        else path.with_name("epoch_classification_metrics.csv")
    )
    atomic_csv(target, rows)
    return len(rows)


def refresh():
    ROOT.mkdir(parents=True, exist_ok=True)
    atomic_csv(
        REPO / "runs/metric_definitions.csv",
        [dict(zip(("metric", "scale", "definition"), row)) for row in DEFINITIONS],
    )
    return {
        "test_models_updated": refresh_tests(),
        "epoch_rows_updated": refresh_epochs(),
        "roc_auc": "not_applicable",
        "new_model_runs": 0,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.launch:
        with (ROOT / "refresh.log").open("a") as stream:
            process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--watch"],
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"pid": process.pid}))
        return
    while True:
        result = refresh()
        source = json.loads((REPO / "legacy/training/test_and_extra10/status.json").read_text())
        result["phase"] = "watching" if args.watch and source["phase"] == "running" else "complete"
        (ROOT / "status.json").write_text(json.dumps(result, indent=2))
        if not args.watch or source["phase"] != "running":
            print(json.dumps(result))
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
