#!/usr/bin/env python3
"""Сплошная колляция корпуса с раздельным учётом содержательной вычитки."""
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sumbase.corpus.build import unpack
from sumbase.corpus.collation import PrimaryEditions, assessment_coverage
from sumbase.corpus.translation_pairs import stable
from sumbase.utils import read_jsonl, write_json, write_jsonl


def collate():
    root = REPO / "data/collection"
    output = root / "curation"
    stages = [
        (name, root / "ready/mt_curated" / f"{name}.jsonl")
        for name in ("pool", "valid_pool", "review")
    ]
    stages.append(("parent_review", root / "work/translation_primary/review.jsonl"))
    records = [(stage, row) for stage, path in stages for row in read_jsonl(path)]
    train_ids = {row["id"] for row in read_jsonl(root / "ready/mt_curated/train.jsonl")}
    dev_ids = {row["id"] for row in read_jsonl(root / "ready/mt_curated/valid.jsonl")}
    wanted = {p["document"] for _, row in records for p in row.get("provenance", [])}
    wanted |= {row["document"] for _, row in records if row.get("document")}
    db = sqlite3.connect(f"file:{root / 'corpus.sqlite3'}?mode=ro", uri=True)
    documents = {}
    uids = sorted(wanted)
    for start in range(0, len(uids), 800):
        chunk = uids[start : start + 800]
        for uid, blob in db.execute(
            "SELECT uid,data FROM editions WHERE uid IN (" + ",".join("?" * len(chunk)) + ")", chunk
        ):
            documents[uid] = unpack(blob)
    db.close()
    print(f"Primary documents: {len(documents)}; records: {len(records)}", flush=True)
    editions = PrimaryEditions(root, wanted, documents)
    print("Primary index ready", flush=True)
    decisions = read_jsonl(output / "editorial_decisions.jsonl")
    by_text = defaultdict(list)
    for decision in decisions:
        by_text[decision["text_id"]].append(decision)
    ledger, errors, expert_queue = [], [], []
    stage_positions = Counter()
    for stage, row in records:
        result = editions.check(row)
        stage_positions[stage] += 1
        source, target = row.get("src", row.get("segment", {}).get("src", "")), row.get(
            "tgt", row.get("segment", {}).get("tgt", "")
        )
        key = stable(
            stage
            + ":"
            + str(stage_positions[stage])
            + ":"
            + row.get("id", row.get("document", ""))
            + ":"
            + source
            + ":"
            + target
        )
        entry = {
            "audit_id": key,
            "stage": stage,
            "id": row.get("id"),
            "src": source,
            "tgt": target,
            "dataset_line": stage_positions[stage],
            "provenance": row.get("provenance", []),
            "original_reasons": row.get("review_reasons", []),
            "content_review_case_ids": row.get("curation_decisions", []),
            **result,
        }
        entry["casewise_assessment"] = assessment_coverage(row, by_text)
        entry["training_disposition"] = (
            "candidate_not_expert_certified"
            if stage in {"pool", "valid_pool"}
            else "excluded_from_training"
        )
        ledger.append(entry)
        if (
            stage in {"pool", "valid_pool"}
            and entry["casewise_assessment"]["status"] != "casewise_editorial_assessment"
        ):
            priority = (
                0
                if stage == "pool" and row.get("id") in train_ids
                else 1 if stage == "valid_pool" and row.get("id") in dev_ids else 2
            )
            expert_queue.append(
                {
                    **entry,
                    "priority": priority,
                    "expert_task": "Поштучная проверка лексики, морфологии, восстановления и границ перевода; совпадение с публикацией не подтверждает корректность её интерпретации.",
                }
            )
        elif stage == "review" and set(entry["original_reasons"]) & {
            "philological_review_deferred",
            "parallel_interpretations_in_reference",
            "ambiguous_targets_across_spans",
            "same_span_multiple_editorial_targets",
        }:
            expert_queue.append(
                {
                    **entry,
                    "priority": 3,
                    "expert_task": "Разрешить чтение/интерпретацию; запись остаётся вне обучения до отдельного решения.",
                }
            )
        if stage in {"pool", "valid_pool"} and not result["primary_match"]:
            errors.append(entry)
    write_jsonl(ledger, output / "primary_collation.jsonl")
    write_jsonl(errors, output / "primary_mismatches.jsonl")
    expert_queue.sort(key=lambda row: (row["priority"], row["stage"], row["dataset_line"]))
    write_jsonl(expert_queue, output / "expert_review_queue.jsonl")
    stats = {
        "scope": "Complete primary-text collation, not complete semantic/philological verification",
        "records": len(records),
        "primary_documents": len(documents),
        "by_stage": {},
        "content_review_decisions": len(decisions),
        "content_review_control_fragments": sum(bool(d.get("review_level")) for d in decisions),
        "prepared_primary_mismatches": len(errors),
    }
    stats["expert_queue_records"] = len(expert_queue)
    stats["expert_queue_by_priority"] = dict(Counter(row["priority"] for row in expert_queue))
    stats["complete_philological_review"] = False
    for stage, _ in stages:
        rows = [r for r in ledger if r["stage"] == stage]
        stats["by_stage"][stage] = {
            "records": len(rows),
            "primary_match": sum(r["primary_match"] for r in rows),
            "issues": dict(Counter(x for r in rows for x in r["issues"])),
            "casewise_assessment": dict(Counter(r["casewise_assessment"]["status"] for r in rows)),
        }
    write_json(stats, output / "collation_stats.json")
    report = REPO / "runs/dataset_curation"
    with (report / "review_coverage.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Выборка",
                "Записей",
                "Совпали с публикацией",
                "Полностью охвачены поштучными редакторскими решениями",
                "Частично",
                "Нет поштучной вычитки",
            ]
        )
        for stage, counts in stats["by_stage"].items():
            coverage = counts["casewise_assessment"]
            writer.writerow(
                [
                    stage,
                    counts["records"],
                    counts["primary_match"],
                    coverage.get("casewise_editorial_assessment", 0),
                    coverage.get("partly_casewise_assessed", 0),
                    coverage.get("not_individually_assessed", 0),
                ]
            )
    prepared = [row for row in ledger if row["stage"] in {"pool", "valid_pool"}]
    full = sum(
        row["casewise_assessment"]["status"] == "casewise_editorial_assessment" for row in prepared
    )
    (report / "review_status.txt").write_text(
        f"Сверка первоисточников: {len(records)} записей, {len(documents)} документов.\n"
        f"Подготовленные пары: {len(prepared)}; несовпадений с источником: {len(errors)}.\n"
        f"Поштучными редакторскими решениями полностью охвачено {full} подготовленных единиц.\n"
        f"Контрольных содержательных разборов: {stats['content_review_control_fragments']}.\n"
        "Полная филологическая вычитка НЕ завершена. Автоматическая колляция не заверяет смысл перевода.\n"
        f"Очередь для специалиста: {len(expert_queue)} записей; дубликаты из разных стадий могут повторяться.\n"
        "Обучение не запускалось.\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    collate()
