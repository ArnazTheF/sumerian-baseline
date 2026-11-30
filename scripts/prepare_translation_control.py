#!/usr/bin/env python3
"""Сбалансированная обучающая выборка и фиксированный val для пилота."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sumbase.corpus.acquire import checksum, dump
from sumbase.corpus.holdout import overlap
from sumbase.metrics import text_metrics
from sumbase.utils import read_jsonl, write_jsonl


def stable(value):
    return hashlib.sha256(("control:42:" + value).encode()).hexdigest()


def fair_take(rows, count):
    buckets = defaultdict(list)
    for row in rows:
        buckets["|".join(sorted(row.get("group_ids", []))) or row["id"]].append(row)
    queue = deque(
        deque(sorted(members, key=lambda r: stable(r["id"])))
        for _, members in sorted(buckets.items(), key=lambda pair: stable(pair[0]))
    )
    chosen = []
    while queue and len(chosen) < count:
        members = queue.popleft()
        chosen.append(members.popleft())
        if members:
            queue.append(members)
    return chosen


def quality_reason(row):
    if re.fullmatch(r"\s*\(?random signs\??\)?[.!]?\s*", row["tgt"], re.I):
        return "editorial_only_target"
    tokens = re.findall(r"[a-zA-Z]+", row["src"])
    if not any(token.lower() != "x" for token in tokens):
        return "no_readable_source"
    return None


def prepare():
    source = REPO / "data/collection/ready/mt_source_holdout"
    old = REPO / "legacy/training/translation_source_holdout"
    output = REPO / "data/collection/ready/mt_balanced_control"
    output.mkdir(exist_ok=True)
    if (output / "stats.json").exists():
        raise FileExistsError("Контрольная выборка уже зафиксирована")
    train = read_jsonl(source / "train.jsonl")
    valid = read_jsonl(old / "prepared/valid.jsonl")
    by_source = defaultdict(list)
    excluded = []
    for row in train:
        reason = quality_reason(row)
        if reason:
            excluded.append({"id": row["id"], "reason": reason})
        else:
            by_source[row["sources"][0]].append(row)
    balanced = [row for _, members in sorted(by_source.items()) for row in fair_take(members, 400)]
    val_buckets = defaultdict(list)
    for row in valid:
        val_buckets[row["sources"][0]].append(row)
    quotas = {key: 1 for key in val_buckets}
    remaining = 128 - len(quotas)
    available = sum(len(rows) - 1 for rows in val_buckets.values())
    fractions = {}
    for key, members in val_buckets.items():
        whole, rest = divmod(remaining * (len(members) - 1), available)
        quotas[key] += whole
        fractions[key] = rest
    for key in sorted(quotas, key=lambda key: (-fractions[key], key))[: 128 - sum(quotas.values())]:
        quotas[key] += 1
    chosen_valid = [
        row
        for key, members in sorted(val_buckets.items())
        for row in fair_take(members, quotas[key])
    ]
    assert len(chosen_valid) == 128
    assert len({r["id"] for r in balanced}) == len(balanced)
    assert not any(overlap(balanced, chosen_valid).values())
    write_jsonl(balanced, output / "train.jsonl")
    write_jsonl(chosen_valid, output / "valid.jsonl")
    write_jsonl(excluded, output / "excluded.jsonl")
    stats = {
        "seed": 42,
        "maximum_per_collection": 400,
        "validation_size": 128,
        "test_not_loaded": True,
        "protected_test_sha256": json.loads((source / "stats.json").read_text())["files"]["test"],
        "input_sha256": {
            "train": checksum(source / "train.jsonl"),
            "valid": checksum(old / "prepared/valid.jsonl"),
        },
        "files": {name: checksum(output / f"{name}.jsonl") for name in ("train", "valid")},
        "original_train_size": len(train),
        "balanced_train_size": len(balanced),
        "before": dict(Counter(r["sources"][0] for r in train)),
        "after": dict(Counter(r["sources"][0] for r in balanced)),
        "valid_by_source": dict(Counter(r["sources"][0] for r in chosen_valid)),
        "excluded": dict(Counter(r["reason"] for r in excluded)),
    }
    dump(output / "stats.json", stats)
    cached = {
        r["id"]: r
        for r in read_jsonl(REPO / "legacy/technical_runs/new_data/mt/predictions.jsonl")
        if r.get("cohort") == "external" and r.get("status") == "ok"
    }
    assert all(
        (cached[r["id"]]["src"], cached[r["id"]]["tgt"]) == (r["src"], r["tgt"]) for r in valid
    )
    full_metrics = text_metrics(
        [cached[r["id"]]["prediction"] for r in valid], [r["tgt"] for r in valid]
    )
    dump(
        REPO / "legacy/controlled_translation/base_validation_verified_cache.json",
        {
            "origin": "verified_saved_predictions",
            "n": len(valid),
            "metrics": full_metrics,
            "cache_sha256": checksum(REPO / "legacy/technical_runs/new_data/mt/predictions.jsonl"),
        },
    )
    human = REPO / "runs/controlled_translation"
    with (human / "dataset_balance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["collection", "before", "after"])
        for key in sorted(stats["before"]):
            writer.writerow([key, stats["before"][key], stats["after"].get(key, 0)])
    print(
        json.dumps(
            {"data": stats, "base_validation_full_cache": full_metrics},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    prepare()
