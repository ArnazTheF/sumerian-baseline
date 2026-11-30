#!/usr/bin/env python3
"""Полный обучающий пул с контекстом и аудитом эталонов."""
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from prepare_translation_control import fair_take
from transformers import AutoTokenizer

from sumbase.balanced_sampler import BalancedCollectionSampler
from sumbase.corpus.acquire import checksum, dump
from sumbase.corpus.holdout import overlap
from sumbase.corpus.parsers import fingerprint
from sumbase.line_context import ContextLookup
from sumbase.text_features import encode_plain, make_spec, quality_flags, render
from sumbase.utils import read_jsonl, write_jsonl


def main():
    original = REPO / "data/collection/ready/mt_source_holdout"
    output = REPO / "data/collection/ready/mt_full_features"
    human = REPO / "runs/full_finetuning"
    output.mkdir(exist_ok=True)
    human.mkdir(exist_ok=True)
    if (output / "stats.json").exists():
        raise FileExistsError("Выборка уже зафиксирована")
    raw = {
        "train": read_jsonl(original / "train.jsonl"),
        "valid": read_jsonl(
            REPO / "legacy/training/translation_source_holdout/prepared/valid.jsonl"
        ),
    }
    clean, quarantine, review = {}, [], []
    for split, rows in raw.items():
        clean[split] = []
        for row in rows:
            flags = quality_flags(row)
            hard = [flag for flag in flags if flag != "editorial_commentary_review"]
            if hard:
                quarantine.append({**row, "split": split, "reasons": hard})
            else:
                clean[split].append(row)
                if flags:
                    review.append({**row, "split": split, "reasons": flags})
    tokenizer = AutoTokenizer.from_pretrained(
        "praeclarum/cuneiform",
        local_files_only=True,
        revision="02d6e0940c949f88c70ac3e49dbbf072cf645b92",
    )
    spec = make_spec(clean["train"], tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": spec["special_tokens"]})
    connection = sqlite3.connect(
        f"file:{REPO / 'data/collection/corpus.sqlite3'}?mode=ro", uri=True
    )
    lookup = ContextLookup(connection)
    ready = {}
    for split, rows in clean.items():
        ready[split] = []
        other = {fingerprint(r["src"]) for r in clean["valid" if split == "train" else "train"]}
        for row in rows:
            enriched = {
                **row,
                "src_focus": row["src"],
                "tgt_original": row["tgt"],
                **lookup.get(row),
            }
            for field in ("context_previous", "context_next"):
                if fingerprint(enriched.get(field, "")) in other:
                    enriched.pop(field, None)
            try:
                enriched["src"] = render(enriched, tokenizer, spec)
                enriched["tgt"] = encode_plain(row["tgt"], spec)
                if len(tokenizer(text_target=enriched["tgt"], verbose=False)["input_ids"]) > 256:
                    raise ValueError("encoded_target_exceeds_model_limit")
            except ValueError as error:
                quarantine.append({**row, "split": split, "reasons": [str(error)]})
                continue
            ready[split].append(enriched)
        print(split, len(ready[split]), flush=True)
    connection.close()
    buckets = defaultdict(list)
    for row in ready["valid"]:
        buckets[row["sources"][0]].append(row)
    quotas = {key: 1 for key in buckets}
    remaining = 128 - len(buckets)
    total = sum(len(rows) - 1 for rows in buckets.values())
    fractions = {}
    for key, rows in buckets.items():
        whole, rest = divmod(remaining * (len(rows) - 1), total)
        quotas[key] += whole
        fractions[key] = rest
    for key in sorted(quotas, key=lambda k: (-fractions[k], k))[: 128 - sum(quotas.values())]:
        quotas[key] += 1
    ready["valid"] = [
        row for key, rows in sorted(buckets.items()) for row in fair_take(rows, quotas[key])
    ]
    assert len(ready["valid"]) == 128
    assert not any(overlap(ready["train"], ready["valid"]).values())
    sampler = BalancedCollectionSampler(ready["train"])
    for split, rows in ready.items():
        write_jsonl(rows, output / f"{split}.jsonl")
    write_jsonl(quarantine, output / "quarantine.jsonl")
    write_jsonl(review, output / "reference_review.jsonl")
    dump(output / "feature_spec.json", spec)
    dump(output / "validation_ids.json", [r["id"] for r in ready["valid"]])
    stats = {
        "test_not_loaded": True,
        "protected_test_sha256": json.loads((original / "stats.json").read_text())["files"]["test"],
        "files": {split: checksum(output / f"{split}.jsonl") for split in ready},
        "feature_spec_sha256": checksum(output / "feature_spec.json"),
        "input_sha256": {
            "train": checksum(original / "train.jsonl"),
            "valid": checksum(
                REPO / "legacy/training/translation_source_holdout/prepared/valid.jsonl"
            ),
        },
        "sizes": {split: len(rows) for split, rows in ready.items()},
        "quarantine": dict(Counter(reason for row in quarantine for reason in row["reasons"])),
        "reference_review_only": len(review),
        "lexicon_entries": len(spec["lexicon"]),
        "context_in_model_input": {
            split: sum("<PREV>" in row["src"] or "<NEXT>" in row["src"] for row in rows)
            for split, rows in ready.items()
        },
        "sampler_quotas_per_epoch": sampler.quotas,
        "sampler_pool": {k: len(v) for k, v in sampler.buckets.items()},
    }
    dump(output / "stats.json", stats)
    with (human / "dataset.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["collection", "unique_train_pairs", "samples_per_epoch"])
        for key in sorted(sampler.buckets):
            writer.writerow([key, len(sampler.buckets[key]), sampler.quotas[key]])
    with (human / "reference_filter.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reason", "excluded_pairs"])
        writer.writerows(sorted(stats["quarantine"].items()))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
