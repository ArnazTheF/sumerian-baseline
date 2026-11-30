#!/usr/bin/env python3
"""Исходный формат перевода и раздельные подвыборки валидации."""
import hashlib
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from prepare_translation_control import fair_take
from transformers import AutoTokenizer

from sumbase.corpus.acquire import checksum
from sumbase.corpus.build import UnionFind
from sumbase.corpus.holdout import NearIndex, overlap
from sumbase.corpus.parsers import loose_fingerprint
from sumbase.text_features import quality_flags
from sumbase.utils import read_jsonl, write_json, write_jsonl


def stable(value):
    return hashlib.sha256(("native:42:" + value).encode()).hexdigest()


def partition_validation(rows):
    union = UnionFind()
    for row in rows:
        keys = ["g:" + g for g in row["group_ids"]]
        keys += ["d:" + p["document"] for p in row["provenance"] if p.get("document")]
        keys += ["s:" + loose_fingerprint(row["src"])]
        for key in keys[1:]:
            union.union(keys[0], key)
    components = defaultdict(list)
    for row in rows:
        components[union.find("g:" + row["group_ids"][0])].append(row)
    ordered = sorted(components, key=stable)
    confirmation_groups = set(ordered[: max(1, len(ordered) // 5)])
    tune = [
        r for key, members in components.items() if key not in confirmation_groups for r in members
    ]
    confirm = [
        r for key, members in components.items() if key in confirmation_groups for r in members
    ]
    return tune, confirm


def source_fair_take(rows, count):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["sources"][0]].append(row)
    queues = {key: deque(fair_take(members, len(members))) for key, members in buckets.items()}
    chosen = []
    while len(chosen) < count and any(queues.values()):
        for key in sorted(queues):
            if queues[key] and len(chosen) < count:
                chosen.append(queues[key].popleft())
    return chosen


def prepare():
    source = REPO / "data/collection/ready/mt_full_features"
    output = REPO / "data/collection/ready/mt_native_control"
    if (output / "stats.json").exists():
        stats = json.loads((output / "stats.json").read_text())
        for name, digest in stats["files"].items():
            assert checksum(output / f"{name}.jsonl") == digest
        return stats
    output.mkdir(exist_ok=True)
    train = [
        {**r, "src": r["src_focus"], "tgt": r["tgt_original"]}
        for r in read_jsonl(source / "train.jsonl")
    ]
    raw_validation = REPO / "legacy/training/translation_source_holdout/prepared/valid.jsonl"
    raw = read_jsonl(raw_validation)
    tokenizer = AutoTokenizer.from_pretrained(
        "praeclarum/cuneiform",
        local_files_only=True,
        revision="02d6e0940c949f88c70ac3e49dbbf072cf645b92",
    )
    eligible, excluded = [], []
    for row in raw:
        flags = [x for x in quality_flags(row) if x != "editorial_commentary_review"]
        src_len = len(
            tokenizer("translate Sumerian to English: " + row["src"], verbose=False)["input_ids"]
        )
        tgt_len = len(tokenizer(text_target=row["tgt"], verbose=False)["input_ids"])
        if src_len > 512 or tgt_len > 256:
            flags.append("native_token_limit")
        if flags:
            excluded.append({"id": row["id"], "reasons": flags})
        else:
            eligible.append({**row, "src_focus": row["src"], "tgt_original": row["tgt"]})
    candidates, confirmation = partition_validation(eligible)
    valid = source_fair_take(candidates, 512)
    assert len(valid) == 512 and confirmation
    index = NearIndex(valid)
    confirm = [r for r in confirmation if not index.match(r)]
    assert confirm
    for a, b in ((train, valid), (train, confirm), (valid, confirm)):
        assert not any(overlap(a, b).values())
    for name, rows in (("train", train), ("valid", valid), ("confirm", confirm)):
        write_jsonl(rows, output / f"{name}.jsonl")
    write_jsonl(excluded, output / "excluded.jsonl")
    stats = {
        "test_not_loaded": True,
        "protected_test_sha256": json.loads((source / "stats.json").read_text())[
            "protected_test_sha256"
        ],
        "format": "original_source_and_english_target_no_feature_tokens_or_unicode_codec",
        "validation_policy": "group_document_and_input_components; 20 percent components for secondary validation; no test access",
        "confirmation_note": "historical validation pool, not an unseen external test",
        "files": {
            name: checksum(output / f"{name}.jsonl") for name in ("train", "valid", "confirm")
        },
        "input_sha256": {
            "train": checksum(source / "train.jsonl"),
            "valid": checksum(raw_validation),
        },
        "sizes": {"train": len(train), "valid": len(valid), "confirm": len(confirm)},
        "valid_collections": dict(Counter(r["sources"][0] for r in valid)),
        "confirm_collections": dict(Counter(r["sources"][0] for r in confirm)),
        "excluded": len(excluded),
        "confirmation_near_duplicates_excluded": len(confirmation) - len(confirm),
    }
    write_json(stats, output / "stats.json")
    return stats


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
