#!/usr/bin/env python3
"""Ограничение крупных коллекций без размножения малых."""
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from prepare_translation_control import fair_take

from sumbase.corpus.acquire import checksum
from sumbase.corpus.holdout import overlap
from sumbase.corpus.parsers import fingerprint
from sumbase.utils import read_jsonl, write_json, write_jsonl


def prepare():
    source = REPO / "data/collection/ready/mt_native_control"
    output = REPO / "data/collection/ready/mt_small_balanced"
    if (output / "stats.json").exists():
        stats = json.loads((output / "stats.json").read_text())
        for split, digest in stats["files"].items():
            assert checksum(output / f"{split}.jsonl") == digest
        return stats
    output.mkdir(exist_ok=True)
    original = read_jsonl(source / "train.jsonl")
    buckets = defaultdict(list)
    for row in original:
        buckets[row["sources"][0]].append(row)
    train = [r for key, rows in sorted(buckets.items()) for r in fair_take(rows, 2000)]
    assert (
        len(train) == len({r["id"] for r in train}) == len({fingerprint(r["src"]) for r in train})
    )
    for split in ("valid", "confirm"):
        assert not any(overlap(train, read_jsonl(source / f"{split}.jsonl")).values())
        shutil.copyfile(source / f"{split}.jsonl", output / f"{split}.jsonl")
    write_jsonl(train, output / "train.jsonl")
    parent = json.loads((source / "stats.json").read_text())
    stats = {
        "test_not_loaded": True,
        "protected_test_sha256": parent["protected_test_sha256"],
        "format": parent["format"],
        "max_pairs_per_collection": 2000,
        "input_sha256": {
            "train": checksum(source / "train.jsonl"),
            "manifest": checksum(source / "stats.json"),
        },
        "sizes": {
            "train": len(train),
            "valid": parent["sizes"]["valid"],
            "confirm": parent["sizes"]["confirm"],
        },
        "before": dict(Counter(r["sources"][0] for r in original)),
        "after": dict(Counter(r["sources"][0] for r in train)),
        "files": {
            split: checksum(output / f"{split}.jsonl") for split in ("train", "valid", "confirm")
        },
    }
    write_json(stats, output / "stats.json")
    return stats


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
