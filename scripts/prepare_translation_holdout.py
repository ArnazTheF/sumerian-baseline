#!/usr/bin/env python3
"""Подготовка val из прежнего теста и отдельного теста по коллекциям."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sumbase.corpus.acquire import checksum, dump
from sumbase.corpus.holdout import build_source_holdout, groups
from sumbase.normalize import to_cdli_ascii
from sumbase.utils import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "data/collection")
    parser.add_argument(
        "--output", type=Path, default=REPO / "data/collection/ready/mt_source_holdout"
    )
    parser.add_argument(
        "--prior-run", type=Path, default=REPO / "legacy/training/translation_2026-11-20"
    )
    args = parser.parse_args()
    heldout_sources = {"etcsl", "oracc/etcsri", "oracc/epsd2/royal"}
    paths = {
        "train": args.root / "ready/mt/train.jsonl",
        "validation_pool": args.root / "ready/mt/test.jsonl",
        "test_pool": args.root / "exports/mt/test.jsonl",
    }
    pools = {key: read_jsonl(path) for key, path in paths.items()}
    previous_paths = [
        args.prior_run / f"prepared/{name}.jsonl" for name in ("train", "valid", "test")
    ]
    previous_paths += [
        path
        for name in ("train", "valid", "test")
        if (path := REPO / f"data/lite/mt/{name}.jsonl").exists()
    ]
    manifest_path = args.output / "stats.json"
    if manifest_path.exists():
        frozen = json.loads(manifest_path.read_text())
        if frozen.get("frozen_test"):
            actual_inputs = {key: checksum(path) for key, path in paths.items()}
            actual_previous = {
                str(path.relative_to(REPO)): checksum(path) for path in previous_paths
            }
            actual_files = {
                name: checksum(args.output / f"{name}.jsonl") for name in ("train", "valid", "test")
            }
            if (
                actual_inputs != frozen["input_sha256"]
                or actual_previous != frozen["previous_run_sha256"]
                or actual_files != frozen["files"]
            ):
                raise ValueError("Зафиксированная выборка изменилась; используйте другой --output")
            print(
                json.dumps(
                    {"frozen_test": True, "splits": frozen["splits"], "audit": frozen["audit"]},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
    prior_seen = [row for path in previous_paths for row in read_jsonl(path)]
    placeholders = ",".join("?" for _ in heldout_sources)
    with sqlite3.connect(f"file:{args.root / 'corpus.sqlite3'}?mode=ro", uri=True) as db:
        heldout_groups = {
            r[0]
            for r in db.execute(
                f"SELECT DISTINCT group_id FROM editions WHERE source IN ({placeholders})",
                sorted(heldout_sources),
            )
        }
    splits, audit, excluded = build_source_holdout(
        pools["train"],
        pools["validation_pool"],
        pools["test_pool"],
        prior_seen,
        heldout_sources,
        heldout_groups,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        for row in rows:
            row.setdefault("src_original", row["src"])
            row["src"] = to_cdli_ascii(row["src_original"])
            row["previous_partition"] = row.get("split")
            row["split"] = name
            row["split_protocol"] = "source_holdout_v1"
        write_jsonl(rows, args.output / f"{name}.jsonl")
    write_jsonl(excluded, args.output / "excluded.jsonl")
    counts = {
        name: {
            "rows": len(rows),
            "groups": len(groups(rows)),
            "by_source": dict(Counter(source for row in rows for source in row["sources"])),
        }
        for name, rows in splits.items()
    }
    receipts = []
    for relative in ("etcsl/mirror.zip", "oracc/etcsri.zip"):
        raw = args.root / "raw" / relative
        receipt = json.loads(raw.with_name(raw.name + ".receipt.json").read_text())
        if checksum(raw) != receipt["sha256"]:
            raise ValueError(f"Повреждён исходный архив: {raw}")
        receipts.append({key: receipt[key] for key in ("url", "sha256", "downloaded_at")})
    stats = {
        "protocol": "source_holdout_v1",
        "frozen_test": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "validation_origin": "previous_external_test_except_test_collections",
        "test_origin": "previously_unused_canonical_holdout_ETCSL_ETCSRI",
        "test_collections_excluded_from_train_and_validation": sorted(heldout_sources),
        "download_required": False,
        "raw_sources": receipts,
        "input_sha256": {key: checksum(path) for key, path in paths.items()},
        "previous_run_sha256": {
            str(path.relative_to(REPO)): checksum(path) for path in previous_paths
        },
        "splits": counts,
        "audit": audit,
        "excluded": dict(Counter(f"{r['stage']}:{r['reason']}" for r in excluded)),
        "files": {name: checksum(args.output / f"{name}.jsonl") for name in splits},
        "limitations": [
            "Unknown exposure during base-model pretraining.",
            "Near-duplicate screening is heuristic.",
            "Test sources and works are separate from validation; genre shift remains.",
        ],
    }
    dump(args.output / "stats.json", stats)
    for name in ("valid", "test"):
        with (args.output / f"{name}.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["id", "collections", "input", "reference", "urls"])
            for row in splits[name]:
                writer.writerow(
                    [
                        row["id"],
                        ";".join(row["sources"]),
                        row["src"],
                        row["tgt"],
                        ";".join(sorted({p["url"] for p in row["provenance"] if p.get("url")})),
                    ]
                )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "splits": counts,
                "excluded": stats["excluded"],
                "audit": audit,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
