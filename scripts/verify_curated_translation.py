#!/usr/bin/env python3
"""Проверка готовых пар без загрузки модели и обучения."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from transformers import ByT5Tokenizer

from sumbase.corpus.holdout import overlap
from sumbase.corpus.philology import epoch_order, reviewed_candidates
from sumbase.corpus.translation_pairs import Protection
from sumbase.utils import read_jsonl, write_json


def verify():
    root = REPO / "data/collection"
    folder = root / "ready/mt_curated"
    stats = json.loads((folder / "stats.json").read_text())
    splits = {name: read_jsonl(folder / f"{name}.jsonl") for name in stats["files"]}
    for name, rows in splits.items():
        assert len(rows) == stats["sizes"][name] == len({row["id"] for row in rows})
        assert (
            hashlib.sha256((folder / f"{name}.jsonl").read_bytes()).hexdigest()
            == stats["files"][name]
        )
        assert all(
            row["src_bytes"] == len(row["src"].encode())
            and row["tgt_bytes"] == len(row["tgt"].encode())
            for row in rows
        )
        occurrences = defaultdict(set)
        for row in rows:
            assert row["tgt"] in row["references"]
            for prov in row["provenance"]:
                for line in prov["line_ids"]:
                    occurrences[(prov["document"], line)].add(row["id"])
        assert all(len(ids) == 1 for ids in occurrences.values()), name
    for field in ("group_ids", "document_ids", "identity_aliases"):
        assert not {v for row in splits["pool"] for v in row[field]} & {
            v for row in splits["valid_pool"] for v in row[field]
        }
    assert not any(overlap(splits["pool"], splits["valid_pool"]).values())
    guard = Protection(splits["valid_pool"])
    assert not any(guard.reason(row) for row in splits["pool"])
    tokenizer = ByT5Tokenizer()
    limits = {}
    for name in ("train", "valid"):
        rows = splits[name]
        assert sum(row["training_tier"] == "auxiliary" for row in rows) / len(rows) <= 0.15
        cap = 40 if name == "train" else 8
        assert max(Counter(row["context_document"] for row in rows).values()) <= cap
        assert max(Counter(g for row in rows for g in row["group_ids"]).values()) <= cap
        src = tokenizer(
            ["translate Sumerian to English: " + row["src"] for row in rows], truncation=False
        )["input_ids"]
        tgt = tokenizer(text_target=[row["tgt"] for row in rows], truncation=False)["input_ids"]
        assert max(map(len, src)) <= 512 and max(map(len, tgt)) <= 768
        limits[name] = {
            "max_source_tokens": max(map(len, src)),
            "max_target_tokens": max(map(len, tgt)),
        }
    for name, digest in stats["historical_evaluation_unchanged"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    if stats.get("training_review_release"):
        release_path = root / "curation/train_release.jsonl"
        assert (
            hashlib.sha256(release_path.read_bytes()).hexdigest()
            == stats["training_review_release"]["manifest_sha256"]
        )
        released = reviewed_candidates(
            splits["train"],
            read_jsonl(release_path),
            read_jsonl(root / "curation/editorial_decisions.jsonl"),
        )
        assert len(released) == len(splits["train"])
    for epoch in range(3):
        assert sorted(epoch_order(splits["train"], epoch=epoch)) == list(
            range(len(splits["train"]))
        )
    assert not any(
        row["provenance"][0]["text_id"] in {"P272899", "P273823"} for row in splits["pool"]
    )
    retained = {
        p["source_span_correction_case"]
        for row in splits["pool"] + splits["valid_pool"]
        for p in row["provenance"]
        if p.get("source_span_correction_case")
    }
    result = {
        "checks": "passed",
        "source_line_reuse_within_split": 0,
        "identity_overlap": 0,
        "byt5_truncation_required": 0,
        "max_occurrences_per_epoch": 1,
        "retained_span_corrections": len(retained),
        "token_limits": limits,
    }
    write_json(result, folder / "verification.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    verify()
