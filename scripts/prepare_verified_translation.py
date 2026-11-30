#!/usr/bin/env python3
"""Пересборка перевода из первичных выравниваний без запуска обучения."""
import csv
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sumbase.corpus.acquire import checksum
from sumbase.corpus.build import unpack
from sumbase.corpus.holdout import overlap
from sumbase.corpus.parsers import atf_documents, fingerprint, oracc_html_segments
from sumbase.corpus.translation_pairs import (
    HELDOUT_SOURCES,
    Protection,
    balanced_view,
    make_pair,
    merge_pairs,
    pair_flags,
    split_components,
    stable,
)
from sumbase.normalize import to_cdli_ascii
from sumbase.utils import read_jsonl, write_json, write_jsonl


def prepare(root=REPO / "data/collection", output=None, report=None):
    output = output or root / "work/translation_primary"
    report = report or REPO / "runs/dataset_rebuild"
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f"file:{root / 'corpus.sqlite3'}?mode=ro", uri=True)
    protected_paths = [
        root / "work/historical_translation" / f"{name}.jsonl" for name in ("valid", "confirm")
    ]
    protected_paths.append(root / "ready/mt_test/test.jsonl")
    protected = [row for path in protected_paths for row in read_jsonl(path)]
    protected_hashes = {str(p.relative_to(root)): checksum(p) for p in protected_paths}
    held_groups = {
        row[0]
        for row in db.execute(
            "SELECT DISTINCT group_id FROM editions WHERE source IN (?,?,?)",
            tuple(sorted(HELDOUT_SOURCES)),
        )
    }
    held_groups |= {g for row in protected for g in row["group_ids"]}
    aliases, protected_docs = set(), set()
    group_list = sorted(held_groups)
    for start in range(0, len(group_list), 800):
        chunk = group_list[start : start + 800]
        query = (
            "SELECT e.uid,i.alias FROM editions e JOIN identities i ON i.uid=e.uid WHERE e.group_id IN ("
            + ",".join("?" * len(chunk))
            + ")"
        )
        for uid, alias in db.execute(query, chunk):
            protected_docs.add(uid)
            aliases.add(alias)
    protection = Protection(protected, aliases, held_groups, protected_docs)
    docs = {}
    for uid, group, blob in db.execute(
        "SELECT uid,group_id,data FROM editions WHERE uid IN (SELECT DISTINCT doc_uid FROM segments WHERE source!='mtaac_pairs')"
    ):
        docs[uid] = (group, unpack(blob))
    for uid, alias in db.execute(
        "SELECT uid,alias FROM identities WHERE uid IN (SELECT DISTINCT doc_uid FROM segments WHERE source!='mtaac_pairs')"
    ):
        if not alias.startswith("text:"):
            docs[uid][1].setdefault("aliases", []).append(alias)
    rejected, blocked, rows, counts = [], [], [], Counter()
    primary_targets = defaultdict(dict)
    html_receipts = {}

    def target_key(text):
        return re.sub(r"[^\w]", "", text.casefold())

    def ingest(record, segments, group):
        for segment in segments:
            counts["primary_segments"] += 1
            if segment.get("target_lang", "en") != "en":
                rejected.append(
                    {
                        "document": record["uid"],
                        "segment": segment,
                        "review_reasons": ["target_not_english"],
                    }
                )
                continue
            try:
                row = make_pair(record, segment, group)
            except ValueError as exc:
                rejected.append(
                    {"document": record["uid"], "segment": segment, "review_reasons": [str(exc)]}
                )
                continue
            flags = pair_flags(row)
            if flags:
                rejected.append({**row, "review_reasons": flags})
                continue
            row["src_ascii"] = to_cdli_ascii(row["src"])
            row["pretraining_exposure"] = "not_certified_unseen"
            reason = protection.reason(row)
            primary_targets[target_key(row["tgt"])][record["uid"] + ":" + segment["id"]] = {
                "id": row["id"],
                "src": row["src"],
                "tgt": row["tgt"],
                "document": record["uid"],
                "identity_aliases": row["identity_aliases"],
                "line_ids": row["line_ids"],
                "protected_reason": reason,
            }
            if reason:
                blocked.append({"id": row["id"], "document": record["uid"], "reason": reason})
            else:
                rows.append(row)

    primary = [
        (root / "raw/cdli/cdliatf_unblocked.atf", "cdli", "CDLI-terms-see-source"),
        (
            root / "raw/mtaac/dataset/original/sumerian_translated.atf",
            "mtaac_atf",
            "MIT-repository; underlying-CDLI-terms",
        ),
    ]
    for path, source, licence in primary:
        for record in atf_documents(path, source, licence):
            if not record["segments"]:
                continue
            group, old = docs.get(record["uid"], (stable(record["text_id"])[:24], {}))
            record["metadata"] = old.get("metadata", {})
            record["aliases"] = sorted(
                set(record["aliases"] + old.get("aliases", []) + old.get("related", []))
            )
            ingest(record, record["segments"], group)
        print(source, "accepted primary segments", len(rows), flush=True)
    for uid, (group, record) in sorted(docs.items()):
        source = record["source"]
        if not source.startswith("oracc/") or source in HELDOUT_SOURCES:
            continue
        path = (
            root
            / "raw/translations"
            / source.removeprefix("oracc/")
            / (record["text_id"] + ".html")
        )
        if not path.exists():
            counts["documents_missing_html"] += 1
            continue
        segments = oracc_html_segments(path.read_bytes(), record["lines"])
        html_receipts[str(path.relative_to(root))] = checksum(path)
        for segment in segments:
            segment["translation_raw_file"] = str(path)
        ingest(record, segments, group)
    print("merging", len(rows), flush=True)
    merged, conflicts = merge_pairs(rows)
    rejected.extend(conflicts)
    train_pool, valid_pool, split_blocked = split_components(merged)
    blocked.extend({**item, "stage": "new_validation"} for item in split_blocked)
    train = balanced_view(train_pool)
    valid = balanced_view(
        valid_pool, genre_cap=96, unknown_cap=32, document_cap=16, source_cap=512, total_cap=512
    )
    for name, records in (
        ("pool", train_pool),
        ("train", train),
        ("valid", valid),
        ("valid_pool", valid_pool),
    ):
        records.sort(key=lambda row: row["id"])
        for row in records:
            row["split"] = "train" if name == "pool" else "valid" if name == "valid_pool" else name
        assert (
            len(records)
            == len({row["id"] for row in records})
            == len({fingerprint(row["src"]) for row in records})
        )
        assert not any(overlap(records, protected).values())
        assert not any(pair_flags(row) for row in records)
        assert not any(protection.reason(row) for row in records)
        write_jsonl(records, output / f"{name}.jsonl")
    assert not any(overlap(train_pool, valid_pool).values())
    valid_protection = Protection(valid_pool)
    assert not any(valid_protection.reason(row) for row in train_pool)
    for path in protected_paths:
        assert checksum(path) == protected_hashes[str(path.relative_to(root))]
    write_jsonl(rejected, output / "review.jsonl")
    write_jsonl(blocked, output / "excluded.jsonl")
    old_train = read_jsonl(root / "work/historical_translation/train.jsonl")
    issues = [
        {"id": row["id"], "src": row["src"], "tgt": row["tgt"], "reasons": pair_flags(row)}
        for row in old_train
        if pair_flags(row)
    ]
    write_jsonl(issues, output / "old_train_issues.jsonl")
    selected_ids = {row["id"] for row in train}
    pool_ids = {row["id"] for row in train_pool}
    resolutions = []
    for issue in issues:
        if "catalogue_reference_in_source" not in issue["reasons"]:
            continue
        pointers = set(re.findall(r"\b[PQX]\d{6}[a-z]?\b", issue["src"], re.I))
        candidates = list(
            {
                row["id"]: row
                for row in primary_targets.get(target_key(issue["tgt"]), {}).values()
                if pointers & set(row["identity_aliases"])
            }.values()
        )
        status = "unresolved_or_ambiguous"
        if len(candidates) == 1:
            status = (
                "primary_aligned_protected"
                if candidates[0]["protected_reason"]
                else "primary_aligned_candidate"
            )
        resolutions.append(
            {
                "old_id": issue["id"],
                "old_src": issue["src"],
                "status": status,
                "note": "Candidate found by target lookup; alignment comes from primary line plus attached translation, not a catalogue pointer.",
                "candidates": [
                    {
                        **row,
                        "in_train_pool": row["id"] in pool_ids,
                        "in_balanced_train": row["id"] in selected_ids,
                    }
                    for row in candidates
                ],
            }
        )
    write_jsonl(resolutions, output / "old_pair_resolution.jsonl")
    evaluation_issues = [
        {"split_file": str(path.relative_to(root)), "id": row["id"], "reasons": pair_flags(row)}
        for path in protected_paths
        for row in read_jsonl(path)
        if pair_flags(row)
    ]
    write_jsonl(evaluation_issues, output / "historical_evaluation_issues.jsonl")
    write_json(html_receipts, output / "html_sources.json")
    snapshot = {"pool": train_pool, "train": train, "valid": valid}
    manifest = {
        "schema_version": "translation_unit_v1",
        "built_at": datetime.now(ZoneInfo("Asia/Novosibirsk")).date().isoformat(),
        "status": "structurally_checked; unresolved cases excluded; philological review still required",
        "training_launched": False,
        "test_used_only_for_overlap_screening": True,
        "historical_evaluation_files_unchanged": protected_hashes,
        "heldout_sources": sorted(HELDOUT_SOURCES),
        "source_sha256": {str(p.relative_to(root)): checksum(p) for p, _, _ in primary},
        "catalogue_database_sha256": checksum(root / "corpus.sqlite3"),
        "html_sources_sha256": checksum(output / "html_sources.json"),
        "sizes": {name: len(records) for name, records in snapshot.items()},
        "balance": {
            "genre_cap": 4000,
            "unknown_cap": 400,
            "document_cap": 50,
            "source_cap": 4000,
            "replacement": False,
            "pool_retained": True,
        },
        "validation_pool_size": len(valid_pool),
        "validation_selection": {
            "max_pairs": 512,
            "genre_cap": 96,
            "unknown_cap": 32,
            "document_cap": 16,
        },
        "counts": dict(counts),
        "legacy_flat_segments_excluded": db.execute(
            "SELECT count(*) FROM segments WHERE source='mtaac_pairs'"
        ).fetchone()[0],
        "review_records": len(rejected),
        "review_reasons": dict(
            Counter(reason for row in rejected for reason in row["review_reasons"])
        ),
        "old_train_flagged": len(issues),
        "historical_evaluation_flagged": len(evaluation_issues),
        "old_id_pairs_resolution": dict(Counter(row["status"] for row in resolutions)),
        "exclusions": dict(Counter(row["reason"] for row in blocked)),
        "genres": {
            name: dict(Counter(row["genre"] for row in records))
            for name, records in snapshot.items()
        },
        "sources": {
            name: dict(Counter(row["provenance"][0]["source"] for row in records))
            for name, records in snapshot.items()
        },
        "split_overlap": overlap(train_pool, valid_pool),
        "near_overlap_train_valid": 0,
        "validation_note": "New genre-stratified document-family dev, not a new unseen test; historical val/confirm/test retained externally.",
        "context_policy": "Separate source-only fields, same edition/surface/column; not appended to src.",
        "files": {
            name: checksum(output / f"{name}.jsonl")
            for name in (
                "pool",
                "train",
                "valid",
                "valid_pool",
                "review",
                "excluded",
                "old_pair_resolution",
            )
        },
    }
    write_json(manifest, output / "stats.json")
    with (report / "genres.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["genre", "full_train_pool", "balanced_train", "validation"])
        for genre in sorted({row["genre"] for row in merged}):
            writer.writerow([genre] + [manifest["genres"][name].get(genre, 0) for name in snapshot])
    (report / "dataset_results.txt").write_text(
        f"Пары: пул {len(train_pool)}, train {len(train)}, val {len(valid)}. Повторов нет.\n"
        f"Train/val: пересечений документов, семейств и нормализованных входов нет; близкие тексты отведены.\n"
        f"На проверку: {len(rejected)} исходных записей. Старых обучающих пар с флагами: {len(issues)}/{len(old_train)}.\n"
        "Плоские MTAAC-пары исключены; ATF и ORACC пересобраны с ID строк. Сноски ORACC удалены.\n"
        f"Старые val/confirm/test не изменены. Val {len(valid)} из {len(valid_pool)} отведённых пар; остальные сохранены в valid_pool.\n"
        "Новый val — контроль по семействам документов, не новый независимый test.\n"
        "Исходники Unicode, границы перевода, варианты эталона и контекст сохранены отдельно. OCR в эти пары не входит.\n"
        "Баланс: до 4000 пар на жанр и источник, до 50 на документ, unknown до 400; полный пул сохранён.\n"
        "Гарантия структурная; сомнительные языки, переводы и конфликтующие короткие фрагменты требуют проверки.\n"
        f"Данные: {output.relative_to(REPO) if output.is_relative_to(REPO) else output}\n",
        encoding="utf-8",
    )
    db.close()
    print(
        json.dumps(
            {k: manifest[k] for k in ("sizes", "review_reasons", "genres", "exclusions")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return manifest


if __name__ == "__main__":
    prepare()
