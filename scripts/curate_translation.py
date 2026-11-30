#!/usr/bin/env python3
"""Редакторская проверка корпуса и подготовка учебных единиц."""
import csv
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sumbase.corpus.acquire import checksum
from sumbase.corpus.build import unpack
from sumbase.corpus.collation import clean_editorial_target
from sumbase.corpus.holdout import overlap
from sumbase.corpus.parsers import atf_documents, fingerprint, ws
from sumbase.corpus.philology import (
    TYPE_NAMES,
    document_language_risks,
    document_type,
    editorial_risks,
    epoch_order,
    final_unit_role,
    pack_document,
    padding_cost,
    reserve_missing_types,
    reviewed_candidates,
    select_training,
    training_tier,
    unit_role,
)
from sumbase.corpus.translation_pairs import (
    HELDOUT_SOURCES,
    Protection,
    make_pair,
    merge_pairs,
    stable,
)
from sumbase.utils import read_jsonl, write_json, write_jsonl


def prepare():
    root = REPO / "data/collection"
    source, out = root / "work/translation_primary", root / "ready/mt_curated"
    decisions_path = root / "curation/editorial_decisions.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    report = REPO / "runs/dataset_curation"
    report.mkdir(parents=True, exist_ok=True)
    decisions = read_jsonl(decisions_path) if decisions_path.exists() else []
    decisions_by_text = defaultdict(list)
    for decision in decisions:
        decisions_by_text[decision.get("text_id")].append(decision)
    train_old, valid_old = read_jsonl(source / "pool.jsonl"), read_jsonl(
        source / "valid_pool.jsonl"
    )
    ambiguous = [
        r
        for r in read_jsonl(source / "review.jsonl")
        if r["review_reasons"] == ["ambiguous_targets_across_spans"]
    ]
    candidates = train_old + valid_old + ambiguous
    db = sqlite3.connect(f"file:{root / 'corpus.sqlite3'}?mode=ro", uri=True)
    wanted = {p["document"] for row in candidates for p in row["provenance"]}
    docs, groups = {}, {}
    doc_ids = sorted(wanted)
    for start in range(0, len(doc_ids), 800):
        chunk = doc_ids[start : start + 800]
        query = (
            "SELECT uid,group_id,data FROM editions WHERE uid IN ("
            + ",".join("?" * len(chunk))
            + ")"
        )
        for uid, group, blob in db.execute(query, chunk):
            docs[uid], groups[uid] = unpack(blob), group
    for path, name in (
        (root / "raw/cdli/cdliatf_unblocked.atf", "cdli"),
        (root / "raw/mtaac/dataset/original/sumerian_translated.atf", "mtaac_atf"),
    ):
        for fresh in atf_documents(path, name, "see_primary_edition"):
            if fresh["uid"] in docs:
                docs[fresh["uid"]]["lines"] = fresh["lines"]
                docs[fresh["uid"]]["translated_line_ids"] = {
                    lid for s in fresh["segments"] for lid in s["line_ids"]
                }
    historical_paths = [
        root / "work/historical_translation" / f"{n}.jsonl" for n in ("valid", "confirm")
    ]
    historical_paths.append(root / "ready/mt_test/test.jsonl")
    historical = [r for path in historical_paths for r in read_jsonl(path)]
    historical_hashes = {str(path.relative_to(root)): checksum(path) for path in historical_paths}
    reserved_groups = {
        row[0]
        for row in db.execute(
            "SELECT DISTINCT group_id FROM editions WHERE source IN (?,?,?)",
            tuple(sorted(HELDOUT_SOURCES)),
        )
    }
    reserved_groups |= {g for r in historical for g in r["group_ids"]}
    reserved_aliases = set()
    for uid, alias in db.execute("SELECT uid,alias FROM identities"):
        if uid in docs and not alias.startswith("text:"):
            docs[uid].setdefault("aliases", []).append(alias)
    # Канонические семейства уже объединяют каталожные алиасы.
    historical_guard = Protection(historical, reserved_aliases, reserved_groups)
    valid_guard = Protection(valid_old, {a for r in valid_old for a in r["identity_aliases"]})
    by_doc = defaultdict(dict)
    span_targets = defaultdict(set)
    review, excluded, changes, span_queue = [], [], [], []
    for original in candidates:
        for prov in original["provenance"]:
            uid = prov["document"]
            record = docs[uid]
            line_ids = list(prov["line_ids"])
            key = (uid, tuple(line_ids))
            applicable = [
                d
                for d in decisions_by_text[record["text_id"]]
                if (
                    d.get("line_ids") == line_ids
                    or d.get("scope") == "document"
                    or (d.get("scope") == "span" and set(line_ids) <= set(d["line_ids"]))
                )
            ]
            if document_language_risks(record):
                excluded.append(
                    {
                        "segment_id": prov["segment_id"],
                        "reason": "akkadian_letter_formula_despite_sumerian_tag",
                    }
                )
                continue
            if any(d["action"] == "exclude" for d in applicable):
                excluded.append(
                    {"segment_id": prov["segment_id"], "reason": "editorial_review_exclusion"}
                )
                continue
            corrected = next((d for d in applicable if d["action"] == "extend_source_span"), None)
            if corrected:
                if (
                    fingerprint(
                        "\n".join(
                            line["text"] for line in record["lines"] if line["id"] in line_ids
                        )
                    )
                    != corrected["expected_source"]
                ):
                    raise ValueError(
                        f"Изменился источник редакторского решения: {corrected['case_id']}"
                    )
                line_ids = corrected["new_line_ids"]
                changes.append(
                    {
                        "segment_id": prov["segment_id"],
                        "change": "extend_source_span",
                        "line_ids": line_ids,
                    }
                )
            lookup = {line["id"]: line for line in record["lines"]}
            segment = {
                "id": prov["segment_id"].removeprefix(uid + ":"),
                "line_ids": line_ids,
                "src": "\n".join(lookup[lid]["text"] for lid in line_ids),
                "tgt": prov.get("target", original["tgt"]),
                "alignment": prov["alignment"],
                "translation_licence": prov.get("licence"),
                "translation_raw_file": prov.get("translation_raw_file"),
            }
            if corrected:
                segment["alignment"] = "editorially_extended_inline_span"
            try:
                row = make_pair(record, segment, groups[uid])
            except ValueError as exc:
                review.append({"document": uid, "segment": segment, "review_reasons": [str(exc)]})
                continue
            row.update(document_type(record))
            target_choice = next((d for d in applicable if d["action"] == "select_target"), None)
            if target_choice:
                if ws(segment["tgt"]) != ws(target_choice["expected_target"]):
                    review.append(
                        {**row, "review_reasons": ["editorial_target_choice_not_applicable"]}
                    )
                    continue
                if target_choice["target"] not in segment["tgt"]:
                    raise ValueError("Выбранный перевод отсутствует в первоисточнике")
                row["tgt"] = target_choice["target"]
                row["references"] = [row["tgt"]]
                row["tgt_bytes"] = len(row["tgt"].encode())
                row["provenance"][0]["target_edited"] = row["tgt"]
                row["provenance"][0]["target_edit_case"] = target_choice["case_id"]
                changes.append(
                    {
                        "segment_id": prov["segment_id"],
                        "change": "select_sumerian_target_branch",
                        "case_id": target_choice["case_id"],
                    }
                )
            if corrected:
                row["alignment_status"] = "editorial_span_inference_not_explicit_source_markup"
                row["provenance"][0]["original_line_ids"] = prov["line_ids"]
                row["provenance"][0]["source_span_correction_case"] = corrected["case_id"]
            row["unit_role"] = unit_role(row)
            if any(d["action"] == "defer" for d in applicable):
                review.append(
                    {
                        **row,
                        "review_reasons": ["philological_review_deferred"],
                        "curation_decisions": [d["case_id"] for d in applicable],
                    }
                )
                continue
            if (
                not corrected
                and not any(d["action"] == "keep_source_span" for d in applicable)
                and row["content_type"]
                in {
                    "literary",
                    "hymn",
                    "proverb",
                    "school_other",
                    "school_mixed",
                    "letter",
                    "ritual",
                }
            ):
                translated = record.get("translated_line_ids")
                if (
                    translated is not None
                    and len(row["src"].split()) <= 5
                    and len(row["tgt"].split()) >= max(8, 2 * len(row["src"].split()))
                ):
                    pos = next(
                        i for i, line in enumerate(record["lines"]) if line["id"] == line_ids[0]
                    )
                    preceding = []
                    anchor = record["lines"][pos]
                    for i in range(pos - 1, max(-1, pos - 4), -1):
                        other = record["lines"][i]
                        if other["id"] in translated or any(
                            other.get(k) != anchor.get(k) for k in ("surface", "column", "section")
                        ):
                            break
                        preceding.insert(0, other)
                    if preceding:
                        proposal = {
                            **row,
                            "proposed_line_ids": [x["id"] for x in preceding] + line_ids,
                            "proposed_source": "\n".join(x["text"] for x in preceding)
                            + "\n"
                            + row["src"],
                            "review_reasons": ["untranslated_preceding_lines_need_span_review"],
                        }
                        span_queue.append(proposal)
                        review.append(proposal)
                        continue
            for decision in applicable:
                if decision["action"] == "content_type":
                    row["content_type"] = decision["value"]
                    row["content_type_evidence"] = decision["reason"]
                elif decision.get("content_type"):
                    row["content_type"] = decision["content_type"]
                    row["content_type_evidence"] = decision["reason"]
            cleaned_target = clean_editorial_target(row["tgt"])
            if cleaned_target != ws(row["tgt"]):
                row["editorial_annotations"] = [{"original": row["tgt"], "cleaned": cleaned_target}]
                row["tgt"] = cleaned_target
                row["references"] = [row["tgt"]]
                row["tgt_bytes"] = len(row["tgt"].encode())
                changes.append(
                    {
                        "segment_id": prov["segment_id"],
                        "change": "separate_explicit_editorial_note",
                        "annotations": row["editorial_annotations"],
                    }
                )
            marker = re.compile(r"\(\$\s*(?:blank space|single ruling|double ruling)\s*\$\)", re.I)
            if marker.search(row["src"]):
                row["source_annotations"] = marker.findall(row["src"])
                row["src"] = marker.sub("", row["src"]).strip()
                row["boundary_before"] = True
                row["id"] = stable(fingerprint(row["src"]))[:24]
                row["src_bytes"] = len(row["src"].encode())
            risks = editorial_risks(row)
            if risks:
                review.append({**row, "review_reasons": risks})
                continue
            span_targets[key].add(row["tgt"].casefold())
            if key in by_doc[uid]:
                continue
            reason = historical_guard.reason(row)
            if reason:
                excluded.append({"id": row["id"], "document": uid, "reason": reason})
                continue
            row["split"] = "valid" if valid_guard.reason(row) else "train"
            row["review_status"] = (
                "edition_checked_not_expert_certified" if applicable else "edition_rules_checked"
            )
            row["curation_decisions"] = [d["case_id"] for d in applicable]
            row["provenance"][0]["parent_ambiguous_input"] = bool(original.get("review_reasons"))
            row["pretraining_exposure"] = "not_certified_unseen"
            by_doc[uid][key] = row
    for uid, members in by_doc.items():
        for key in list(members):
            if len(span_targets[key]) > 1:
                review.append(
                    {**members.pop(key), "review_reasons": ["same_span_multiple_editorial_targets"]}
                )
    # Для одного объекта выбираем одно издание, не смешивая его строки с другим.
    edition_choices = defaultdict(list)
    for uid, members in by_doc.items():
        edition_choices[docs[uid]["text_id"]].append(uid)
    chosen_docs = []
    for text_id, editions in edition_choices.items():
        chosen_docs.append(
            min(
                editions,
                key=lambda uid: (
                    not uid.startswith("oracc/"),
                    uid.startswith("mtaac_atf:"),
                    -len(by_doc[uid]),
                    uid,
                ),
            )
        )
    packed = []
    for uid in sorted(chosen_docs):
        units, occupied = [], set()
        for row in sorted(
            by_doc[uid].values(),
            key=lambda r: (not bool(r["curation_decisions"]), -len(r["line_ids"]), r["id"]),
        ):
            if occupied & set(row["line_ids"]):
                review.append({**row, "review_reasons": ["overlapping_translation_units"]})
                continue
            units.append(row)
            occupied.update(row["line_ids"])
        for row in pack_document(units, docs[uid]["lines"]):
            row["unit_role"] = final_unit_role(row)
            row["training_tier"] = training_tier(row)
            row["src_bytes"], row["tgt_bytes"] = len(row["src"].encode()), len(row["tgt"].encode())
            packed.append(row)
    # Сначала защищаем dev; одинаковые формулы из train в него не переходят.
    val_candidates = [r for r in packed if r["split"] == "valid"]
    train_candidates = [r for r in packed if r["split"] == "train"]
    train_candidates, val_candidates, extra_reservations, coverage_gaps = reserve_missing_types(
        train_candidates, val_candidates
    )
    valid, conflicts = merge_pairs(val_candidates)
    review.extend(conflicts)
    protection = Protection(
        valid,
        {a for r in valid_old for a in r["identity_aliases"]},
        {g for r in valid_old for g in r["group_ids"]},
    )
    filtered = []
    for row in train_candidates:
        reason = protection.reason(row)
        if reason:
            excluded.append(
                {"id": row["id"], "document": row["context_document"], "reason": reason}
            )
        else:
            filtered.append(row)
    pool, conflicts = merge_pairs(filtered)
    review.extend(conflicts)
    long_units = [r for r in pool + valid if r["src_bytes"] > 440 or r["tgt_bytes"] > 700]
    pool = [r for r in pool if r["src_bytes"] <= 440 and r["tgt_bytes"] <= 700]
    valid = [r for r in valid if r["src_bytes"] <= 440 and r["tgt_bytes"] <= 700]
    release_path = root / "curation/train_release.jsonl"
    train_pool = pool
    release_info = None
    if release_path.exists():
        release = read_jsonl(release_path)
        train_pool = reviewed_candidates(pool, release, decisions)
        release_info = {
            "approved_units": len(release),
            "matching_pool_units": len(train_pool),
            "unreleased_pool_units": len(pool) - len(train_pool),
            "manifest_sha256": checksum(release_path),
            "exact_content_and_spans": True,
        }
    train = select_training(train_pool, type_cap=256)
    valid_selected = select_training(valid, auxiliary_fraction=0.15, document_cap=8, type_cap=64)
    # Ограничение быстрой валидации не меняет защищённый полный dev.
    buckets = defaultdict(list)
    for row in valid_selected:
        buckets[row["content_type"]].append(row)
    valid_selected = []
    while any(buckets.values()) and len(valid_selected) < 384:
        for typ, bucket in sorted(buckets.items()):
            if bucket and len(valid_selected) < 384:
                valid_selected.append(bucket.pop(0))
    valid_main = [r for r in valid_selected if r["training_tier"] == "main"]
    valid_aux = [r for r in valid_selected if r["training_tier"] == "auxiliary"]
    valid_selected = valid_main + valid_aux[: int(len(valid_main) * 0.15 / 0.85)]
    for row in pool + train + valid + valid_selected:
        row["schema_version"] = "translation_unit_v2"
        row["reference_count"] = len(row["references"])
    for name, records in (
        ("pool", pool),
        ("train", train),
        ("valid_pool", valid),
        ("valid", valid_selected),
        ("review", review),
        ("excluded", excluded),
        ("long_units", long_units),
        ("changes", changes),
        ("span_review_queue", span_queue),
    ):
        if name in {"pool", "train", "valid_pool", "valid"}:
            records.sort(key=lambda row: row["id"])
            assert (
                len(records)
                == len({r["id"] for r in records})
                == len({fingerprint(r["src"]) for r in records})
            )
            assert not any(overlap(records, historical).values())
            assert not any(historical_guard.reason(r) for r in records)
        write_jsonl(records, out / f"{name}.jsonl")
    assert not any(overlap(pool, valid).values())
    assert not any(protection.reason(r) for r in pool)
    for path in historical_paths:
        assert checksum(path) == historical_hashes[str(path.relative_to(root))]
    packet = []
    for typ in sorted({r["content_type"] for r in train}):
        members = [r for r in train if r["content_type"] == typ]
        picked = sorted(members, key=lambda r: stable("inspection:" + r["id"]))[:4]
        packet.extend(picked)
    write_jsonl(packet, out / "next_review_sample.jsonl")
    (out / "inspection_sample.jsonl").unlink(missing_ok=True)
    order = epoch_order(train)
    random_order = list(range(len(train)))
    random.Random(42).shuffle(random_order)
    batches = [
        {"batch": i // 8, "ids": [train[j]["id"] for j in order[i : i + 8]]}
        for i in range(0, len(order), 8)
    ]
    write_jsonl(batches, out / "epoch_plan.jsonl")
    snapshot = {"pool": pool, "train": train, "valid_pool": valid, "valid": valid_selected}
    stats = {
        "schema_version": "translation_unit_v2",
        "training_launched": False,
        "review_scope": "Rule-based full pass plus individually logged edition checks; no claim of expert certification.",
        "sizes": {name: len(records) for name, records in snapshot.items()},
        "type_counts": {
            name: dict(Counter(r["content_type"] for r in records))
            for name, records in snapshot.items()
        },
        "unit_counts": {
            name: dict(Counter(r["unit_type"] for r in records))
            for name, records in snapshot.items()
        },
        "tier_counts": {
            name: dict(Counter(r["training_tier"] for r in records))
            for name, records in snapshot.items()
        },
        "review_reasons": dict(Counter(reason for r in review for reason in r["review_reasons"])),
        "review_records": len(review),
        "long_units": len(long_units),
        "editorial_changes": len(changes),
        "edition_checks_logged": len(decisions),
        "next_review_sample_size": len(packet),
        "span_review_queue_size": len(span_queue),
        "review_decisions": dict(Counter(d["action"] for d in decisions)),
        "training_review_release": release_info,
        "recovered_contextual_units": sum(
            any(p.get("parent_ambiguous_input") for p in r["provenance"]) for r in pool
        ),
        "training_source_lines": len(
            {(p["document"], lid) for r in train for p in r["provenance"] for lid in p["line_ids"]}
        ),
        "training_input_lines": sum(len(r["src"].splitlines()) for r in train),
        "training_document_families": len({g for r in train for g in r["group_ids"]}),
        "additional_dev_reservations": extra_reservations,
        "coverage_gaps": coverage_gaps,
        "historical_evaluation_unchanged": historical_hashes,
        "parent_manifest_sha256": checksum(source / "stats.json"),
        "decisions_sha256": checksum(decisions_path) if decisions_path.exists() else None,
        "split_overlap": overlap(pool, valid),
        "max_occurrences_per_epoch": 1,
        "packing": {
            "max_lines": 6,
            "max_source_bytes": 440,
            "max_target_bytes": 700,
            "new_target_translations": 0,
            "english_line_boundaries_preserved": True,
        },
        "training_selection": {
            "max_auxiliary_fraction": 0.15,
            "max_units_per_document": 40,
            "max_units_per_family": 40,
            "type_cap": "6*median main-type count, bounded [1000,2500]",
        },
        "batch_plan": {
            "batch_size": 8,
            "length_window": 128,
            "repeats": 0,
            "random": padding_cost(train, random_order),
            "grouped": padding_cost(train, order),
        },
        "files": {name: checksum(out / f"{name}.jsonl") for name in snapshot},
    }
    write_json(stats, out / "stats.json")
    with (report / "document_types.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["Тип текста", "Полный train", "Сбалансированный train", "Полный dev", "Быстрый dev"]
        )
        for typ in sorted({r["content_type"] for r in pool + valid}):
            writer.writerow(
                [TYPE_NAMES[typ]] + [stats["type_counts"][name].get(typ, 0) for name in snapshot]
            )
    release_summary = (
        f"Train: {len(train)} пар с поштучным редакторским допуском; неподтверждённые пары не добавляются из резерва.\n"
        if release_info
        else ""
    )
    (report / "results.txt").write_text(
        f"Пул {len(pool)}; train {len(train)}; dev {len(valid_selected)} из {len(valid)}.\n"
        + release_summary
        + f"Train содержит {stats['training_source_lines']} исходных строк. В пуле восстановлено {stats['recovered_contextual_units']} контекстных единиц из прежнего карантина.\n"
        f"Редакторских решений: {len(decisions)}. Спорные записи: {len(review)}; длинные единицы: {len(long_units)}.\n"
        f"Сверены {sum('review_level' in d for d in decisions)} контрольных фрагментов; полная экспертная проверка корпуса не завершена.\n"
        "Тип текста отделён от учебного контекста. Даты, имена, словарные пары и печати ограничены общей долей 15%.\n"
        "Не более 40 единиц на документ и семейство за эпоху; каждый выбранный пример встречается один раз.\n"
        "Соседние переведённые строки собраны в блоки до 6 строк; границы переводов сохранены.\n"
        "Медицинские рецепты: одна семья, независимого dev пока нет.\n"
        "Старый test неизменен. Повторов и обнаруженных пересечений train/dev нет. Обучение не запускалось.\n",
        encoding="utf-8",
    )
    with (report / "coverage.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Тип текста", "Семейств в train", "Семейств в dev", "Статус"])
        for typ in sorted({r["content_type"] for r in pool + valid}):
            tr = {g for r in pool if r["content_type"] == typ for g in r["group_ids"]}
            va = {g for r in valid if r["content_type"] == typ for g in r["group_ids"]}
            writer.writerow(
                [
                    TYPE_NAMES[typ],
                    len(tr),
                    len(va),
                    "есть в train и dev" if tr and va else "нет независимого покрытия",
                ]
            )
    db.close()
    print(
        json.dumps(
            {
                k: stats[k]
                for k in ["sizes", "type_counts", "unit_counts", "review_reasons", "batch_plan"]
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return stats


if __name__ == "__main__":
    prepare()
