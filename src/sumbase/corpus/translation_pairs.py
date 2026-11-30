"""Пары с проверяемыми границами и разбиением по документам."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict, deque

from ..text_features import quality_flags
from .build import UnionFind
from .holdout import NearIndex, documents, groups, keys
from .parsers import fingerprint, loose_fingerprint, ws

HELDOUT_SOURCES = {"etcsl", "oracc/etcsri", "oracc/epsd2/royal"}


def stable(value):
    return hashlib.sha256(("verified-pairs-v1:" + value).encode()).hexdigest()


def genre_label(value):
    value = value.lower()
    for label, pattern in (
        ("ritual", r"incant|ritual|prayer|hymn"),
        ("royal", r"royal|monument"),
        ("lexical", r"lexical|vocab"),
        ("legal", r"legal|contract|jurid"),
        ("administrative", r"administr|economic|account"),
        ("school", r"school|exercis"),
        ("literary", r"literar|proverb|wisdom"),
    ):
        if re.search(pattern, value):
            return label
    return "unknown"


def pair_flags(row):
    flags = quality_flags(row)
    src, tgt = row["src"], row["tgt"]
    if re.fullmatch(r"[A-Z]{1,5}\s+\d{2,}(?:[.\s\d'-]*)", src.strip()):
        flags.append("possible_catalogue_label")
    if any(
        code.lower() not in {"s", "sux", "sux-x-emesal", "sux-x-emegir", "es", "e", "eg"}
        for code in re.findall(r"%\s*([a-z][a-z0-9-]*)", src, re.I)
    ):
        flags.append("explicit_non_sumerian")
    # Известные аккадские формы при ошибочной разметке sux.
    akk = re.findall(r"\b(?:ṣir-tu|s,ir-tu|kal-lat|na-ram-ti|il-la-ku|i-na|a-na)\b", src)
    if len(set(akk)) >= 2:
        flags.append("suspected_unmarked_akkadian_review")
    if not re.search(r"[A-Za-z]", tgt):
        flags.append("no_readable_target")
    if re.fullmatch(r"[xX\s.\[\]?!…-]+", tgt):
        flags.append("placeholder_target")
    if re.fullmatch(r"[xX\s.\[\]?!…-]+", src):
        flags.append("placeholder_source")
    if re.search(
        r"\b(?:translation unavailable|not translated|untranslatable|no translation possible)\b",
        tgt,
        re.I,
    ):
        flags.append("editorial_not_translation")
    syllables = re.findall(r"\b[a-zšĝŋḫṣṭ]+\d*(?:-[a-zšĝŋḫṣṭ]+\d*){2,}\b", tgt.lower())
    if len(syllables) >= 3 and len(syllables) * 2 >= len(tgt.split()):
        flags.append("target_transliteration_review")
    if len(src.split()) <= 1 and len(tgt.split()) >= 15:
        flags.append("source_target_span_review")
    if len(tgt) > max(120, 15 * len(src)):
        flags.append("source_target_length_review")
    return sorted(set(flags))


def make_pair(record, segment, group_id):
    line_ids = segment.get("line_ids", [])
    by_id = {line["id"]: line for line in record["lines"]}
    if not line_ids or len(set(line_ids)) != len(line_ids) or any(x not in by_id for x in line_ids):
        raise ValueError("missing_or_repeated_line_identity")
    selected = [by_id[x] for x in line_ids]
    if any(sum(line["id"] == lid for line in record["lines"]) != 1 for lid in line_ids):
        raise ValueError("ambiguous_repeated_line_identity")
    positions = {line["id"]: i for i, line in enumerate(record["lines"])}
    indices = [positions[x] for x in line_ids]
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise ValueError("non_contiguous_source_span")
    source = "\n".join(line["text"] for line in selected)
    if fingerprint(source) != fingerprint(segment["src"]):
        raise ValueError("source_span_mismatch")
    if any(
        line.get("is_sumerian") is False
        or not all(
            lang.startswith("sux") for lang in line.get("languages", [line.get("language", "und")])
        )
        for line in selected
    ):
        raise ValueError("non_sumerian_source_span")
    meta = record.get("metadata", {})
    catalogue_language = str(meta.get("language", ""))
    if "sumer" not in catalogue_language.lower() and re.search(
        r"akkadian|eblaite|hittite|elamite|aramaic|ugaritic", catalogue_language, re.I
    ):
        raise ValueError("catalogue_language_conflict_review")
    genre = str(meta.get("genre", ""))
    target = ws(segment["tgt"])
    provenance = {
        "document": record["uid"],
        "segment_id": record["uid"] + ":" + segment["id"],
        "source": record["source"],
        "text_id": record["text_id"],
        "line_ids": line_ids,
        "alignment": segment["alignment"],
        "raw_file": record.get("raw_file"),
        "raw_member": record.get("raw_member"),
        "url": record.get("url"),
        "translation_raw_file": segment.get("translation_raw_file", record.get("raw_file")),
        "licence": segment.get("translation_licence", record.get("licence")),
        "target_original": segment["tgt"],
        "target": target,
    }
    row = {
        "id": stable(fingerprint(source))[:24],
        "src": source,
        "src_original": source,
        "tgt": target,
        "references": [target],
        "sources": [record["source"]],
        "group_ids": [group_id],
        "document_ids": [record["uid"]],
        "identity_aliases": sorted(
            set(record.get("aliases", []) + record.get("related", []) + [record["text_id"]])
        ),
        "provenance": [provenance],
        "genres": [genre] if genre else [],
        "genre": genre_label(genre),
        "periods": [str(meta["period"])] if meta.get("period") else [],
        "unit_type": "line" if len(line_ids) == 1 else "span",
        "line_ids": line_ids,
        "alignment": segment["alignment"],
        "schema_version": "translation_unit_v1",
        "source_language": "sux",
        "target_language": "en",
        "input_origin": "editorial_transliteration",
        "catalogue_language": catalogue_language,
        "alignment_status": "structurally_checked_not_manually_verified",
        "context_document": record["uid"],
        "context_previous": "",
        "context_next": "",
        "context_line_ids": {"previous": [], "next": []},
        "src_bytes": len(source.encode()),
        "tgt_bytes": len(target.encode()),
    }
    # Контекст хранится отдельно от переводимого фрагмента.
    for field, pos in (("previous", indices[0] - 1), ("next", indices[-1] + 1)):
        if 0 <= pos < len(record["lines"]):
            neighbor = record["lines"][pos]
            anchor = selected[0] if field == "previous" else selected[-1]

            def location(line):
                if "surface" in line:
                    return (line.get("surface"), line.get("column"))
                return re.sub(r"\s*\d+[^\s]*$", "", line.get("label", "")) or None

            if location(neighbor) is not None and location(neighbor) == location(anchor):
                if (
                    not pair_flags({"src": neighbor["text"], "tgt": "context"})
                    and neighbor.get("is_sumerian", True)
                    and all(
                        lang.startswith("sux")
                        for lang in neighbor.get("languages", [neighbor.get("language", "und")])
                    )
                ):
                    row["context_" + field] = neighbor["text"]
                    row["context_line_ids"][field] = [neighbor["id"]]
    return row


def merge_pairs(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[fingerprint(row["src"])].append(row)
    merged, review = [], []
    for key, bucket in sorted(buckets.items()):
        targets = {ws(row["tgt"]).casefold() for row in bucket}
        # Разные переводы одного места допустимы; разные документы неоднозначны.
        spans = {(p["document"], tuple(p["line_ids"])) for row in bucket for p in row["provenance"]}
        if len(targets) > 1 and len(spans) > 1:
            review.extend(
                {**row, "review_reasons": ["ambiguous_targets_across_spans"]} for row in bucket
            )
            continue
        bucket.sort(
            key=lambda row: (
                row["sources"][0] == "mtaac_atf",
                stable(row["provenance"][0]["segment_id"]),
            )
        )
        row = dict(bucket[0])
        for field in (
            "sources",
            "group_ids",
            "document_ids",
            "identity_aliases",
            "genres",
            "periods",
        ):
            row[field] = sorted({value for item in bucket for value in item[field]})
        row["references"] = sorted({item["tgt"] for item in bucket})
        row["provenance"] = [p for item in bucket for p in item["provenance"]]
        known = [genre_label(x) for x in row["genres"] if genre_label(x) != "unknown"]
        row["genre"] = Counter(known).most_common(1)[0][0] if known else "unknown"
        row["metadata_conflicts"] = ["genre"] if len(set(known)) > 1 else []
        row["reference_count"] = len(row["references"])
        merged.append(row)
    return merged, review


class Protection:
    def __init__(self, rows, aliases=(), group_ids=(), document_ids=()):
        self.groups = groups(rows) | set(group_ids)
        self.documents = documents(rows) | set(document_ids)
        self.keys = keys(rows)
        self.aliases = set(aliases)
        self.near = NearIndex(rows)

    def reason(self, row):
        if set(row["sources"]) & HELDOUT_SOURCES:
            return "heldout_collection"
        if (
            set(row["group_ids"]) & self.groups
            or set(row["document_ids"]) & self.documents
            or set(row["identity_aliases"]) & self.aliases
        ):
            return "protected_document_family"
        if loose_fingerprint(row["src"]) in self.keys:
            return "protected_input"
        if self.near.match(row):
            return "near_protected_input"
        return None


def split_components(rows, fraction=0.08):
    uf = UnionFind()
    for row in rows:
        values = ["g:" + x for x in row["group_ids"]] + ["a:" + x for x in row["identity_aliases"]]
        for value in values:
            uf.union(row["id"], value)
    components = defaultdict(list)
    for row in rows:
        components[uf.find(row["id"])].append(row)
    counts = Counter(row["genre"] for row in rows)
    target = {genre: max(1, round(count * fraction)) for genre, count in counts.items()}
    chosen, current = set(), Counter()
    for key in sorted(components, key=stable):
        mass = Counter(row["genre"] for row in components[key])
        if (
            sum(abs(current[g] + mass[g] - target[g]) - abs(current[g] - target[g]) for g in mass)
            < 0
        ):
            chosen.add(key)
            current.update(mass)
    valid = [row for key, members in components.items() if key in chosen for row in members]
    train = [row for key, members in components.items() if key not in chosen for row in members]
    # Формулы близких документов также не должны пересекать границу.
    protection = Protection(valid)
    clean, blocked = [], []
    for row in train:
        reason = protection.reason(row)
        if reason:
            blocked.append({"id": row["id"], "reason": reason})
        else:
            clean.append(row)
    return clean, valid, blocked


def balanced_view(
    rows, genre_cap=4000, unknown_cap=400, document_cap=50, source_cap=4000, total_cap=None
):
    buckets = defaultdict(lambda: defaultdict(deque))
    for row in sorted(rows, key=lambda row: stable(row["id"])):
        buckets[row["genre"]][row["context_document"]].append(row)
    result, genre_counts, source_counts, doc_counts = [], Counter(), Counter(), Counter()
    queues = {genre: deque(sorted(docs, key=stable)) for genre, docs in buckets.items()}
    pending_genres = deque(sorted(queues))
    while pending_genres and (total_cap is None or len(result) < total_cap):
        genre = pending_genres.popleft()
        pending, docs = queues[genre], buckets[genre]
        limit = unknown_cap if genre == "unknown" else genre_cap
        doc = pending.popleft()
        row = docs[doc].popleft()
        source = row["provenance"][0]["source"]
        if doc_counts[doc] < document_cap and source_counts[source] < source_cap:
            result.append(row)
            genre_counts[genre] += 1
            source_counts[source] += 1
            doc_counts[doc] += 1
        if docs[doc] and doc_counts[doc] < document_cap and source_counts[source] < source_cap:
            pending.append(doc)
        if pending and genre_counts[genre] < limit:
            pending_genres.append(genre)
    return sorted(result, key=lambda row: row["id"])
