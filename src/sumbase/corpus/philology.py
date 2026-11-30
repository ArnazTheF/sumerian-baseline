"""Типы текстов, редакторские риски и контекстные единицы перевода."""

import re
from collections import Counter, defaultdict
from copy import deepcopy

from .parsers import fingerprint
from .translation_pairs import pair_flags, stable

TYPE_NAMES = {
    "administrative": "Учётные документы",
    "legal_contract": "Правовые документы",
    "model_contract": "Учебные договоры",
    "letter": "Письма",
    "royal_inscription": "Царские надписи",
    "seal_inscription": "Легенды печатей",
    "lexical_list": "Лексические списки",
    "mathematical": "Математика и метрология",
    "ritual": "Заклинания и ритуалы",
    "hymn": "Гимны и литургии",
    "proverb": "Пословицы и загадки",
    "literary": "Литература",
    "school_mixed": "Смешанные учебные тексты",
    "year_name_list": "Списки названий лет",
    "medical_recipe": "Медицинские рецепты",
    "school_other": "Учебные, тип не установлен",
    "unknown": "Тип не установлен",
}


def reviewed_candidates(rows, release, decisions):
    """Допуск по точному содержимому и границам проверенной пары."""
    cases = {d["reviewed_unit_id"]: d for d in decisions if d.get("reviewed_unit_id")}

    def key(row):
        spans = tuple(sorted((p["document"], tuple(p["line_ids"])) for p in row["provenance"]))
        return row["id"], row["src"], row["tgt"], spans

    allowed = set()
    for row in release:
        case = cases.get(row["id"], {})
        if (
            case.get("action") != "accept_as_published"
            or case.get("reviewed_src") != row["src"]
            or case.get("reviewed_tgt") != row["tgt"]
        ):
            raise ValueError(f"Нет действующего допуска пары: {row['id']}")
        allowed.add(key(row))
    return [row for row in rows if key(row) in allowed]


def document_type(record):
    meta = record.get("metadata", {})
    genre = str(meta.get("genre", "")).lower()
    subgenre = str(meta.get("subgenre", "")).lower()
    project = record.get("source", "")
    evidence = {
        "document": record["uid"],
        "genre": meta.get("genre"),
        "subgenre": meta.get("subgenre"),
        "project": project,
        "designation": meta.get("designation", record.get("title")),
    }
    school = "school" in genre or project == "oracc/obmc"
    if project == "oracc/obmc":
        typ, rule = "model_contract", "specialist_project_obmc"
    elif "seal" in subgenre or "cdli seals" in str(meta.get("designation", "")).lower():
        typ, rule = "seal_inscription", "catalogue_seal_subgenre"
    elif "year name" in subgenre:
        typ, rule = "year_name_list", "catalogue_year_name_list"
    elif "letter" in subgenre:
        typ, rule = "letter", "catalogue_letter_subgenre"
    elif re.search(r"proverb|riddle", subgenre) and re.search(r"math|calc", genre + " " + subgenre):
        typ, rule = "school_mixed", "mixed_math_and_proverb_catalogue"
        school = True
    elif re.search(r"proverb|riddle", subgenre):
        typ, rule = "proverb", "catalogue_proverb_subgenre"
    elif re.search(r"hymn|liturg|lament", subgenre):
        typ, rule = "hymn", "catalogue_hymn_subgenre"
    elif re.search(r"medical", genre + " " + subgenre):
        typ, rule = "medical_recipe", "catalogue_medical_subgenre"
    elif project == "oracc/dccmt" or re.search(
        r"math|metrolog|calculation", genre + " " + subgenre
    ):
        typ, rule = "mathematical", "mathematical_catalogue_or_project"
    elif "administrative" in subgenre and school:
        typ, rule = "administrative", "school_administrative_subgenre"
    else:
        typ, rule = "unknown", "unresolved"
        for candidate, pattern in (
            ("letter", r"letter"),
            ("ritual", r"incant|ritual|prayer"),
            ("royal_inscription", r"royal|monument"),
            ("lexical_list", r"lexical"),
            ("legal_contract", r"legal|jurid"),
            ("administrative", r"administr|economic"),
            ("literary", r"literar"),
            ("school_other", r"school"),
        ):
            if re.search(pattern, genre):
                typ, rule = candidate, "catalogue_genre"
                break
        if typ in {"unknown", "school_other"}:
            for prefix, candidate in (
                ("oracc/epsd2/literary", "literary"),
                ("oracc/dsst", "literary"),
                ("oracc/dcclt", "lexical_list"),
                ("oracc/blms", "ritual"),
            ):
                if project == prefix:
                    typ, rule = candidate, "specialist_project"
                    break
    return {
        "document_type": typ,
        "content_type": typ,
        "transmission_context": "school" if school else "not_specified",
        "document_type_rule": rule,
        "document_type_confidence": (
            "unresolved"
            if typ in {"unknown", "school_other", "school_mixed"}
            else "catalogue_supported"
        ),
        "document_type_evidence": evidence,
    }


def editorial_risks(row):
    source, target = row["src"], row["tgt"]
    flags = pair_flags(row)
    if re.search(r"\(\s*(?:Sum(?:erian)?|Akk(?:adian)?|AI)\s*\)", target, re.I):
        flags.append("parallel_interpretations_in_reference")
    if re.search(r"\[(?:Akk|Sum)[^\]]*\]|\(Akk\.", target, re.I):
        flags.append("parallel_interpretations_in_reference")
    if re.search(r"too fragmentary|not translated|no translation|unintelligible", target, re.I):
        flags.append("editorial_status_not_translation")
    if re.search(
        r"\b(?:NABU|MSL|UET|ZA|JCS)\s*\d|\b(?:Attinger|Civil)\b.*\b(?:see|translat|FS|ZA|NABU)|\bsee\s+(?:Attinger|Civil)\b",
        target,
        re.I,
    ) or re.fullmatch(r"\(\d{4}\),?\s*\d+\s+n\.\s*\d+\.?", target):
        flags.append("bibliographic_note_not_translation")
    if re.search(
        r"^\s*(?:For this (?:auxiliary |grammatical )?construction see|the expression .+ see|DUGUD in .+ copy)",
        target,
        re.I,
    ):
        flags.append("bibliographic_note_not_translation")
    if re.search(r"\b(?:var\.|variant reading|alternative translation|lit\.)", target, re.I):
        flags.append("embedded_editorial_explanation")
    if re.search(r"\bPN[₀-₉0-9]*\b", target):
        flags.append("anonymized_names_in_reference")
    visible = re.findall(r"[A-Za-zšĝŋḫṣṭŠĜŊḪṢṬ]+", source)
    readable = [word for word in visible if word.lower() not in {"x", "n"}]
    if visible and len(readable) / len(visible) < 0.55:
        flags.append("source_mostly_unreadable")
    lexical = [word for word in readable if word.lower() not in {"d", "m", "f", "ki"}]
    if len(lexical) <= 2 and re.search(r"\.\.\.|…", target) and len(target.split()) <= 4:
        flags.append("fragment_without_translation_context")
    if re.search(r"\b\d+(?:\.\d+)?\s+lit(?:er|re)s?\b", target, re.I) and not re.search(
        r"\b(?:barig|ban2|sila3|gur|guru7)\b", fingerprint(source)
    ):
        flags.append("capacity_supplied_without_source_unit")
    return sorted(set(flags))


def document_language_risks(record):
    text = "\n".join(fingerprint(line["text"]) for line in record["lines"])
    if re.search(r"a-na[^\n]{0,80}qi2?-bi2?-ma", text) and re.search(r"\bum-ma\b", text):
        return ["akkadian_letter_formula_despite_sumerian_tag"]
    return []


def unit_role(row):
    src, tgt = fingerprint(row["src"]), row["tgt"]
    if re.search(r"colophon", tgt, re.I):
        return "colophon"
    if re.match(r"(?:mu\s|iti\s|u4\s)", src) and re.match(
        r"\[?\s*(?:(?:of )?(?:the )?(?:year|month|day)|it is the .*day)", tgt, re.I
    ):
        return "date_formula"
    if re.match(r"igi\s", src):
        return "witness_list"
    if re.fullmatch(r"\s*incantation(?: formula)?[.:;]?\s*", tgt, re.I):
        return "rubric"
    if row["document_type"] == "seal_inscription":
        return "seal_legend"
    if row["document_type"] == "lexical_list":
        return "lexical_entry"
    if len(row["src"].split()) <= 2 and re.fullmatch(
        r"[\s\[\]().,;:'’\-A-ZŠĜŊḪṢṬÀ-Ža-zšĝŋḫṣṭ]+", tgt
    ):
        words = re.findall(r"[A-Za-zšĝŋḫṣṭŠĜŊḪṢṬ]+", tgt)
        if (
            words
            and all(word[0].isupper() for word in words)
            and not any(
                word.lower()
                in {"the", "a", "an", "he", "she", "it", "you", "i", "one", "two", "three"}
                for word in words
            )
        ):
            return "name_only_review"
    return "translation"


def combine_units(units):
    if len(units) == 1:
        return deepcopy(units[0])
    row = deepcopy(units[0])
    row["src"] = "\n".join(item["src"] for item in units)
    row["src_original"] = "\n".join(item["src_original"] for item in units)
    row["tgt"] = "\n".join(item["tgt"] for item in units)
    row["references"] = [row["tgt"]]
    row["id"] = stable(fingerprint(row["src"]))[:24]
    row["line_ids"] = [lid for item in units for lid in item["line_ids"]]
    row["provenance"] = [p for item in units for p in item["provenance"]]
    row["component_ids"] = [item["id"] for item in units]
    row["curation_decisions"] = sorted(
        {case for item in units for case in item.get("curation_decisions", [])}
    )
    row["editorial_annotations"] = [
        note for item in units for note in item.get("editorial_annotations", [])
    ]
    if row["curation_decisions"]:
        row["review_status"] = "partly_edition_checked_not_expert_certified"
    row["alignment"] = "consecutive_editorial_line_translations"
    row["alignment_status"] = "composed_from_attached_translations_not_new_sentence_alignment"
    row["unit_type"] = "block"
    row["context_next"] = units[-1]["context_next"]
    row["context_line_ids"]["next"] = units[-1]["context_line_ids"]["next"]
    row["src_bytes"], row["tgt_bytes"] = len(row["src"].encode()), len(row["tgt"].encode())
    row.pop("src_ascii", None)
    return row


def pack_document(units, lines, source_limit=440, target_limit=700, max_lines=6):
    positions = {line["id"]: i for i, line in enumerate(lines)}
    ordered = sorted(units, key=lambda row: positions[row["line_ids"][0]])
    result, current = [], []
    for row in ordered:
        candidate = combine_units(current + [row])
        join = bool(current)
        if current:
            previous = current[-1]
            left = lines[positions[previous["line_ids"][-1]]]
            right = lines[positions[row["line_ids"][0]]]

            def location(line):
                if "surface" in line:
                    return (line.get("surface"), line.get("column"))
                return re.sub(r"\s*\d+[^\s]*$", "", line.get("label", "")) or None

            join = (
                positions[right["id"]] == positions[left["id"]] + 1
                and location(left) is not None
                and location(left) == location(right)
                and left.get("section") == right.get("section")
                and not row.get("boundary_before")
                and previous["content_type"] == row["content_type"]
                and previous["unit_role"] == row["unit_role"] == "translation"
                and previous["unit_type"] == row["unit_type"] == "line"
                and previous["alignment"] == row["alignment"] == "atf_inline_line"
                and candidate["src_bytes"] <= source_limit
                and candidate["tgt_bytes"] <= target_limit
                and len(candidate["line_ids"]) <= max_lines
            )
        if current and not join:
            result.append(combine_units(current))
            current = []
        current.append(row)
    if current:
        result.append(combine_units(current))
    return result


def training_tier(row):
    if row["content_type"] in {"unknown", "school_other", "school_mixed"}:
        return "auxiliary"
    if row["unit_role"] != "translation":
        return "auxiliary"
    return "main"


def final_unit_role(row):
    if row["unit_role"] != "translation":
        return row["unit_role"]
    if len(row["src"].split()) <= 2:
        return "short_isolated_fragment"
    lines = row["src"].splitlines()
    if (
        row["document_type"] == "royal_inscription"
        and len(lines) >= 2
        and sum(bool(re.search(r"(?:-ta|-sze3)[#?!]*$", fingerprint(line))) for line in lines)
        / len(lines)
        >= 0.75
    ):
        return "itinerary"
    return row["unit_role"]


def select_training(rows, auxiliary_fraction=0.15, document_cap=40, type_cap=None):
    counts = Counter(row["content_type"] for row in rows if row["training_tier"] == "main")
    if not counts:
        raise ValueError("Нет основных переводческих пар")
    # Ограничиваем доминирующие типы; редкие примеры не копируем.
    median = sorted(counts.values())[len(counts) // 2]
    cap = type_cap if type_cap is not None else max(1000, min(2500, median * 6))
    pools = defaultdict(list)
    for row in rows:
        pools[(row["training_tier"], row["content_type"])].append(row)
    main, aux, per_doc, per_family = [], [], Counter(), Counter()
    per_type = Counter()
    for (tier, typ), bucket in sorted(
        pools.items(), key=lambda item: (item[0][0] != "main", item[0][1])
    ):
        selected = []
        for row in sorted(bucket, key=lambda item: stable(item["id"])):
            if type_cap is not None and per_type[typ] >= type_cap:
                break
            doc = row["context_document"]
            families = row.get("group_ids") or ["document:" + doc]
            if per_doc[doc] >= document_cap or any(per_family[g] >= document_cap for g in families):
                continue
            selected.append(row)
            per_type[typ] += 1
            per_doc[doc] += 1
            per_family.update(families)
            if len(selected) >= (cap if tier == "main" else max(20, cap // 8)):
                break
        (main if tier == "main" else aux).extend(selected)
    limit = int(len(main) * auxiliary_fraction / (1 - auxiliary_fraction))
    aux = sorted(aux, key=lambda row: stable(row["id"]))[:limit]
    return sorted(main + aux, key=lambda row: row["id"])


def reserve_missing_types(train, valid):
    available = {row["content_type"] for row in valid}
    reservations, gaps = [], []
    for typ in sorted({row["content_type"] for row in train} - available):
        if typ in {"unknown", "school_other", "school_mixed", "seal_inscription", "lexical_list"}:
            continue
        members = [row for row in train if row["content_type"] == typ]
        by_group = defaultdict(list)
        for row in members:
            by_group[row["group_ids"][0]].append(row)
        if len(by_group) < 2:
            gaps.append(
                {
                    "content_type": typ,
                    "reason": "single_document_family_cannot_split_without_leakage",
                }
            )
            continue
        target = max(3, round(len(members) * 0.1))
        group = min(by_group, key=lambda key: (abs(len(by_group[key]) - target), stable(key)))
        selected = set(by_group[group][0]["group_ids"])
        aliases = set(by_group[group][0]["identity_aliases"])
        while True:
            related = [
                row
                for row in train
                if set(row["group_ids"]) & selected or set(row["identity_aliases"]) & aliases
            ]
            expanded = selected | {g for row in related for g in row["group_ids"]}
            expanded_aliases = aliases | {a for row in related for a in row["identity_aliases"]}
            if expanded == selected and expanded_aliases == aliases:
                break
            selected, aliases = expanded, expanded_aliases
        moved = [
            row
            for row in train
            if set(row["group_ids"]) & selected or set(row["identity_aliases"]) & aliases
        ]
        moving_ids = {id(row) for row in moved}
        if not any(row["content_type"] == typ and id(row) not in moving_ids for row in train):
            gaps.append(
                {"content_type": typ, "reason": "connected_families_cannot_split_without_leakage"}
            )
            continue
        train = [row for row in train if id(row) not in moving_ids]
        for row in moved:
            row["split"] = "valid"
        valid.extend(moved)
        reservations.append(
            {"content_type": typ, "group_ids": sorted(selected), "moved_units": len(moved)}
        )
    return train, valid, reservations, gaps


def epoch_order(rows, seed=42, epoch=0, batch_size=8, window=128):
    import random

    rng = random.Random(seed + epoch)
    if batch_size < 1:
        raise ValueError("Размер батча должен быть положительным")
    window = max(batch_size, (window // batch_size) * batch_size)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    batches = []
    # Локальные корзины длин уменьшают padding без фиксированного порядка эпох.
    for start in range(0, len(indices), window):
        bucket = indices[start : start + window]
        bucket.sort(
            key=lambda i: (rows[i]["src_bytes"] + rows[i]["tgt_bytes"], rows[i]["tgt_bytes"])
        )
        batches.extend(bucket[i : i + batch_size] for i in range(0, len(bucket), batch_size))
    tail = [batch for batch in batches if len(batch) < batch_size]
    batches = [batch for batch in batches if len(batch) == batch_size]
    rng.shuffle(batches)
    return [i for batch in batches + tail for i in batch]


def padding_cost(rows, order, batch_size=8):
    real, padded = 0, 0
    for start in range(0, len(order), batch_size):
        batch = [rows[i] for i in order[start : start + batch_size]]
        for field in ("src_bytes", "tgt_bytes"):
            lengths = [row[field] + 1 for row in batch]
            real += sum(lengths)
            padded += max(lengths) * len(lengths)
    return {
        "real_bytes": real,
        "padded_bytes": padded,
        "padding_fraction": 1 - real / max(1, padded),
    }
