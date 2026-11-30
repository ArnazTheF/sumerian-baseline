"""Разбиение перевода по коллекциям с проверкой прежнего обучения."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from .parsers import loose_fingerprint
from .quality import shingles

EDITORIAL = re.compile(
    r"too fragmentary|no translation possible|not translated|untranslatable", re.I
)


def groups(rows):
    return {group for row in rows for group in row.get("group_ids", [])}


def documents(rows):
    return {p["document"] for row in rows for p in row.get("provenance", []) if p.get("document")}


def sources(rows):
    return {source for row in rows for source in row.get("sources", [])}


def keys(rows):
    return {loose_fingerprint(row["src"]) for row in rows}


def identities(rows):
    return {row["id"] for row in rows}


class NearIndex:
    def __init__(self, rows):
        self.rows = list({loose_fingerprint(row["src"]): row for row in rows}.values())
        self.features = [shingles(row["src"]) for row in self.rows]
        index = defaultdict(list)
        for i, features in enumerate(self.features):
            for feature in features:
                index[feature].append(i)
        self.index = {key: values for key, values in index.items() if len(values) <= 100}

    def match(self, row):
        features = shingles(row["src"])
        candidates = Counter(i for feature in features for i in self.index.get(feature, ()))
        for i, _ in candidates.most_common(30):
            other = self.features[i]
            shared = len(features & other)
            jaccard = shared / max(1, len(features | other))
            containment = shared / max(1, min(len(features), len(other)))
            if jaccard >= 0.8 or (shared >= 12 and containment >= 0.95):
                return self.rows[i]["id"]
        return None


def clean(row):
    target = row["tgt"].strip()
    return (
        target.lower() not in {"", "xxx", "..."}
        and not EDITORIAL.search(target)
        and bool(re.search(r"[A-Za-z]", target))
        and bool(loose_fingerprint(row["src"]))
    )


def overlap(left, right):
    return {
        name: len(function(left) & function(right))
        for name, function in (
            ("ids", identities),
            ("groups", groups),
            ("documents", documents),
            ("normalized_inputs", keys),
        )
    }


def build_source_holdout(
    train, validation_pool, test_pool, prior_seen, heldout_sources, heldout_groups=None
):
    heldout_sources = set(heldout_sources)
    all_rows = train + validation_pool + test_pool
    heldout_groups = set(heldout_groups or ()) | groups(
        [row for row in all_rows if set(row.get("sources", [])) & heldout_sources]
    )
    excluded = []

    def remove(row, stage, reason, match=None):
        excluded.append(
            {
                "id": row["id"],
                "stage": stage,
                "reason": reason,
                "group_ids": row.get("group_ids", []),
                "match": match,
            }
        )

    prior_groups, prior_documents, prior_keys = (
        groups(prior_seen),
        documents(prior_seen),
        keys(prior_seen),
    )
    prior_ids = identities(prior_seen)
    prior_index = NearIndex(prior_seen)
    candidates = []
    blocked_test_groups = set()
    for row in test_pool:
        row_sources = set(row.get("sources", []))
        if not row_sources or not row_sources <= heldout_sources:
            continue
        reason, match = None, None
        if not clean(row):
            reason = "invalid_translation"
        elif (
            set(row.get("group_ids", [])) & prior_groups
            or documents([row]) & prior_documents
            or row["id"] in prior_ids
            or loose_fingerprint(row["src"]) in prior_keys
        ):
            reason = "previously_used_object_or_text"
        else:
            match = prior_index.match(row)
            if match:
                reason = "near_previous_data"
        if reason:
            remove(row, "test", reason, match)
            if reason != "invalid_translation":
                blocked_test_groups.update(row.get("group_ids", []))
        else:
            candidates.append(row)
    test = []
    for row in candidates:
        if set(row.get("group_ids", [])) & blocked_test_groups:
            remove(row, "test", "related_to_previous_data")
        else:
            test.append(row)
    del prior_index
    if not test:
        raise ValueError("Нет независимых тестовых примеров")

    test_groups, test_documents, test_keys = groups(test), documents(test), keys(test)
    test_index = NearIndex(test)
    valid = []
    for row in validation_pool:
        reason, match = None, None
        if (
            set(row.get("sources", [])) & heldout_sources
            or set(row.get("group_ids", [])) & heldout_groups
        ):
            reason = "test_collection"
        elif not clean(row):
            reason = "invalid_translation"
        elif (
            set(row.get("group_ids", [])) & test_groups
            or documents([row]) & test_documents
            or loose_fingerprint(row["src"]) in test_keys
        ):
            reason = "test_overlap"
        else:
            match = test_index.match(row)
            if match:
                reason = "near_test"
        if reason:
            remove(row, "valid", reason, match)
        else:
            valid.append(row)
    if not valid:
        raise ValueError("Валидационная выборка пуста")

    protected = valid + test
    protected_groups, protected_documents, protected_keys = (
        groups(protected),
        documents(protected),
        keys(protected),
    )
    protected_ids = identities(protected)
    protected_index = NearIndex(protected)
    filtered_train = []
    for row in train:
        reason, match = None, None
        if (
            set(row.get("sources", [])) & heldout_sources
            or set(row.get("group_ids", [])) & heldout_groups
        ):
            reason = "test_collection"
        elif not clean(row):
            reason = "invalid_translation"
        elif (
            set(row.get("group_ids", [])) & protected_groups
            or documents([row]) & protected_documents
            or row["id"] in protected_ids
            or loose_fingerprint(row["src"]) in protected_keys
        ):
            reason = "heldout_overlap"
        else:
            match = protected_index.match(row)
            if match:
                reason = "near_heldout"
        if reason:
            remove(row, "train", reason, match)
        else:
            filtered_train.append(row)

    if not filtered_train:
        raise ValueError("Обучающая выборка пуста")
    splits = {"train": filtered_train, "valid": valid, "test": test}
    for name, rows in splits.items():
        rows.sort(key=lambda row: row["id"])
        if len(identities(rows)) != len(rows) or len(keys(rows)) != len(rows):
            raise ValueError(f"Повторяющиеся записи: {name}")
    audit = {
        f"{left}_{right}": overlap(splits[left], splits[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    audit["test_previous_data"] = overlap(test, prior_seen)
    audit["test_train_source_overlap"] = sorted(sources(test) & sources(filtered_train))
    audit["test_valid_source_overlap"] = sorted(sources(test) & sources(valid))
    if any(
        any(value.values()) if isinstance(value, dict) else bool(value) for value in audit.values()
    ):
        raise ValueError(f"Пересечения в разбиении: {audit}")
    return splits, audit, excluded
