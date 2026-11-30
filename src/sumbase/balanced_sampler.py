"""Веса коллекций и порядок примеров для обучения."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Sampler


def collection_quotas(buckets, max_collection_fraction, max_weight):
    total = sum(len(ids) for ids in buckets.values())
    if not total or not 0 < max_collection_fraction <= 1 or max_weight < 1:
        raise ValueError("Некорректные ограничения балансировки")
    caps = {
        key: min(math.floor(total * max_collection_fraction), math.floor(max_weight * len(ids)))
        for key, ids in buckets.items()
    }
    if sum(caps.values()) < total:
        raise ValueError("Недостаточно данных для заданных ограничений балансировки")
    desired, pending, remaining = {}, set(buckets), float(total)
    while pending:
        mass = sum(math.sqrt(len(buckets[key])) for key in sorted(pending))
        bounded = [
            key
            for key in sorted(pending)
            if remaining * math.sqrt(len(buckets[key])) / mass > caps[key]
        ]
        if not bounded:
            desired.update(
                {key: remaining * math.sqrt(len(buckets[key])) / mass for key in sorted(pending)}
            )
            break
        for key in bounded:
            desired[key] = caps[key]
            remaining -= caps[key]
            pending.remove(key)
    quotas = {key: int(value) for key, value in desired.items()}
    for key in sorted(desired, key=lambda k: (-(desired[k] - int(desired[k])), k)):
        if sum(quotas.values()) == total:
            break
        if quotas[key] < caps[key]:
            quotas[key] += 1
    assert sum(quotas.values()) == total
    return quotas


class CollectionLossWeights:
    def __init__(self, rows, max_collection_fraction=0.6, max_weight=12):
        buckets = defaultdict(list)
        for i, row in enumerate(rows):
            buckets[row.get("sources", ["unknown"])[0]].append(i)
        self.counts = {key: len(ids) for key, ids in buckets.items()}
        self.quotas = collection_quotas(buckets, max_collection_fraction, max_weight)
        self.weights = {key: self.quotas[key] / count for key, count in self.counts.items()}

    def for_row(self, row):
        return self.weights[row.get("sources", ["unknown"])[0]]


class UniqueEpochSampler(Sampler):
    def __init__(self, rows, seed=42, audit_path=None, length_grouping=False, batch_size=8):
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("В обучающем пуле есть повторные id")
        self.rows, self.seed, self.epoch = rows, seed, 0
        self.length_grouping, self.batch_size = length_grouping, batch_size
        self.audit_path = Path(audit_path) if audit_path else None

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        if self.length_grouping:
            from .corpus.philology import epoch_order

            indices = epoch_order(self.rows, self.seed, self.epoch, self.batch_size)
        else:
            indices = list(range(len(self.rows)))
            random.Random(self.seed + self.epoch).shuffle(indices)
        assert len(set(indices)) == len(self.rows)
        if self.audit_path:
            record = {
                "epoch": self.epoch,
                "planned_examples": len(indices),
                "unique_indices": len(set(indices)),
                "max_occurrences": 1,
                "order_sha256": hashlib.sha256(
                    "\n".join(self.rows[i]["id"] for i in indices).encode()
                ).hexdigest(),
            }
            with self.audit_path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        return iter(indices)


class BalancedCollectionSampler(Sampler):
    def __init__(self, rows, seed=42, max_collection_fraction=0.6, max_repeats=12):
        self.rows, self.seed, self.epoch = rows, seed, 0
        buckets = defaultdict(list)
        for i, row in enumerate(rows):
            buckets[row.get("sources", ["unknown"])[0]].append(i)
        self.buckets = dict(buckets)
        self.quotas = collection_quotas(buckets, max_collection_fraction, max_repeats)
        self.orders = {
            key: sorted(
                ids, key=lambda i: hashlib.sha256(f"{seed}:{rows[i]['id']}".encode()).hexdigest()
            )
            for key, ids in buckets.items()
        }

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        indices = []
        for key, order in sorted(self.orders.items()):
            count = self.quotas[key]
            offset = self.epoch * count % len(order)
            indices.extend(order[(offset + i) % len(order)] for i in range(count))
        random.Random(self.seed + self.epoch).shuffle(indices)
        return iter(indices)
