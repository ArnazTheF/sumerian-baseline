"""Соседние строки по явным идентификаторам издания."""

import json
import zlib
from functools import lru_cache

from .corpus.parsers import fingerprint
from .normalize import to_cdli_ascii


def aligned_neighbors(lines, line_ids, focus):
    positions = {line["id"]: i for i, line in enumerate(lines)}
    if not line_ids or any(key not in positions for key in line_ids):
        return {}
    indices = sorted(positions[key] for key in line_ids)
    if indices != list(range(indices[0], indices[-1] + 1)):
        return {}
    selected = [lines[i] for i in indices]
    if fingerprint(" ".join(line["text"] for line in selected)) != fingerprint(focus):
        return {}
    result = {}
    for field, i, anchor in (
        ("context_previous", indices[0] - 1, selected[0]),
        ("context_next", indices[-1] + 1, selected[-1]),
    ):
        if not 0 <= i < len(lines):
            continue
        line = lines[i]
        is_sumerian = line.get("is_sumerian", str(line.get("language", "")).startswith("sux"))
        if not is_sumerian or any(line.get(k) != anchor.get(k) for k in ("surface", "column")):
            continue
        if line.get("text"):
            result[field] = to_cdli_ascii(line["text"])
    return result


class ContextLookup:
    def __init__(self, connection):
        self.connection = connection

    @lru_cache(maxsize=1024)
    def edition(self, document):
        row = self.connection.execute(
            "SELECT group_id,data FROM editions WHERE uid=?", (document,)
        ).fetchone()
        if row:
            return row[0], json.loads(zlib.decompress(row[1]))
        return None, {}

    def get(self, row):
        for provenance in row.get("provenance", []):
            group, edition = self.edition(provenance["document"])
            if group not in row["group_ids"] or not edition.get("lines"):
                continue
            segment = self.connection.execute(
                "SELECT data FROM segments WHERE id=?", (provenance["segment_id"],)
            ).fetchone()
            if not segment:
                continue
            segment = json.loads(zlib.decompress(segment[0]))
            neighbors = aligned_neighbors(edition["lines"], segment.get("line_ids", []), row["src"])
            if neighbors:
                return {
                    **neighbors,
                    "context_document": provenance["document"],
                    "context_line_ids": segment["line_ids"],
                }
        return {}
