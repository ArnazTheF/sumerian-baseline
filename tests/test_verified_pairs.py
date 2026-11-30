"""Регрессии выравнивания, защиты документов и уникальной балансировки."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from sumbase.corpus.build import ingest_mtaac_pairs
from sumbase.corpus.parsers import atf_documents, oracc_html_segments
from sumbase.corpus.translation_pairs import (
    Protection,
    balanced_view,
    make_pair,
    merge_pairs,
    pair_flags,
    split_components,
)


def example(doc="P000001", source="lugal", target="king", genre="royal"):
    record = {
        "uid": "cdli:" + doc,
        "text_id": doc,
        "source": "cdli",
        "aliases": [doc],
        "metadata": {"genre": genre},
        "licence": "test",
        "lines": [
            {"id": "obv/1", "text": source, "language": "sux", "surface": "obv", "column": ""}
        ],
    }
    segment = {
        "id": "obv/1",
        "line_ids": ["obv/1"],
        "src": source,
        "tgt": target,
        "alignment": "atf_inline_line",
    }
    return make_pair(record, segment, "group:" + doc)


class VerifiedPairsTests(unittest.TestCase):
    def test_missing_line_and_reference_cannot_reuse_previous_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.atf"
            path.write_text(
                "&P000001 = test\n#atf: lang sux\n1. lugal\n#tr.en: king\n>>Q000123 1\n$ 1 line missing\n#tr.en: missing translation\n2. e2\n#tr.en: house\n"
            )
            row = next(atf_documents(path, "test", "test"))
            self.assertEqual(
                [(s["src"], s["tgt"]) for s in row["segments"]],
                [("lugal", "king"), ("e2", "house")],
            )

    def test_flat_parallel_is_exposure_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "mtaac/dataset"
            base.mkdir(parents=True)
            (base / "pll.sum").write_text("Q000388 102\nlugal\n")
            (base / "pll.eng").write_text("long wrong translation\nking\n")
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE exposure(key,kind,PRIMARY KEY(key,kind))")
            ingested = []
            ingest_mtaac_pairs(root, lambda x: ingested.extend(x), db)
            self.assertEqual(ingested, [])
            self.assertEqual(db.execute("SELECT count(*) FROM exposure").fetchone()[0], 2)

    def test_metadata_ids_and_suspected_bilingual_go_to_review(self):
        for source in ("Q000388 102", "lugal Q000388 102 e2"):
            self.assertIn(
                "catalogue_reference_in_source", pair_flags({"src": source, "tgt": "king"})
            )
        self.assertIn(
            "suspected_unmarked_akkadian_review",
            pair_flags({"src": "SIKIL-tu ṣir-tu kal-lat", "tgt": "pure bride"}),
        )
        self.assertFalse(pair_flags({"src": "3(disz) udu", "tgt": "3 sheep"}))
        self.assertIn(
            "explicit_non_sumerian",
            pair_flags({"src": "gesz tuku = %a sze-mu-u2", "tgt": "to hear"}),
        )
        self.assertIn("placeholder_target", pair_flags({"src": "lugal", "tgt": "xxx"}))

    def test_short_akkadian_switch_is_excluded_in_atf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.atf"
            path.write_text(
                "&P000001 = test\n#atf: lang sux\n1. lugal = %a szarru\n#tr.en: king\n2. lugal\n#tr.en: king\n"
            )
            row = next(atf_documents(path, "test", "test"))
            self.assertEqual(len(row["segments"]), 1)
            self.assertEqual(row["segments"][0]["src"], "lugal")

    def test_footnote_digits_removed_quantities_preserved(self):
        content = b"""<table><tr id="P000001.1" class="l"><td class="xtr" id="P000001_en.1">3 sheep<a onmouseover="showNote(event)"><span class="notelink">15</span></a> for the king.</td></tr></table>"""
        rows = oracc_html_segments(
            content, [{"id": "P000001.1", "text": "3 udu", "is_sumerian": True}]
        )
        self.assertEqual(rows[0]["tgt"], "3 sheep for the king.")

    def test_paragraph_stays_one_unit_and_context_is_separate(self):
        lines = [
            {"id": str(i), "text": text, "language": "sux", "surface": "obv", "column": "1"}
            for i, text in enumerate(["a", "lugal", "e2", "mu-du3"])
        ]
        record = {"uid": "cdli:P000001", "text_id": "P000001", "source": "cdli", "lines": lines}
        segment = {
            "id": "paragraph",
            "line_ids": ["1", "2"],
            "src": "lugal\ne2",
            "tgt": "the kings temple",
            "alignment": "oracc_html_rowspan",
        }
        row = make_pair(record, segment, "g")
        self.assertEqual(row["unit_type"], "span")
        self.assertEqual(row["src"], "lugal\ne2")
        self.assertEqual(row["context_previous"], "a")
        self.assertEqual(row["context_next"], "mu-du3")
        segment["line_ids"] = ["0", "2"]
        with self.assertRaisesRegex(ValueError, "non_contiguous"):
            make_pair(record, segment, "g")

    def test_conflicting_short_inputs_across_documents_are_not_multireferences(self):
        rows, review = merge_pairs([example(target="king"), example("P000002", target="the King")])
        self.assertEqual(rows, [])
        self.assertEqual(len(review), 2)
        rows, review = merge_pairs([example(target="king"), example(target="the king")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]["references"]), 2)
        self.assertFalse(review)

    def test_family_alias_blocks_another_edition(self):
        row = example("P000002")
        row["identity_aliases"].append("Q000001")
        protection = Protection([], aliases=["Q000001"])
        self.assertEqual(protection.reason(row), "protected_document_family")

    def test_component_split_keeps_all_document_rows_together(self):
        rows = [
            example(f"P{i:06d}", f"word{i} suffix{j}", f"target{i}-{j}")
            for i in range(30)
            for j in range(3)
        ]
        train, valid, _ = split_components(rows, 0.2)
        self.assertTrue(valid)
        self.assertFalse(
            {d for r in train for d in r["document_ids"]}
            & {d for r in valid for d in r["document_ids"]}
        )

    def test_balance_caps_without_replacement(self):
        rows = [
            example(f"P{i:06d}", f"word{i}-{j}", genre="royal" if i < 10 else "literary")
            for i in range(20)
            for j in range(20)
        ]
        selected = balanced_view(rows, genre_cap=30, document_cap=4, source_cap=50)
        self.assertEqual(len({r["id"] for r in selected}), len(selected))
        self.assertLessEqual(len(selected), 50)
        from collections import Counter

        self.assertLessEqual(max(Counter(r["context_document"] for r in selected).values()), 4)
        self.assertLessEqual(max(Counter(r["genre"] for r in selected).values()), 30)


if __name__ == "__main__":
    unittest.main()
