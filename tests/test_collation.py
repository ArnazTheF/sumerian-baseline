"""Колляция и редакторские пометы на реальных типах ошибок."""

import tempfile
import unittest
from pathlib import Path

from sumbase.corpus.collation import (
    PrimaryEditions,
    annotated_lines,
    assessment_coverage,
    clean_editorial_target,
    primary_atf,
)
from sumbase.corpus.philology import editorial_risks


class CollationTests(unittest.TestCase):
    def editions(self):
        value = PrimaryEditions.__new__(PrimaryEditions)
        value.lines = {
            "cdli:P000001": {
                "a": [{"src": "lugal", "targets": ["king,"]}],
                "b": [{"src": "e2", "targets": ["house."]}],
                "c": [{"src": "lugal", "targets": ["king,"]}],
            }
        }
        value.targets, value.edit_cases = {}, {}
        return value

    def row(self, src, tgt, lines):
        return {
            "src": src,
            "tgt": tgt,
            "provenance": [
                {
                    "document": "cdli:P000001",
                    "segment_id": "cdli:P000001:" + lid,
                    "line_ids": [lid],
                    "target_original": "king," if lid in {"a", "c"} else "house.",
                }
                for lid in lines
            ],
        }

    def test_punctuation_is_preserved_inside_a_block(self):
        self.assertEqual(clean_editorial_target("king,"), "king,")
        self.assertTrue(
            self.editions().check(self.row("lugal\ne2", "king,\nhouse.", ["a", "b"]))[
                "primary_match"
            ]
        )

    def test_control_markup_does_not_change_quantities(self):
        self.assertEqual(
            clean_editorial_target("2 \x05billy\x05 goats, 12th\x05 day;"),
            "2 billy goats, 12th day;",
        )

    def test_repeated_formula_does_not_duplicate_target(self):
        self.assertTrue(
            self.editions().check(self.row("lugal", "king,", ["a", "c"]))["primary_match"]
        )

    def test_source_and_target_must_match_the_same_occurrence(self):
        result = self.editions().check(self.row("lugal", "house.", ["a", "b"]))
        self.assertIn("source_and_target_from_different_occurrences", result["issues"])

    def test_nested_literal_note_keeps_main_translation(self):
        self.assertEqual(
            clean_editorial_target('He swore (lit. he said "(this is my) canal").'), "He swore."
        )
        self.assertEqual(
            clean_editorial_target("3 sheep (for the king),"), "3 sheep (for the king),"
        )

    def test_bibliographic_year_is_not_confused_with_a_quantity(self):
        self.assertIn(
            "bibliographic_note_not_translation",
            editorial_risks({"src": "lugal", "tgt": "(2002), 190 n. 532."}),
        )
        self.assertNotIn(
            "bibliographic_note_not_translation",
            editorial_risks({"src": "2(disz) udu", "tgt": "2"}),
        )
        self.assertIn(
            "bibliographic_note_not_translation",
            editorial_risks(
                {"src": "lugal", "tgt": "For this auxiliary construction see Attinger ZA 95, 244."}
            ),
        )

    def test_unrecorded_target_edit_is_rejected(self):
        row = self.row("lugal", "ruler", ["a"])
        row["provenance"][0]["target_edited"] = "ruler"
        self.assertIn("target_edit_not_supported_by_decision", self.editions().check(row)["issues"])

    def test_atf_preserves_multiple_translations_but_not_gap_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.atf"
            path.write_text(
                "&P000001 = t\n#atf: lang sux\n1. lugal\n#tr.en: king\n#tr.en: see Attinger NABU 2018\n$ broken\n#tr.en: no source\n"
            )
            rows = primary_atf(path, "cdli", {"cdli:P000001"})
            self.assertEqual(
                rows["cdli:P000001"]["//1"][0]["targets"], ["king", "see Attinger NABU 2018"]
            )

    def test_missing_cdl_line_ref_does_not_crash(self):
        data = {
            "cdl": [
                {"type": "line-start"},
                {
                    "node": "l",
                    "ref": "P000001.3.1",
                    "f": {"lang": "sux", "form": "lugal", "gw": "king"},
                },
            ]
        }
        self.assertEqual(annotated_lines(data)["P000001.3"][0]["src"], "lugal")

    def test_primary_match_is_not_an_individual_philological_review(self):
        row = self.row("lugal", "king,", ["a"])
        self.assertTrue(self.editions().check(row)["primary_match"])
        status = assessment_coverage(row, {})
        self.assertEqual(status["status"], "not_individually_assessed")
        self.assertFalse(status["expert_certified"])

    def test_one_reviewed_line_does_not_certify_the_entire_block(self):
        row = self.row("lugal\ne2", "king,\nhouse.", ["a", "b"])
        for prov in row["provenance"]:
            prov["text_id"] = "P000001"
        status = assessment_coverage(
            row,
            {
                "P000001": [
                    {"case_id": "a-only", "action": "accept_as_published", "line_ids": ["a"]}
                ]
            },
        )
        self.assertEqual(status["status"], "partly_casewise_assessed")
        self.assertEqual(status["assessed_provenance_spans"], 1)


if __name__ == "__main__":
    unittest.main()
