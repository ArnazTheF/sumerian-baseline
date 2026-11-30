"""Проверки редакторской сборки и порядка уникальных примеров."""

import random
import unittest
from copy import deepcopy

from sumbase.corpus.philology import (
    document_language_risks,
    document_type,
    editorial_risks,
    epoch_order,
    pack_document,
    padding_cost,
    reserve_missing_types,
    reviewed_candidates,
    select_training,
)
from sumbase.corpus.translation_pairs import make_pair, stable


def record(source="cdli", genre="School", subgenre=""):
    return {
        "uid": source + ":P000001",
        "source": source,
        "text_id": "P000001",
        "metadata": {"genre": genre, "subgenre": subgenre},
        "lines": [
            {
                "id": str(i),
                "text": f"lugal e2 {i}",
                "language": "sux",
                "surface": "obv",
                "column": "1",
            }
            for i in range(8)
        ],
    }


def units(doc):
    result = []
    for line in doc["lines"]:
        row = make_pair(
            doc,
            {
                "id": line["id"],
                "line_ids": [line["id"]],
                "src": line["text"],
                "tgt": "The king built a house " + line["id"],
                "alignment": "atf_inline_line",
            },
            "g",
        )
        row.update(document_type(doc), unit_role="translation", training_tier="main")
        result.append(row)
    return result


class PhilologyTests(unittest.TestCase):
    def test_genre_cap_includes_auxiliary_pairs(self):
        rows = units(record())
        for row in rows[4:]:
            row["training_tier"] = "auxiliary"
        selected = select_training(rows, type_cap=4, auxiliary_fraction=0.5)
        self.assertEqual(len(selected), 4)

    def test_release_does_not_replenish_from_unreviewed_pool(self):
        rows = units(record())
        accepted = rows[0]
        case = {
            "reviewed_unit_id": accepted["id"],
            "action": "accept_as_published",
            "reviewed_src": accepted["src"],
            "reviewed_tgt": accepted["tgt"],
        }
        self.assertEqual(reviewed_candidates(rows, [accepted], [case]), [accepted])

    def test_changed_content_or_spans_require_new_review(self):
        accepted = units(record())[0]
        case = {
            "reviewed_unit_id": accepted["id"],
            "action": "accept_as_published",
            "reviewed_src": accepted["src"],
            "reviewed_tgt": accepted["tgt"],
        }
        changed = []
        for field in ("src", "tgt"):
            row = deepcopy(accepted)
            row[field] += " changed"
            changed.append(row)
        row = deepcopy(accepted)
        row["provenance"][0]["line_ids"] = ["another-line"]
        changed.append(row)
        self.assertEqual(reviewed_candidates(changed, [accepted], [case]), [])

    def test_revoked_acceptance_invalidates_release(self):
        accepted = units(record())[0]
        case = {
            "reviewed_unit_id": accepted["id"],
            "action": "defer",
            "reviewed_src": accepted["src"],
            "reviewed_tgt": accepted["tgt"],
        }
        with self.assertRaises(ValueError):
            reviewed_candidates([accepted], [accepted], [case])

    def test_school_is_context_not_a_single_genre(self):
        self.assertEqual(document_type(record("oracc/obmc"))["document_type"], "model_contract")
        self.assertEqual(document_type(record(subgenre="Hymn to Nisaba"))["document_type"], "hymn")
        self.assertEqual(
            document_type(record(subgenre="Proverbs Collection 6"))["document_type"], "proverb"
        )
        self.assertEqual(
            document_type(record(subgenre="metrological notations"))["document_type"],
            "mathematical",
        )
        self.assertEqual(
            document_type(record(subgenre="metrological notations"))["transmission_context"],
            "school",
        )
        self.assertEqual(document_type(record(genre="Letter"))["document_type"], "letter")

    def test_mixed_catalogue_is_not_silently_assigned_to_math(self):
        self.assertEqual(
            document_type(record(genre="Mathematical", subgenre="calc., proverb"))["document_type"],
            "school_mixed",
        )

    def test_capacity_conversion_requires_source_unit_not_equal_digits(self):
        self.assertIn(
            "capacity_supplied_without_source_unit",
            editorial_risks({"src": "1(disz) tug2", "tgt": "60 litres and a garment"}),
        )
        self.assertNotIn(
            "capacity_supplied_without_source_unit",
            editorial_risks({"src": "1(barig) sze", "tgt": "60 litres of barley"}),
        )

    def test_commentary_and_anonymization_are_explicit_risks(self):
        self.assertIn(
            "parallel_interpretations_in_reference",
            editorial_risks({"src": "lugal", "tgt": "(Sum) king (Akk) ruler"}),
        )
        self.assertIn(
            "anonymized_names_in_reference", editorial_risks({"src": "ur-{d}nanna", "tgt": "PN"})
        )
        self.assertIn(
            "editorial_status_not_translation",
            editorial_risks(
                {"src": "lugal e2", "tgt": "(Lines 4-6 too fragmentary for translation)"}
            ),
        )

    def test_akkadian_opening_overrides_unreliable_sumerian_tag(self):
        doc = record(genre="Letter")
        doc["lines"][0]["text"] = "a-na lu-zi-na qi2-bi-ma"
        doc["lines"][1]["text"] = "um-ma mi3-szu-gal"
        self.assertTrue(document_language_risks(doc))
        doc["lines"][0]["text"] = "lu2-zi-na-ra u3-na-a-du11"
        self.assertFalse(document_language_risks(doc))

    def test_pack_preserves_attached_targets_and_never_crosses_missing_line(self):
        doc = record(genre="Literary")
        rows = units(doc)
        packed = pack_document(rows[:2] + rows[3:5], doc["lines"])
        self.assertEqual([r["line_ids"] for r in packed], [["0", "1"], ["3", "4"]])
        self.assertEqual(packed[0]["tgt"], rows[0]["tgt"] + "\n" + rows[1]["tgt"])
        self.assertEqual(len(packed[0]["provenance"]), 2)
        self.assertEqual(packed[0]["context_line_ids"]["next"], ["2"])

    def test_pack_respects_surface_role_and_source_byte_limit(self):
        doc = record(genre="Literary")
        doc["lines"][1]["surface"] = "rev"
        rows = units(doc)
        rows[2]["unit_role"] = "colophon"
        packed = pack_document(rows[:4], doc["lines"], source_limit=20)
        self.assertEqual(len(packed), 4)

    def test_oracc_columns_are_checked_from_labels(self):
        doc = record(genre="Literary")
        for i, line in enumerate(doc["lines"]):
            line.pop("surface")
            line.pop("column")
            line["label"] = "o i 1" if i == 0 else "o ii " + str(i)
        packed = pack_document(units(doc)[:2], doc["lines"])
        self.assertEqual(len(packed), 2)

    def test_atf_sections_and_native_translation_units_are_not_joined(self):
        doc = record(genre="Literary")
        doc["lines"][0]["section"] = 1
        doc["lines"][1]["section"] = 2
        self.assertEqual(len(pack_document(units(doc)[:2], doc["lines"])), 2)
        rows = units(doc)[2:4]
        for row in rows:
            row["alignment"] = "oracc_html_rowspan"
        self.assertEqual(len(pack_document(rows, doc["lines"])), 2)

    def test_length_order_is_a_changing_permutation_and_reduces_padding(self):
        rows = [
            {"id": str(i), "src_bytes": 10 + i * 4, "tgt_bytes": 10 + i * 6} for i in range(256)
        ]
        order = epoch_order(rows)
        self.assertEqual(sorted(order), list(range(256)))
        self.assertNotEqual(order, epoch_order(rows, epoch=1))
        plain = list(range(256))
        random.Random(42).shuffle(plain)
        self.assertLess(
            padding_cost(rows, order)["padded_bytes"], padding_cost(rows, plain)["padded_bytes"]
        )
        uneven = epoch_order(rows[:37], batch_size=8)
        self.assertEqual(sorted(uneven), list(range(37)))
        for start in range(0, 32, 8):
            self.assertEqual(uneven[start : start + 8], sorted(uneven[start : start + 8]))
        other_size = epoch_order(rows[:37], batch_size=3, window=8)
        self.assertEqual(sorted(other_size), list(range(37)))

    def test_auxiliary_cap_and_document_cap_without_replacement(self):
        rows = []
        for i in range(1000):
            rows.append(
                {
                    "id": stable(str(i)),
                    "training_tier": "main" if i < 500 else "auxiliary",
                    "content_type": "literary" if i < 500 else "lexical_list",
                    "context_document": str(i // 10),
                }
            )
        selected = select_training(rows, document_cap=4)
        self.assertEqual(len(selected), len({r["id"] for r in selected}))
        self.assertLessEqual(
            sum(r["training_tier"] == "auxiliary" for r in selected) / len(selected), 0.15
        )
        from collections import Counter

        self.assertLessEqual(max(Counter(r["context_document"] for r in selected).values()), 4)

    def test_global_document_cap_across_main_and_auxiliary_types(self):
        rows = [
            {
                "id": str(i),
                "training_tier": "main" if i < 50 else "auxiliary",
                "content_type": "literary" if i < 50 else "seal_inscription",
                "context_document": "same",
            }
            for i in range(100)
        ]
        self.assertLessEqual(len(select_training(rows, document_cap=8)), 8)

    def test_missing_type_gets_a_whole_dev_family(self):
        rows = [
            {
                "id": str(i),
                "content_type": "hymn",
                "group_ids": [str(i // 3)],
                "identity_aliases": [str(i // 3)],
            }
            for i in range(9)
        ]
        train, valid, reservations, gaps = reserve_missing_types(rows, [])
        self.assertTrue(train and valid and reservations)
        self.assertFalse(
            {g for r in train for g in r["group_ids"]} & {g for r in valid for g in r["group_ids"]}
        )
        self.assertEqual(len(train) + len(valid), len(rows))
        self.assertFalse(gaps)

    def test_multiple_witnesses_share_one_family_quota(self):
        rows = [
            {
                "id": str(i),
                "training_tier": "main",
                "content_type": "literary",
                "context_document": str(i // 10),
                "group_ids": ["composition"],
            }
            for i in range(100)
        ]
        self.assertEqual(len(select_training(rows, document_cap=8)), 8)

    def test_one_medical_family_is_not_split_into_lines(self):
        rows = [
            {
                "id": str(i),
                "content_type": "medical_recipe",
                "group_ids": ["same"],
                "identity_aliases": ["same"],
            }
            for i in range(10)
        ]
        train, valid, reservations, gaps = reserve_missing_types(rows, [])
        self.assertEqual(train, rows)
        self.assertFalse(valid or reservations)
        self.assertEqual(gaps[0]["content_type"], "medical_recipe")


if __name__ == "__main__":
    unittest.main()
