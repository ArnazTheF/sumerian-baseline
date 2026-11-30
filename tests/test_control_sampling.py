import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_translation_control import fair_take, quality_reason


class ControlSamplingTests(unittest.TestCase):
    def test_sampling_is_unique_and_independent_of_input_order(self):
        rows = [{"id": str(i), "group_ids": [str(i // 3)]} for i in range(30)]
        selected = fair_take(rows, 12)
        self.assertEqual(selected, fair_take(list(reversed(rows)), 12))
        self.assertEqual(len({r["id"] for r in selected}), 12)
        self.assertEqual(len(rows), 30)

    def test_long_work_does_not_fill_the_first_round(self):
        rows = [{"id": str(i), "group_ids": ["long"]} for i in range(20)]
        rows.append({"id": "short", "group_ids": ["short"]})
        self.assertEqual({r["group_ids"][0] for r in fair_take(rows, 2)}, {"long", "short"})

    def test_editorial_note_and_unreadable_source_are_flagged(self):
        self.assertEqual(
            quality_reason({"src": "HA NUN MES x", "tgt": "(random signs?)"}),
            "editorial_only_target",
        )
        self.assertEqual(
            quality_reason({"src": "x x [...]", "tgt": "A full translation"}), "no_readable_source"
        )
        self.assertIsNone(quality_reason({"src": "2(disz) udu", "tgt": "two sheep"}))
