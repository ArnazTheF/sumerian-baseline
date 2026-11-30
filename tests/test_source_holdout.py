import unittest

from sumbase.corpus.holdout import NearIndex, build_source_holdout


def row(identity, text, source, group, target="English translation"):
    return {
        "id": identity,
        "src": text,
        "tgt": target,
        "sources": [source],
        "group_ids": [group],
        "provenance": [{"document": identity, "url": "https://example.org/" + identity}],
    }


class SourceHoldoutTests(unittest.TestCase):
    def test_duplicate_history_does_not_hide_a_near_match(self):
        text = " ".join(f"word{i}" for i in range(20))
        previous = [row(str(i), text, "old", "old-work") for i in range(101)]
        index = NearIndex(previous)
        self.assertIsNotNone(index.match(row("test", text + " extension", "heldout", "new-work")))

    def test_source_alias_and_related_document_are_excluded(self):
        test = row("test", "unique test text", "heldout", "test-work")
        alias = row("alias", "another edition", "training", "other-work")
        alias["sources"].append("heldout")
        train = [
            row("train", "training content", "training", "train-work"),
            alias,
            row("witness", "different witness", "training", "test-work"),
        ]
        valid = [
            row("valid", "validation content", "validation", "valid-work"),
            row("bad-valid", "heldout content", "heldout", "heldout-work"),
        ]
        splits, audit, _ = build_source_holdout(train, valid, [test], [], {"heldout"})
        self.assertEqual([r["id"] for r in splits["train"]], ["train"])
        self.assertEqual([r["id"] for r in splits["valid"]], ["valid"])
        self.assertEqual(audit["test_train_source_overlap"], [])

    def test_normalized_match_blocks_entire_test_work(self):
        previous = [row("previous", "szag4", "old", "old-work")]
        test = [
            row("collision", "šag₄", "heldout", "blocked"),
            row("same-work", "other paragraph", "heldout", "blocked"),
            row("fresh", "unseen test content", "heldout", "fresh-work"),
        ]
        train = [row("train", "training content", "training", "train-work")]
        valid = [row("valid", "validation content", "validation", "valid-work")]
        splits, _, _ = build_source_holdout(train, valid, test, previous, {"heldout"})
        self.assertEqual([r["id"] for r in splits["test"]], ["fresh"])

    def test_near_duplicate_blocks_related_paragraphs(self):
        text = " ".join(f"word{i}" for i in range(20))
        previous = [row("previous", text, "old", "old-work")]
        test = [
            row("near", text + " extension", "heldout", "blocked"),
            row("related", "different text", "heldout", "blocked"),
            row("fresh", "fresh independent paragraph", "heldout", "fresh-work"),
        ]
        train = [row("train", "training content", "training", "train-work")]
        valid = [row("valid", "validation content", "validation", "valid-work")]
        splits, _, excluded = build_source_holdout(train, valid, test, previous, {"heldout"})
        self.assertEqual([r["id"] for r in splits["test"]], ["fresh"])
        self.assertTrue(any(r["reason"] == "near_previous_data" for r in excluded))

    def test_placeholder_and_editorial_notes_are_not_gold(self):
        train = [
            row("train", "training content", "training", "train-work"),
            row("bad-train", "some text", "training", "other", "xxx"),
        ]
        valid = [
            row("valid", "validation content", "validation", "valid-work"),
            row("bad-valid", "another text", "validation", "third", "Too fragmentary to translate"),
        ]
        test = [row("test", "independent test", "heldout", "test-work")]
        splits, _, _ = build_source_holdout(train, valid, test, [], {"heldout"})
        self.assertEqual(len(splits["train"]), 1)
        self.assertEqual(len(splits["valid"]), 1)


if __name__ == "__main__":
    unittest.main()
