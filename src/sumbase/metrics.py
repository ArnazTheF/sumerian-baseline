from __future__ import annotations

from collections import Counter
from typing import Sequence

import sacrebleu
from rapidfuzz.distance import Levenshtein
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

_TOKENIZER = Tokenizer13a()


def cer(preds: Sequence[Sequence], refs: Sequence[Sequence]) -> float:
    edits = sum(Levenshtein.distance(p, r) for p, r in zip(preds, refs))
    total = sum(len(r) for r in refs)
    return 100.0 * edits / max(total, 1)


def text_metrics(preds: list[str], refs: list[str]) -> dict:
    preds = [p.strip() for p in preds]
    refs = [r.strip() for r in refs]
    return {
        "bleu": round(sacrebleu.corpus_bleu(preds, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(preds, [refs]).score, 2),
        "cer": round(cer(preds, refs), 2),
        "exact_match": round(
            100.0 * sum(p == r for p, r in zip(preds, refs)) / max(len(refs), 1), 2
        ),
        "n": len(refs),
    }


def translation_diagnostics(preds: list[str], refs: list[str]) -> dict:
    """Совпадения слов: мультимножества внутри пар и редакционное выравнивание."""
    if len(preds) != len(refs):
        raise ValueError("Число предсказаний и эталонов различается")
    predicted, reference, matched = Counter(), Counter(), Counter()
    sample_f1 = []
    edits = aligned_matches = aligned_slots = exact = 0
    for prediction, target in zip(preds, refs):
        exact += prediction.strip() == target.strip()
        p, r = _TOKENIZER(prediction).split(), _TOKENIZER(target).split()
        pc, rc = Counter(p), Counter(r)
        common = pc & rc
        predicted.update(pc)
        reference.update(rc)
        matched.update(common)
        overlap = sum(common.values())
        sample_f1.append(2 * overlap / (len(p) + len(r)) if p or r else 1.0)
        operations = Levenshtein.editops(r, p)
        insertions = sum(op.tag == "insert" for op in operations)
        reference_errors = sum(op.tag in {"replace", "delete"} for op in operations)
        edits += len(operations)
        aligned_matches += len(r) - reference_errors
        aligned_slots += len(r) + insertions
    p_count, r_count, true_positive = (
        sum(predicted.values()),
        sum(reference.values()),
        sum(matched.values()),
    )
    empty_match = bool(preds) and p_count == r_count == 0
    precision = true_positive / p_count if p_count else float(empty_match)
    recall = true_positive / r_count if r_count else float(empty_match)
    micro = 2 * true_positive / (p_count + r_count) if p_count + r_count else float(empty_match)
    vocabulary = predicted.keys() | reference.keys()
    macro_types = (
        sum(2 * matched[word] / (predicted[word] + reference[word]) for word in sorted(vocabulary))
        / len(vocabulary)
        if vocabulary
        else float(empty_match)
    )

    def percent(value):
        return round(100 * value, 2)

    return {
        "accuracy": percent(exact / len(preds) if preds else 0.0),
        "token_precision_micro": percent(precision),
        "token_recall_micro": percent(recall),
        "token_f1_micro": percent(micro),
        "token_f1_macro_types": percent(macro_types),
        "token_f1_macro_examples": percent(sum(sample_f1) / len(sample_f1) if sample_f1 else 0.0),
        "aligned_token_accuracy": percent(
            aligned_matches / aligned_slots if aligned_slots else float(empty_match)
        ),
        "wer": round(100 * edits / max(r_count, 1), 2),
    }


def extended_text_metrics(preds: list[str], refs: list[str]) -> dict:
    return {**text_metrics(preds, refs), **translation_diagnostics(preds, refs)}
