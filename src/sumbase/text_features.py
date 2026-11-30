"""Обратимый текстовый кодек и признаки контекста для перевода."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

from .normalize import to_cdli_ascii

DET = re.compile(r"\{([^{}\s]+)\}")
ENTITY = re.compile(r"\{(d|m|f)\}([A-Za-zšĝŋḫŠĜŊḪ0-9'-]+)")
NUMBER = re.compile(r"(?<![\w-])\d+(?:/\d+)?(?:\([^()\s]+\))?(?!\w)")
ESCAPE = re.compile(r"ZZU([0-9A-F]{6})ZZ")
MARKERS = [
    "<FOCUS>",
    "</FOCUS>",
    "<PREV>",
    "</PREV>",
    "<NEXT>",
    "</NEXT>",
    "<LEXICON>",
    "</LEXICON>",
    "<NUM>",
    "</NUM>",
]
DETERMINATIVES = {
    "d",
    "m",
    "f",
    "ki",
    "gesz",
    "gisz",
    "na4",
    "lu2",
    "munus",
    "iti",
    "muszen",
    "kusz",
    "tug2",
    "u2",
    "uruda",
    "urud",
    "dug",
    "id2",
    "i7",
    "iri",
}


def canonical_name(text):
    text = unicodedata.normalize("NFKD", to_cdli_ascii(text))
    return re.sub(r"[^a-z]", "", text.lower())


def make_spec(rows, tokenizer):
    supported = []
    for code in range(33, 127):
        char = chr(code)
        if tokenizer.decode(tokenizer(char, add_special_tokens=False)["input_ids"]) == char:
            supported.append(char)
    assert all(c in supported for c in "ZZU0123456789ABCDEF")
    dets = sorted(
        {m.group(1).lower() for row in rows for m in DET.finditer(row["src"])} & DETERMINATIVES
    )
    occurrences, candidates = Counter(), defaultdict(Counter)
    for row in rows:
        words = re.findall(r"[A-ZÀ-Ž][\wÀ-ž'-]*", row["tgt"])
        by_key = defaultdict(set)
        for word in words:
            by_key[canonical_name(word)].add(word)
        for match in ENTITY.finditer(row["src"]):
            key = canonical_name(match.group(2))
            if len(key) < 3:
                continue
            occurrences[key] += 1
            for word in by_key.get(key, ()):
                candidates[key][word] += 1
    lexicon = {}
    for key, counts in candidates.items():
        word, count = counts.most_common(1)[0]
        if count >= 3 and count / occurrences[key] >= 0.8:
            lexicon[key] = word
    return {
        "version": "focus_context_v1",
        "supported_ascii": "".join(supported),
        "determinatives": dets,
        "special_tokens": MARKERS + [f"<det:{d}>" for d in dets],
        "lexicon": lexicon,
        "lexicon_origin": "training_pairs_only_exact_canonical_name_match",
    }


def encode_plain(text, spec):
    allowed = set(spec["supported_ascii"]) | {" ", "\n", "\t"}
    out = []
    for i, char in enumerate(text):
        if char not in allowed or text.startswith("ZZU", i):
            out.append(f"ZZU{ord(char):06X}ZZ")
        else:
            out.append(char)
    return "".join(out)


def decode_plain(text):
    def replace(match):
        code = int(match.group(1), 16)
        return chr(code) if code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF else match.group()

    return ESCAPE.sub(replace, text)


def encode_source(text, spec, numbers=True, determinatives=True):
    def literal(value):
        if not numbers:
            return encode_plain(value, spec)
        parts, last = [], 0
        for match in NUMBER.finditer(value):
            parts += [
                encode_plain(value[last : match.start()], spec),
                "<NUM>",
                encode_plain(match.group(), spec),
                "</NUM>",
            ]
            last = match.end()
        parts.append(encode_plain(value[last:], spec))
        return "".join(parts)

    parts, last = [], 0
    for match in DET.finditer(text):
        marker = match.group(1).lower()
        parts.append(literal(text[last : match.start()]))
        parts.append(
            f"<det:{marker}>"
            if determinatives and marker in spec["determinatives"]
            else encode_plain(match.group(), spec)
        )
        last = match.end()
    parts.append(literal(text[last:]))
    return "".join(parts)


def render(
    row,
    tokenizer,
    spec,
    limit=512,
    prefix="translate Sumerian to English: ",
    context=True,
    names=True,
    numbers=True,
    determinatives=True,
):
    focus = row.get("src_focus", row["src"])
    result = "<FOCUS>" + encode_source(focus, spec, numbers, determinatives) + "</FOCUS>"
    if len(tokenizer(prefix + result, verbose=False)["input_ids"]) > limit:
        raise ValueError("focus_exceeds_model_limit")
    hints = []
    if names:
        for match in ENTITY.finditer(focus):
            value = spec["lexicon"].get(canonical_name(match.group(2)))
            if value:
                hints.append(match.group(2) + " = " + value)
    if hints:
        addition = "<LEXICON>" + encode_plain("; ".join(dict.fromkeys(hints)), spec) + "</LEXICON>"
        if len(tokenizer(prefix + result + addition, verbose=False)["input_ids"]) <= limit:
            result += addition
    if context:
        for field, tag in (("context_previous", "PREV"), ("context_next", "NEXT")):
            text = row.get(field, "")
            if not text:
                continue
            addition = (
                "<"
                + tag
                + ">"
                + encode_source(text, spec, numbers, determinatives)
                + "</"
                + tag
                + ">"
            )
            if len(tokenizer(prefix + result + addition, verbose=False)["input_ids"]) <= limit:
                result += addition
    return result


def quality_flags(row):
    flags = []
    target, source = row["tgt"], row["src"]
    if re.search(r"\b[PQX]\d{6}[a-z]?\b", source, re.I):
        flags.append("catalogue_reference_in_source")
    if re.search(
        r"(?i)^\s*\(?\s*(random signs|unintelligible|untranslated|untranslatable|too fragmentary|no translation)",
        target,
    ):
        flags.append("editorial_not_translation")
    words = re.findall(r"[A-Za-z]+", source)
    if not any(w.lower() != "x" for w in words):
        flags.append("no_readable_source")
    restored = sum(len(m.group()) for m in re.finditer(r"\[[^\]]*\]", target))
    if restored / max(1, len(target)) > 0.6 and (
        len(words) < 4 or words.count("x") / max(1, len(words)) > 0.5
    ):
        flags.append("mostly_restored_target_without_input")
    if re.search(r"(?i)^\s*\[?\s*incantation", target) and re.search(
        r"\b(?:ara|tu[’']e|muntum|dudumeš|nene[’']ameš)\b", target, re.I
    ):
        flags.append("transliterated_incantation_not_english")
    if re.search(r"\b(?:Ditto|ditto)\b|\(Ura \d", target):
        flags.append("editorial_commentary_review")
    return flags


def fidelity_metrics(predictions, rows, spec):
    number_cases = number_matches = name_cases = name_matches = 0
    number_words = {
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "hundred": "100",
    }

    def numeric_surface(text):
        for word, value in number_words.items():
            text = re.sub(r"\b" + word + r"\b", value, text.lower())
        return Counter(re.findall(r"\b\d+(?:/\d+)?\b", text))

    for prediction, row in zip(predictions, rows):
        target = row.get("tgt_original", row["tgt"])
        values = numeric_surface(target)
        if values:
            number_cases += 1
            number_matches += numeric_surface(prediction) == values
        for match in ENTITY.finditer(row.get("src_focus", row["src"])):
            name = spec["lexicon"].get(canonical_name(match.group(2)))
            if name and canonical_name(name) in canonical_name(target):
                name_cases += 1
                name_matches += canonical_name(name) in canonical_name(prediction)
    return {
        "number_surface_cases": number_cases,
        "number_surface_match_percent": round(100 * number_matches / max(1, number_cases), 2),
        "dictionary_name_cases": name_cases,
        "dictionary_name_match_percent": round(100 * name_matches / max(1, name_cases), 2),
    }
