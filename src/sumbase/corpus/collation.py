"""Сверка пар с текстом публикации; без оценки истинности перевода."""

import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .parsers import fingerprint, ws


def clean_editorial_target(text):
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"^\((?:Contender|Opponent|Speaker|Teacher|Pupil|Student):\)\s*", "", text)
    trailing = re.search(
        r"\[Akk\.:\]\s*\(Akkadian line (?:uninscribed|missing|illegible)\)\s*$", text, flags=re.I
    )
    if trailing:
        text = text[: trailing.start()].rstrip(" ,")
    # Скобки внутри явно помеченного буквального пояснения учитываем отдельно.
    starts = list(re.finditer(r"\(\s*lit\.", text, re.I))
    for match in reversed(starts):
        depth, end = 0, None
        for i in range(match.start(), len(text)):
            depth += (text[i] == "(") - (text[i] == ")")
            if depth == 0:
                end = i + 1
                break
        if end is not None:
            before, after = text[: match.start()], text[end:]
            if after and after[0] in ".,;:!?":
                before = before.rstrip()
            text = before + after
    text = re.sub(r"\(colophon\)", "", text, flags=re.I)
    return ws(text)


def source_key(text):
    text = re.sub(
        r"\(\$\s*(?:blank space|single ruling|double ruling)\s*\$\)", "", text, flags=re.I
    )
    return fingerprint(text)


def primary_atf(path, source, wanted):
    result = {}
    occurrences = Counter()
    uid = current = None
    surface = column = ""
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        text = raw.strip()
        header = re.match(r"&([PQX]\d+)\s*=", text)
        if header:
            tid = header[1]
            occurrences[tid] += 1
            uid = (
                source + ":" + tid + (f":edition{occurrences[tid]}" if occurrences[tid] > 1 else "")
            )
            surface = column = ""
            current = None
        elif text.startswith("@column"):
            column, current = text[1:], None
        elif text.startswith("@"):
            surface, column, current = text[1:], "", None
        elif text.startswith(("$", ">>", "#atf: lang")):
            current = None
        elif text.startswith("#tr.en:") and current is not None and uid in wanted:
            current["targets"].append(text.partition(":")[2].strip())
        else:
            match = re.match(r"(\S+)\.\s+(.+)", text)
            if match and uid in wanted:
                lid = f"{surface}/{column}/{match[1]}"
                current = {"src": match[2], "targets": []}
                result.setdefault(uid, defaultdict(list))[lid].append(current)
            elif match:
                current = None
    return result


def annotated_lines(data):
    result, current = {}, None

    def visit(nodes):
        nonlocal current
        for node in nodes:
            if node.get("type") == "line-start":
                current = None
                if node.get("ref"):
                    current = {"forms": [], "lemmas": []}
                    result[node["ref"]] = current
            elif node.get("node") == "l":
                if current is None and "." in node.get("ref", ""):
                    current = {"forms": [], "lemmas": []}
                    result[node["ref"].rsplit(".", 1)[0]] = current
                if current is None:
                    continue
                form = node.get("f", {})
                if form.get("form"):
                    current["forms"].append(form["form"])
                    current["lemmas"].append(
                        {key: form.get(key) for key in ("form", "lang", "cf", "gw", "sense", "pos")}
                    )
            visit(node.get("cdl", []))

    visit(data.get("cdl", []))
    return {
        lid: [{"src": " ".join(line["forms"]), "lemmas": line["lemmas"], "targets": []}]
        for lid, line in result.items()
    }


def html_targets(path):
    from lxml import html

    tree = html.fromstring(Path(path).read_bytes())
    result = {}
    for cell in tree.xpath('//*[@id][contains(concat(" ",normalize-space(@class)," ")," xtr ")]'):
        for node in list(cell.xpath(".//*")):
            classes = set(node.get("class", "").split())
            if (
                classes & {"note", "notelink", "xtr-label"}
                or "showNote" in node.get("onmouseover", "")
                or node.tag == "script"
            ):
                if node.getparent() is not None:
                    node.drop_tree()
        result[cell.get("id")] = ws(cell.text_content())
    return result


class PrimaryEditions:
    def __init__(self, root, wanted, documents):
        self.root = Path(root)
        self.docs = documents
        decisions_path = self.root / "curation/editorial_decisions.jsonl"
        self.edit_cases = (
            {
                d["case_id"]: d
                for line in decisions_path.read_text().splitlines()
                if (d := json.loads(line)).get("action") == "select_target"
            }
            if decisions_path.exists()
            else {}
        )
        self.lines, self.targets = {}, {}
        for path, source in (
            ("cdli/cdliatf_unblocked.atf", "cdli"),
            ("mtaac/dataset/original/sumerian_translated.atf", "mtaac_atf"),
        ):
            self.lines.update(primary_atf(self.root / "raw" / path, source, wanted))
        by_archive = defaultdict(list)
        for uid in wanted:
            record = documents.get(uid, {})
            if uid.startswith("oracc/") and record.get("raw_member"):
                by_archive[record["raw_file"]].append(uid)
        for path, uids in by_archive.items():
            with zipfile.ZipFile(path) as archive:
                for uid in uids:
                    record = documents[uid]
                    self.lines[uid] = annotated_lines(
                        json.loads(archive.read(record["raw_member"]))
                    )
                    project, tid = uid.removeprefix("oracc/").rsplit(":", 1)
                    html_path = self.root / "raw/translations" / project / (tid + ".html")
                    if html_path.exists():
                        self.targets[uid] = html_targets(html_path)

    def check(self, row):
        provenance = row.get("provenance", [])
        if not provenance and row.get("segment"):
            segment, uid = row["segment"], row["document"]
            provenance = [
                {
                    "document": uid,
                    "segment_id": uid + ":" + segment["id"],
                    "line_ids": segment.get("line_ids", []),
                    "target_original": segment["tgt"],
                }
            ]
            row = {"src": segment["src"], "tgt": segment["tgt"]}
        if not provenance:
            return {
                "primary_match": False,
                "issues": ["provenance_missing"],
                "semantic_review": "not_assessed",
            }
        by_doc, issues, lexical = defaultdict(list), [], []
        for prov in provenance:
            uid = prov["document"]
            line_ids = prov.get("line_ids", [])
            if not line_ids:
                issues.append("line_identity_missing")
                continue
            selected = []
            for lid in line_ids:
                candidates = self.lines.get(uid, {}).get(lid, [])
                if len(candidates) != 1:
                    issues.append("primary_line_missing_or_ambiguous")
                else:
                    selected.append(candidates[0])
                    lexical.extend(candidates[0].get("lemmas", []))
            target_anchor = prov.get("original_line_ids", line_ids)[-1]
            expected = prov.get("target_original", prov.get("target", row["tgt"]))
            if uid.startswith("oracc/"):
                cell_id = prov["segment_id"].removeprefix(uid + ":")
                targets = [self.targets.get(uid, {}).get(cell_id, "")]
            else:
                targets = [
                    target
                    for line in self.lines.get(uid, {}).get(target_anchor, [])
                    for target in line["targets"]
                ]
            if ws(expected) not in {ws(target) for target in targets}:
                issues.append("published_target_mismatch")
            if "target_edited" in prov:
                decision = self.edit_cases.get(prov.get("target_edit_case"), {})
                if (
                    decision.get("target") != prov["target_edited"]
                    or ws(decision.get("expected_target", "")) != ws(expected)
                    or prov["target_edited"] not in expected
                ):
                    issues.append("target_edit_not_supported_by_decision")
            by_doc[uid].append(
                {
                    "src": "\n".join(line["src"] for line in selected),
                    "target": clean_editorial_target(prov.get("target_edited", expected)),
                }
            )
        source_matches = target_matches = joint_match = False
        for values in by_doc.values():
            for start in range(len(values)):
                for end in range(start + 1, min(len(values), start + 6) + 1):
                    selected = values[start:end]
                    sm = source_key("\n".join(item["src"] for item in selected)) == source_key(
                        row["src"]
                    )
                    tm = ws(
                        "\n".join(item["target"] for item in selected)
                    ) == clean_editorial_target(row["tgt"])
                    source_matches |= sm
                    target_matches |= tm
                    joint_match |= sm and tm
        if not source_matches:
            issues.append("assembled_source_mismatch")
        if not target_matches:
            issues.append("assembled_target_mismatch")
        if source_matches and target_matches and not joint_match:
            issues.append("source_and_target_from_different_occurrences")
        langs = sorted({lemma.get("lang", "und") for lemma in lexical if lemma.get("lang")})
        if any(not lang.startswith("sux") for lang in langs):
            issues.append("annotated_non_sumerian_word")
        annotated = [
            lemma for lemma in lexical if lemma.get("gw") and lemma.get("pos") not in {"X", "u"}
        ]
        return {
            "primary_match": not issues,
            "issues": sorted(set(issues)),
            "languages": langs,
            "annotation_words": len(lexical),
            "lemmatized_words": len(annotated),
            "lexical_evidence": annotated,
            "semantic_review": "not_assessed_by_collation",
        }


def assessment_coverage(row, decisions):
    assessed, total = 0, 0
    case_ids = set()
    for prov in row.get("provenance", []):
        total += 1
        matches = []
        for case in decisions.get(prov.get("text_id"), []):
            if case["action"] not in {
                "accept_as_published",
                "select_target",
                "keep_source_span",
                "extend_source_span",
            }:
                continue
            scope = case.get("new_line_ids", case.get("line_ids", []))
            if set(prov["line_ids"]) <= set(scope):
                matches.append(case["case_id"])
        if matches:
            assessed += 1
            case_ids.update(matches)
    status = "not_individually_assessed"
    if total and assessed == total:
        status = "casewise_editorial_assessment"
    elif assessed:
        status = "partly_casewise_assessed"
    return {
        "status": status,
        "assessed_provenance_spans": assessed,
        "total_provenance_spans": total,
        "case_ids": sorted(case_ids),
        "expert_certified": False,
    }
