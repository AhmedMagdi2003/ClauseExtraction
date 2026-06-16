#!/usr/bin/env python3
"""Explore CUAD-style training data and clause-category co-occurrences."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


CATEGORY_IN_QUESTION_RE = re.compile(r'related to "([^"]+)"')
ID_CATEGORY_RE = re.compile(r"__(.+?)(?:_\d+)?$")

DEFAULT_REPORT_EXCLUDES = {
    "Document Name",
    "Parties",
}


@dataclass(frozen=True)
class AnswerSpan:
    title: str
    category: str
    start: int
    end: int
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load CUAD/SQuAD-style data, profile category coverage, and find "
            "document-level plus span-level category co-occurrences."
        )
    )
    parser.add_argument(
        "--input",
        default="data/train_separate_questions.json",
        help="Path to a CUAD/SQuAD-style JSON file.",
    )
    parser.add_argument(
        "--descriptions",
        default="data/category_descriptions.csv",
        help="Optional category descriptions CSV.",
    )
    parser.add_argument(
        "--out-dir",
        default="reports/training_data_exploration",
        help="Directory where CSV summaries and the markdown report are written.",
    )
    parser.add_argument(
        "--window-chars",
        type=int,
        default=300,
        help="Character distance used for near-span clause co-occurrence.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of rows to include in the markdown report sections.",
    )
    return parser.parse_args()


def clean_prefixed(value: str, prefix: str) -> str:
    value = (value or "").strip()
    if value.lower().startswith(prefix.lower()):
        return value[len(prefix) :].strip()
    return value


def normalize_answer_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def category_key(category: str) -> str:
    return re.sub(r"\s+", " ", category.strip().lower())


def canonical_category(category: str, descriptions: dict[str, dict[str, str]]) -> str:
    canonical_by_key = {category_key(name): name for name in descriptions}
    return canonical_by_key.get(category_key(category), category)


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "data" in payload:
        records = payload["data"]
    else:
        records = payload
    if not isinstance(records, list):
        raise ValueError(f"{path} does not contain a list-like data payload")
    return records


def load_descriptions(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}

    descriptions: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            category = clean_prefixed(
                row.get("Category (incl. context and answer)", ""), "Category:"
            )
            if not category:
                continue
            descriptions[category] = {
                "description": clean_prefixed(row.get("Description", ""), "Description:"),
                "answer_format": clean_prefixed(
                    row.get("Answer Format", ""), "Answer Format:"
                ),
                "group": clean_prefixed(row.get("Group", ""), "Group:"),
            }
    return descriptions


def extract_category(qa: dict[str, Any]) -> str:
    question = qa.get("question") or ""
    question_match = CATEGORY_IN_QUESTION_RE.search(question)
    if question_match:
        return question_match.group(1).strip()

    qid = qa.get("id") or ""
    id_match = ID_CATEGORY_RE.search(qid)
    if id_match:
        return id_match.group(1).strip()
    return qid.strip() or "UNKNOWN"


def iter_qas(records: Iterable[dict[str, Any]]) -> Iterable[tuple[str, str, dict[str, Any]]]:
    for doc in records:
        title = doc.get("title", "")
        for paragraph in doc.get("paragraphs", []):
            context = paragraph.get("context", "")
            for qa in paragraph.get("qas", []):
                yield title, context, qa


def answer_distance(a: AnswerSpan, b: AnswerSpan) -> int:
    if max(a.start, b.start) < min(a.end, b.end):
        return 0
    return max(a.start, b.start) - min(a.end, b.end)


def overlap(a: AnswerSpan, b: AnswerSpan) -> bool:
    return max(a.start, b.start) < min(a.end, b.end)


def sorted_pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def pct(part: float, whole: float) -> str:
    if not whole:
        return "0.0%"
    return f"{(part / whole) * 100:.1f}%"


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    descriptions_path = Path(args.descriptions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_json_records(input_path)
    descriptions = load_descriptions(descriptions_path)

    qas_total = 0
    impossible_total = 0
    positive_qas_total = 0
    answer_spans_total = 0
    context_chars = 0
    paragraphs_total = 0

    category_qas: Counter[str] = Counter()
    category_impossible: Counter[str] = Counter()
    category_positive_qas: Counter[str] = Counter()
    category_answer_spans: Counter[str] = Counter()
    category_docs: dict[str, set[str]] = defaultdict(set)
    category_answer_texts: dict[str, Counter[str]] = defaultdict(Counter)
    doc_categories: dict[str, set[str]] = defaultdict(set)
    spans_by_doc: dict[str, list[AnswerSpan]] = defaultdict(list)

    for doc in records:
        title = doc.get("title", "")
        for paragraph in doc.get("paragraphs", []):
            paragraphs_total += 1
            context = paragraph.get("context", "")
            context_chars += len(context)
            for qa in paragraph.get("qas", []):
                qas_total += 1
                category = canonical_category(extract_category(qa), descriptions)
                category_qas[category] += 1
                answers = qa.get("answers") or []
                is_impossible = bool(qa.get("is_impossible")) or not answers
                if is_impossible:
                    impossible_total += 1
                    category_impossible[category] += 1
                    continue

                positive_qas_total += 1
                category_positive_qas[category] += 1
                category_docs[category].add(title)
                doc_categories[title].add(category)

                for answer in answers:
                    text = answer.get("text") or ""
                    start = answer.get("answer_start")
                    if not isinstance(start, int):
                        continue
                    span = AnswerSpan(
                        title=title,
                        category=category,
                        start=start,
                        end=start + len(text),
                        text=text,
                    )
                    answer_spans_total += 1
                    category_answer_spans[category] += 1
                    category_answer_texts[category][normalize_answer_text(text)] += 1
                    spans_by_doc[title].append(span)

    all_categories = sorted(set(category_qas) | set(descriptions))
    doc_count = len(records)

    label_rows: list[dict[str, Any]] = []
    for category in all_categories:
        desc = descriptions.get(category, {})
        answer_text_counter = category_answer_texts.get(category, Counter())
        examples = [
            answer for answer, _ in answer_text_counter.most_common(3) if answer
        ]
        docs_with_answer = len(category_docs.get(category, set()))
        label_rows.append(
            {
                "category": category,
                "group": desc.get("group", ""),
                "answer_format": desc.get("answer_format", ""),
                "description": desc.get("description", ""),
                "qa_rows": category_qas.get(category, 0),
                "positive_qa_rows": category_positive_qas.get(category, 0),
                "impossible_qa_rows": category_impossible.get(category, 0),
                "answer_spans": category_answer_spans.get(category, 0),
                "documents_with_answer": docs_with_answer,
                "document_coverage": pct(docs_with_answer, doc_count),
                "unique_answer_texts": len(answer_text_counter),
                "sample_answer_texts": " | ".join(examples),
            }
        )

    label_rows.sort(
        key=lambda row: (
            -int(row["documents_with_answer"]),
            row["category"],
        )
    )
    write_csv(
        out_dir / "label_summary.csv",
        [
            "category",
            "group",
            "answer_format",
            "description",
            "qa_rows",
            "positive_qa_rows",
            "impossible_qa_rows",
            "answer_spans",
            "documents_with_answer",
            "document_coverage",
            "unique_answer_texts",
            "sample_answer_texts",
        ],
        label_rows,
    )

    doc_pair_counts: Counter[tuple[str, str]] = Counter()
    for categories in doc_categories.values():
        for cat_a, cat_b in combinations(sorted(categories), 2):
            doc_pair_counts[(cat_a, cat_b)] += 1

    doc_pair_rows: list[dict[str, Any]] = []
    for (cat_a, cat_b), support_docs in doc_pair_counts.items():
        docs_a = len(category_docs[cat_a])
        docs_b = len(category_docs[cat_b])
        union_docs = docs_a + docs_b - support_docs
        support_rate = support_docs / doc_count if doc_count else 0.0
        prob_a = docs_a / doc_count if doc_count else 0.0
        prob_b = docs_b / doc_count if doc_count else 0.0
        lift = support_rate / (prob_a * prob_b) if prob_a and prob_b else 0.0
        doc_pair_rows.append(
            {
                "category_a": cat_a,
                "category_b": cat_b,
                "support_docs": support_docs,
                "docs_a": docs_a,
                "docs_b": docs_b,
                "confidence_a_to_b": f"{support_docs / docs_a:.4f}" if docs_a else "0.0000",
                "confidence_b_to_a": f"{support_docs / docs_b:.4f}" if docs_b else "0.0000",
                "jaccard": f"{support_docs / union_docs:.4f}" if union_docs else "0.0000",
                "lift": f"{lift:.4f}",
            }
        )

    doc_pair_rows.sort(
        key=lambda row: (
            -int(row["support_docs"]),
            -float(row["lift"]),
            row["category_a"],
            row["category_b"],
        )
    )
    write_csv(
        out_dir / "document_cooccurrence_pairs.csv",
        [
            "category_a",
            "category_b",
            "support_docs",
            "docs_a",
            "docs_b",
            "confidence_a_to_b",
            "confidence_b_to_a",
            "jaccard",
            "lift",
        ],
        doc_pair_rows,
    )

    span_pair_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "span_pair_count": 0,
            "near_count": 0,
            "overlap_count": 0,
            "same_text_count": 0,
            "doc_titles": set(),
            "near_doc_titles": set(),
            "distances": [],
            "sample_title": "",
            "sample_a_text": "",
            "sample_b_text": "",
            "sample_distance_chars": "",
        }
    )

    for title, spans in spans_by_doc.items():
        for span_a, span_b in combinations(spans, 2):
            if span_a.category == span_b.category:
                continue
            cat_a, cat_b = sorted_pair(span_a.category, span_b.category)
            pair = (cat_a, cat_b)
            distance = answer_distance(span_a, span_b)
            same_text = normalize_answer_text(span_a.text) == normalize_answer_text(span_b.text)
            is_overlap = overlap(span_a, span_b)
            is_near = distance <= args.window_chars
            if not (same_text or is_overlap or is_near):
                continue

            stats = span_pair_stats[pair]
            stats["span_pair_count"] += 1
            stats["doc_titles"].add(title)
            stats["distances"].append(distance)
            if is_near:
                stats["near_count"] += 1
                stats["near_doc_titles"].add(title)
            if is_overlap:
                stats["overlap_count"] += 1
            if same_text:
                stats["same_text_count"] += 1
            if not stats["sample_title"]:
                first = span_a if span_a.category == cat_a else span_b
                second = span_b if span_a.category == cat_a else span_a
                stats["sample_title"] = title
                stats["sample_a_text"] = normalize_answer_text(first.text)[:300]
                stats["sample_b_text"] = normalize_answer_text(second.text)[:300]
                stats["sample_distance_chars"] = distance

    span_pair_rows: list[dict[str, Any]] = []
    for (cat_a, cat_b), stats in span_pair_stats.items():
        distances = stats["distances"]
        span_pair_rows.append(
            {
                "category_a": cat_a,
                "category_b": cat_b,
                "span_pair_count": stats["span_pair_count"],
                "near_count": stats["near_count"],
                "near_doc_count": len(stats["near_doc_titles"]),
                "overlap_count": stats["overlap_count"],
                "same_text_count": stats["same_text_count"],
                "doc_count": len(stats["doc_titles"]),
                "min_distance_chars": min(distances) if distances else "",
                "avg_distance_chars": f"{mean(distances):.1f}" if distances else "",
                "sample_title": stats["sample_title"],
                "sample_a_text": stats["sample_a_text"],
                "sample_b_text": stats["sample_b_text"],
                "sample_distance_chars": stats["sample_distance_chars"],
            }
        )

    span_pair_rows.sort(
        key=lambda row: (
            -int(row["same_text_count"]),
            -int(row["overlap_count"]),
            -int(row["near_count"]),
            row["category_a"],
            row["category_b"],
        )
    )
    write_csv(
        out_dir / "span_cooccurrence_pairs.csv",
        [
            "category_a",
            "category_b",
            "span_pair_count",
            "near_count",
            "near_doc_count",
            "overlap_count",
            "same_text_count",
            "doc_count",
            "min_distance_chars",
            "avg_distance_chars",
            "sample_title",
            "sample_a_text",
            "sample_b_text",
            "sample_distance_chars",
        ],
        span_pair_rows,
    )

    write_report(
        out_dir=out_dir,
        input_path=input_path,
        doc_count=doc_count,
        paragraphs_total=paragraphs_total,
        context_chars=context_chars,
        qas_total=qas_total,
        positive_qas_total=positive_qas_total,
        impossible_total=impossible_total,
        answer_spans_total=answer_spans_total,
        all_categories=all_categories,
        label_rows=label_rows,
        doc_pair_rows=doc_pair_rows,
        span_pair_rows=span_pair_rows,
        top_n=args.top_n,
        window_chars=args.window_chars,
    )

    print(f"Loaded: {input_path}")
    print(f"Contracts: {doc_count}")
    print(f"Categories: {len(all_categories)}")
    print(f"QA rows: {qas_total} ({positive_qas_total} positive, {impossible_total} impossible)")
    print(f"Answer spans: {answer_spans_total}")
    print(f"Wrote: {out_dir}")


def format_table(rows: list[dict[str, Any]], columns: list[str], max_rows: int) -> list[str]:
    selected = rows[:max_rows]
    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in selected:
        values = []
        for column in columns:
            value = str(row.get(column, ""))
            value = value.replace("|", "/").replace("\n", " ")
            values.append(value)
        lines.append("| " + " | ".join(values) + " |")
    return lines


def exclude_report_categories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("category_a") not in DEFAULT_REPORT_EXCLUDES
        and row.get("category_b") not in DEFAULT_REPORT_EXCLUDES
    ]


def write_report(
    out_dir: Path,
    input_path: Path,
    doc_count: int,
    paragraphs_total: int,
    context_chars: int,
    qas_total: int,
    positive_qas_total: int,
    impossible_total: int,
    answer_spans_total: int,
    all_categories: list[str],
    label_rows: list[dict[str, Any]],
    doc_pair_rows: list[dict[str, Any]],
    span_pair_rows: list[dict[str, Any]],
    top_n: int,
    window_chars: int,
) -> None:
    sparse_rows = sorted(
        label_rows,
        key=lambda row: (int(row["documents_with_answer"]), row["category"]),
    )
    filtered_doc_pairs = exclude_report_categories(doc_pair_rows)
    high_lift_doc_pairs = sorted(
        [
            row
            for row in filtered_doc_pairs
            if int(row["support_docs"]) >= max(5, math.ceil(doc_count * 0.02))
        ],
        key=lambda row: (-float(row["lift"]), -int(row["support_docs"])),
    )
    filtered_span_pairs = exclude_report_categories(span_pair_rows)

    lines: list[str] = [
        "# Training Data Exploration",
        "",
        f"Input: `{input_path}`",
        "",
        "## Dataset Profile",
        "",
        f"- Contracts: {doc_count}",
        f"- Paragraphs: {paragraphs_total}",
        f"- Context characters: {context_chars:,}",
        f"- Categories: {len(all_categories)}",
        f"- QA rows: {qas_total:,}",
        f"- Positive QA rows: {positive_qas_total:,}",
        f"- Impossible QA rows: {impossible_total:,}",
        f"- Answer spans: {answer_spans_total:,}",
        "",
        "## Sparse Categories",
        "",
        "Categories with the fewest positive contracts are the first targets for augmentation or label grouping.",
        "",
    ]
    lines.extend(
        format_table(
            sparse_rows,
            ["category", "documents_with_answer", "answer_spans", "document_coverage"],
            top_n,
        )
    )
    lines.extend(
        [
            "",
            "## Document-Level Co-Occurrence",
            "",
            "This counts category pairs that appear anywhere in the same contract. It is useful for curriculum sampling and multi-label batching, but it can be noisy for broad contract metadata.",
            "",
        ]
    )
    lines.extend(
        format_table(
            filtered_doc_pairs,
            [
                "category_a",
                "category_b",
                "support_docs",
                "confidence_a_to_b",
                "confidence_b_to_a",
                "jaccard",
                "lift",
            ],
            top_n,
        )
    )
    lines.extend(
        [
            "",
            "## High-Lift Document Pairs",
            "",
            "These pairs are less frequent but more associated than their base rates would suggest.",
            "",
        ]
    )
    lines.extend(
        format_table(
            high_lift_doc_pairs,
            [
                "category_a",
                "category_b",
                "support_docs",
                "confidence_a_to_b",
                "confidence_b_to_a",
                "lift",
            ],
            top_n,
        )
    )
    lines.extend(
        [
            "",
            "## Span-Level Clause Co-Occurrence",
            "",
            f"Pairs below share exact text, overlap, or occur within {window_chars} characters in the same contract. These are the strongest candidates for clause-level composite labels or paired fine-tuning examples.",
            "",
        ]
    )
    lines.extend(
        format_table(
            filtered_span_pairs,
            [
                "category_a",
                "category_b",
                "same_text_count",
                "overlap_count",
                "near_count",
                "near_doc_count",
                "avg_distance_chars",
            ],
            top_n,
        )
    )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `label_summary.csv`: per-category coverage, answer counts, and examples.",
            "- `document_cooccurrence_pairs.csv`: same-contract category pairs with confidence, Jaccard, and lift.",
            "- `span_cooccurrence_pairs.csv`: answer-span pairs that overlap, match, or occur nearby.",
            "",
            "## Suggested Next Step",
            "",
            "Review the span-level pairs first. Same-text and overlapping pairs usually indicate one clause supports multiple labels, which is the cleanest signal for expanding fine-tuning categories or creating composite training targets.",
            "",
        ]
    )

    report_path = out_dir / "training_data_profile.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
