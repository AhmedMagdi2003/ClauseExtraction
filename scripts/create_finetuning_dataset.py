#!/usr/bin/env python3
"""Create a clause-extraction fine-tuning dataset from CUAD-style JSON files."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


CATEGORY_IN_QUESTION_RE = re.compile(r'related to "([^"]+)"')
ID_CATEGORY_RE = re.compile(r"__(.+?)(?:_\d+)?$")
SPACE_RE = re.compile(r"\s+")

NO_ANSWER = "NO_ANSWER"

DEFAULT_SELECTED_CLAUSES = [
    "Cap on Liability",
    "License Grant",
    "Audit Rights",
    "Termination for Convenience",
    "Post-Termination Services",
    "Renewal Term",
    "Exclusivity",
    "Insurance",
    "Minimum Commitment",
    "Revenue/Profit Sharing",
    "Non-Transferable License",
    "IP Ownership Assignment",
    "Uncapped Liability",
    "Non-Compete",
    "Change of Control",
    "Notice Period to Terminate Renewal",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build instruction-format JSONL files for selected CUAD clause "
            "categories. Splits are made by contract title to avoid leakage."
        )
    )
    parser.add_argument(
        "--train-input",
        default="data/train_separate_questions.json",
        help="CUAD/SQuAD-style training JSON.",
    )
    parser.add_argument(
        "--test-input",
        default="data/test.json",
        help="Optional held-out CUAD/SQuAD-style test JSON.",
    )
    parser.add_argument(
        "--descriptions",
        default="data/category_descriptions.csv",
        help="Category descriptions CSV used for canonical category names.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed/selected_clause_finetune",
        help="Directory where JSONL datasets and summaries are written.",
    )
    parser.add_argument(
        "--selected-clauses",
        nargs="*",
        default=DEFAULT_SELECTED_CLAUSES,
        help=(
            "Selected clause names. Use quoted names with spaces. Defaults to "
            "the first fine-tuning clause set chosen from the audit."
        ),
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.10,
        help="Fraction of train-input contracts assigned to validation.",
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=1.0,
        help=(
            "Maximum negative examples per positive example, within each "
            "split/category. Use -1 to keep all negatives."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for contract splitting and negative sampling.",
    )
    parser.add_argument(
        "--keep-bad-spans",
        action="store_true",
        help="Keep positive rows whose answer_start does not exactly match the context.",
    )
    return parser.parse_args()


def clean_prefixed(value: str, prefix: str) -> str:
    value = (value or "").strip()
    if value.lower().startswith(prefix.lower()):
        return value[len(prefix) :].strip()
    return value


def clean_text(value: str) -> str:
    return SPACE_RE.sub(" ", (value or "").strip())


def category_key(category: str) -> str:
    return SPACE_RE.sub(" ", (category or "").strip().lower())


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("data", payload) if isinstance(payload, dict) else payload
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


def canonical_category(category: str, descriptions: dict[str, dict[str, str]]) -> str:
    canonical_by_key = {category_key(name): name for name in descriptions}
    return canonical_by_key.get(category_key(category), clean_text(category))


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


def make_instruction(category: str, description: str = "") -> str:
    if description:
        return (
            f"Extract the {category} clause from the contract. "
            f"Meaning: {description} "
            f"Return the clause text only. If the clause is not present, return {NO_ANSWER}."
        )
    return (
        f"Extract the {category} clause from the contract. "
        f"Return the clause text only. If the clause is not present, return {NO_ANSWER}."
    )


def answer_matches_context(context: str, start: Any, text: str) -> tuple[bool, str]:
    if not isinstance(start, int):
        return False, "answer_start is not an integer"
    if start < 0 or start > len(context):
        return False, "answer_start is outside context"
    observed = context[start : start + len(text)]
    if observed == text:
        return True, ""
    return False, "answer text does not match context slice"


def iter_qas(
    records: Iterable[dict[str, Any]],
) -> Iterable[tuple[str, str, dict[str, Any]]]:
    for doc in records:
        title = doc.get("title", "")
        for paragraph in doc.get("paragraphs", []):
            context = paragraph.get("context", "")
            for qa in paragraph.get("qas", []):
                yield title, context, qa


def split_contracts(
    records: list[dict[str, Any]], validation_fraction: float, seed: int
) -> dict[str, str]:
    titles = sorted({doc.get("title", "") for doc in records if doc.get("title", "")})
    rng = random.Random(seed)
    rng.shuffle(titles)
    validation_count = int(round(len(titles) * validation_fraction))
    if validation_fraction > 0 and titles:
        validation_count = max(1, validation_count)
    validation_titles = set(titles[:validation_count])
    return {
        title: "validation" if title in validation_titles else "train"
        for title in titles
    }


def build_examples(
    records: list[dict[str, Any]],
    source_file: str,
    split_by_title: dict[str, str],
    selected_clauses: set[str],
    descriptions: dict[str, dict[str, str]],
    keep_bad_spans: bool,
    forced_split: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    examples: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for title, context, qa in iter_qas(records):
        category = canonical_category(extract_category(qa), descriptions)
        if category not in selected_clauses:
            continue

        split = forced_split or split_by_title.get(title, "train")
        answers = qa.get("answers") or []
        is_impossible = bool(qa.get("is_impossible")) or not answers
        question = clean_text(qa.get("question") or "")
        qa_id = qa.get("id") or ""
        desc = descriptions.get(category, {}).get("description", "")
        instruction = make_instruction(category, desc)

        if is_impossible:
            examples.append(
                {
                    "split": split,
                    "source_file": source_file,
                    "contract": title,
                    "category": category,
                    "qa_id": qa_id,
                    "question": question,
                    "instruction": instruction,
                    "input": context,
                    "output": NO_ANSWER,
                    "is_positive": False,
                    "answer_start": "",
                    "answer_end": "",
                    "answer_text_raw": "",
                }
            )
            continue

        for answer in answers:
            answer_text_raw = answer.get("text") or ""
            answer_start = answer.get("answer_start")
            is_valid_span, reason = answer_matches_context(
                context, answer_start, answer_text_raw
            )
            if not is_valid_span:
                rejected.append(
                    {
                        "source_file": source_file,
                        "split": split,
                        "contract": title,
                        "category": category,
                        "qa_id": qa_id,
                        "answer_start": answer_start,
                        "answer_text_raw": clean_text(answer_text_raw),
                        "reason": reason,
                        "context_slice": (
                            context[answer_start : answer_start + len(answer_text_raw)]
                            if isinstance(answer_start, int)
                            else ""
                        ),
                    }
                )
                if not keep_bad_spans:
                    continue

            answer_end = (
                answer_start + len(answer_text_raw)
                if isinstance(answer_start, int)
                else ""
            )
            examples.append(
                {
                    "split": split,
                    "source_file": source_file,
                    "contract": title,
                    "category": category,
                    "qa_id": qa_id,
                    "question": question,
                    "instruction": instruction,
                    "input": context,
                    "output": clean_text(answer_text_raw),
                    "is_positive": True,
                    "answer_start": answer_start,
                    "answer_end": answer_end,
                    "answer_text_raw": answer_text_raw,
                }
            )

    return examples, rejected


def dedupe_examples(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    deduped: list[dict[str, Any]] = []
    for example in examples:
        key = (
            example["split"],
            example["contract"],
            example["category"],
            example["output"],
            example["answer_start"],
            example["answer_end"],
            example["is_positive"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(example)
    return deduped


def sample_negatives(
    examples: list[dict[str, Any]], negative_ratio: float, seed: int
) -> list[dict[str, Any]]:
    if negative_ratio < 0:
        return examples

    rng = random.Random(seed)
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"positive": [], "negative": []}
    )
    for example in examples:
        key = (example["split"], example["category"])
        bucket = "positive" if example["is_positive"] else "negative"
        grouped[key][bucket].append(example)

    selected: list[dict[str, Any]] = []
    for group in grouped.values():
        positives = group["positive"]
        negatives = group["negative"]
        selected.extend(positives)
        limit = int(round(len(positives) * negative_ratio))
        if limit <= 0:
            continue
        if len(negatives) <= limit:
            selected.extend(negatives)
        else:
            selected.extend(rng.sample(negatives, limit))

    selected.sort(key=lambda row: (row["split"], row["contract"], row["category"], row["qa_id"]))
    return selected


def assign_ids(examples: list[dict[str, Any]]) -> None:
    counters: dict[str, int] = defaultdict(int)
    for example in examples:
        split = example["split"]
        counters[split] += 1
        example["id"] = f"{split}_{counters[split]:06d}"


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def summarize(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"positive": 0, "negative": 0, "contracts": set()}
    )
    for example in examples:
        key = (example["split"], example["category"])
        if example["is_positive"]:
            stats[key]["positive"] += 1
        else:
            stats[key]["negative"] += 1
        stats[key]["contracts"].add(example["contract"])

    rows: list[dict[str, Any]] = []
    for (split, category), values in stats.items():
        rows.append(
            {
                "split": split,
                "category": category,
                "positive_examples": values["positive"],
                "negative_examples": values["negative"],
                "total_examples": values["positive"] + values["negative"],
                "contracts": len(values["contracts"]),
            }
        )
    rows.sort(key=lambda row: (row["split"], row["category"]))
    return rows


def write_readme(
    path: Path,
    selected_clauses: list[str],
    counts_by_split: dict[str, int],
    rejected_count: int,
    negative_ratio: float,
) -> None:
    clause_lines = "\n".join(f"- {clause}" for clause in selected_clauses)
    count_lines = "\n".join(
        f"- `{split}.jsonl`: {count} examples"
        for split, count in sorted(counts_by_split.items())
    )
    text = f"""# Selected Clause Fine-Tuning Dataset

This folder was generated by `scripts/create_finetuning_dataset.py`.

## Files

{count_lines}
- `dataset_rows.csv`: compact row metadata for inspection.
- `summary_by_category.csv`: positive/negative counts by split and category.
- `rejected_answer_spans.csv`: answer spans that failed exact context validation.
- `selected_clauses.txt`: selected clause list used for this build.

## Output Format

Each JSONL row contains:

- `instruction`
- `input`
- `output`
- metadata fields such as `contract`, `category`, `answer_start`, and `split`

Positive examples return the extracted clause text. Negative examples return `{NO_ANSWER}`.

## Build Choices

- Split is by contract title.
- Negative sampling ratio: `{negative_ratio}`
- Rejected answer spans: `{rejected_count}`

## Selected Clauses

{clause_lines}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    train_input = Path(args.train_input)
    test_input = Path(args.test_input)
    descriptions_path = Path(args.descriptions)
    out_dir = Path(args.out_dir)

    descriptions = load_descriptions(descriptions_path)
    selected_clauses = [
        canonical_category(clause, descriptions) for clause in args.selected_clauses
    ]
    selected_clause_set = set(selected_clauses)

    train_records = load_json_records(train_input)
    split_by_title = split_contracts(train_records, args.validation_fraction, args.seed)

    all_examples: list[dict[str, Any]] = []
    all_rejected: list[dict[str, Any]] = []

    train_examples, train_rejected = build_examples(
        records=train_records,
        source_file=str(train_input),
        split_by_title=split_by_title,
        selected_clauses=selected_clause_set,
        descriptions=descriptions,
        keep_bad_spans=args.keep_bad_spans,
    )
    all_examples.extend(train_examples)
    all_rejected.extend(train_rejected)

    if test_input.exists():
        test_records = load_json_records(test_input)
        test_examples, test_rejected = build_examples(
            records=test_records,
            source_file=str(test_input),
            split_by_title={},
            selected_clauses=selected_clause_set,
            descriptions=descriptions,
            keep_bad_spans=args.keep_bad_spans,
            forced_split="test",
        )
        all_examples.extend(test_examples)
        all_rejected.extend(test_rejected)

    all_examples = dedupe_examples(all_examples)
    all_examples = sample_negatives(all_examples, args.negative_ratio, args.seed)
    assign_ids(all_examples)

    out_dir.mkdir(parents=True, exist_ok=True)

    counts_by_split: dict[str, int] = {}
    for split in ["train", "validation", "test"]:
        split_rows = [row for row in all_examples if row["split"] == split]
        if not split_rows:
            continue
        counts_by_split[split] = write_jsonl(out_dir / f"{split}.jsonl", split_rows)

    dataset_rows = []
    for row in all_examples:
        dataset_rows.append(
            {
                "id": row["id"],
                "split": row["split"],
                "source_file": row["source_file"],
                "contract": row["contract"],
                "category": row["category"],
                "is_positive": row["is_positive"],
                "answer_start": row["answer_start"],
                "answer_end": row["answer_end"],
                "output_chars": len(row["output"]),
                "input_chars": len(row["input"]),
                "output_preview": row["output"][:300],
            }
        )
    write_csv(
        out_dir / "dataset_rows.csv",
        [
            "id",
            "split",
            "source_file",
            "contract",
            "category",
            "is_positive",
            "answer_start",
            "answer_end",
            "output_chars",
            "input_chars",
            "output_preview",
        ],
        dataset_rows,
    )
    write_csv(
        out_dir / "summary_by_category.csv",
        [
            "split",
            "category",
            "positive_examples",
            "negative_examples",
            "total_examples",
            "contracts",
        ],
        summarize(all_examples),
    )
    write_csv(
        out_dir / "rejected_answer_spans.csv",
        [
            "source_file",
            "split",
            "contract",
            "category",
            "qa_id",
            "answer_start",
            "answer_text_raw",
            "reason",
            "context_slice",
        ],
        all_rejected,
    )
    (out_dir / "selected_clauses.txt").write_text(
        "\n".join(selected_clauses) + "\n", encoding="utf-8"
    )
    write_readme(
        out_dir / "README.md",
        selected_clauses,
        counts_by_split,
        rejected_count=len(all_rejected),
        negative_ratio=args.negative_ratio,
    )

    print(f"Wrote dataset to: {out_dir}")
    for split, count in sorted(counts_by_split.items()):
        print(f"{split}: {count} examples")
    print(f"Selected clauses: {len(selected_clauses)}")
    print(f"Rejected answer spans: {len(all_rejected)}")


if __name__ == "__main__":
    main()
