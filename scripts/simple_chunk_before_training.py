#!/usr/bin/env python3
"""Simple answer-safe chunking before model training.

This script keeps the current fine-tuning files unchanged and writes a smaller
chunked copy. It intentionally uses a simple rule:

- positive row: center one chunk around the gold answer
- negative row: keep the first chunk

For positive rows, the script validates that the answer text is still exactly
inside the chunk.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable


WORD_RE = re.compile(r"\S+")
NO_ANSWER = "NO_ANSWER"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple answer-safe chunking.")
    parser.add_argument(
        "--input-dir",
        default="data/processed/selected_clause_finetune",
        help="Folder with train.jsonl, validation.jsonl, and test.jsonl.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed/selected_clause_finetune_simple_chunked",
        help="Folder where chunked files will be written.",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=450,
        help=(
            "Maximum whitespace words in each chunk. 450 words is a simple "
            "approximation for small 512-token models."
        ),
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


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
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in WORD_RE.finditer(text)]


def first_chunk(text: str, max_words: int) -> tuple[int, int]:
    spans = word_spans(text)
    if not spans:
        return 0, 0
    end_word = min(max_words, len(spans)) - 1
    return spans[0][0], spans[end_word][1]


def answer_chunk(
    text: str,
    answer_start: int,
    answer_end: int,
    max_words: int,
) -> tuple[int, int]:
    spans = word_spans(text)
    if not spans:
        return 0, 0

    answer_word_indexes = [
        index
        for index, (word_start, word_end) in enumerate(spans)
        if word_end > answer_start and word_start < answer_end
    ]
    if not answer_word_indexes:
        return answer_start, answer_end

    answer_first_word = answer_word_indexes[0]
    answer_last_word = answer_word_indexes[-1]
    answer_words = answer_last_word - answer_first_word + 1

    if answer_words > max_words:
        return answer_start, answer_end

    free_words = max_words - answer_words
    words_before = free_words // 2
    start_word = max(0, answer_first_word - words_before)
    end_word = start_word + max_words - 1

    if end_word >= len(spans):
        end_word = len(spans) - 1
        start_word = max(0, end_word - max_words + 1)

    return spans[start_word][0], spans[end_word][1]


def chunk_instruction(instruction: str) -> str:
    instruction = instruction.replace("from the contract.", "from this contract chunk.")
    instruction = instruction.replace(
        f"If the clause is not present, return {NO_ANSWER}.",
        f"If this chunk does not contain the clause, return {NO_ANSWER}.",
    )
    return instruction


def make_chunked_row(row: dict[str, Any], chunk_start: int, chunk_end: int) -> dict[str, Any]:
    chunk_text = row["input"][chunk_start:chunk_end]
    is_positive = bool(row["is_positive"])

    answer_start_in_chunk: int | str = ""
    answer_end_in_chunk: int | str = ""
    if is_positive:
        answer_start_in_chunk = row["answer_start"] - chunk_start
        answer_end_in_chunk = row["answer_end"] - chunk_start

    chunked = dict(row)
    chunked["instruction"] = chunk_instruction(row["instruction"])
    chunked["input"] = chunk_text
    chunked["chunk_start"] = chunk_start
    chunked["chunk_end"] = chunk_end
    chunked["chunk_chars"] = len(chunk_text)
    chunked["chunk_words"] = len(word_spans(chunk_text))
    chunked["answer_start_in_chunk"] = answer_start_in_chunk
    chunked["answer_end_in_chunk"] = answer_end_in_chunk
    return chunked


def validate_positive_chunk(row: dict[str, Any]) -> tuple[bool, str]:
    if not row["is_positive"]:
        return True, ""

    start = row["answer_start_in_chunk"]
    raw_answer = row.get("answer_text_raw", "")
    if not isinstance(start, int):
        return False, "answer_start_in_chunk is missing"

    observed = row["input"][start : start + len(raw_answer)]
    if observed != raw_answer:
        return False, "answer text does not match chunk slice"
    return True, ""


def chunk_row(row: dict[str, Any], max_words: int) -> dict[str, Any]:
    if row["is_positive"]:
        chunk_start, chunk_end = answer_chunk(
            row["input"],
            row["answer_start"],
            row["answer_end"],
            max_words,
        )
    else:
        chunk_start, chunk_end = first_chunk(row["input"], max_words)

    return make_chunked_row(row, chunk_start, chunk_end)


def process_split(input_path: Path, output_path: Path, max_words: int) -> tuple[int, list[dict[str, Any]]]:
    chunked_rows = []
    rejected = []

    for row in iter_jsonl(input_path):
        chunked = chunk_row(row, max_words)
        is_valid, reason = validate_positive_chunk(chunked)
        if not is_valid:
            rejected.append(
                {
                    "split": row.get("split", ""),
                    "id": row.get("id", ""),
                    "contract": row.get("contract", ""),
                    "category": row.get("category", ""),
                    "answer_start": row.get("answer_start", ""),
                    "answer_end": row.get("answer_end", ""),
                    "chunk_start": chunked.get("chunk_start", ""),
                    "chunk_end": chunked.get("chunk_end", ""),
                    "reason": reason,
                }
            )
            continue
        chunked_rows.append(chunked)

    count = write_jsonl(output_path, chunked_rows)
    return count, rejected


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    all_rejected = []
    for split in ["train", "validation", "test"]:
        input_path = input_dir / f"{split}.jsonl"
        if not input_path.exists():
            continue
        output_path = out_dir / f"{split}.jsonl"
        count, rejected = process_split(input_path, output_path, args.max_words)
        counts[split] = count
        all_rejected.extend(rejected)

    write_csv(
        out_dir / "rejected_chunks.csv",
        [
            "split",
            "id",
            "contract",
            "category",
            "answer_start",
            "answer_end",
            "chunk_start",
            "chunk_end",
            "reason",
        ],
        all_rejected,
    )

    readme = [
        "# Simple Chunked Fine-Tuning Dataset",
        "",
        "Generated by `scripts/simple_chunk_before_training.py`.",
        "",
        f"- max words per chunk: `{args.max_words}`",
        f"- rejected positive chunks: `{len(all_rejected)}`",
        "",
        "Positive rows are centered around the answer span.",
        "Negative rows use the first chunk and keep `NO_ANSWER` as output.",
    ]
    for split, count in counts.items():
        readme.append(f"- `{split}.jsonl`: {count} rows")
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    print(f"Wrote simple chunked dataset to: {out_dir}")
    for split, count in counts.items():
        print(f"{split}: {count} rows")
    print(f"Rejected positive chunks: {len(all_rejected)}")


if __name__ == "__main__":
    main()
