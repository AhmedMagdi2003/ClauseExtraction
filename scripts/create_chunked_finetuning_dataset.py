#!/usr/bin/env python3
"""Create answer-aware chunked fine-tuning data from full-contract JSONL files."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


NO_ANSWER = "NO_ANSWER"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert full-contract clause extraction JSONL files into smaller "
            "answer-aware chunks. Positive chunks always contain the answer span."
        )
    )
    parser.add_argument(
        "--input-dir",
        default="data/processed/selected_clause_finetune",
        help="Directory containing train/validation/test JSONL files from create_finetuning_dataset.py.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed/selected_clause_finetune_chunked",
        help="Directory where chunked JSONL files and summaries are written.",
    )
    parser.add_argument(
        "--chunk-size-chars",
        type=int,
        default=8000,
        help="Maximum input chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap-chars",
        type=int,
        default=1000,
        help="Overlap between fixed windows used for negative chunk sampling.",
    )
    parser.add_argument(
        "--negative-chunks-per-example",
        type=int,
        default=1,
        help="Number of chunks sampled from each full negative example.",
    )
    parser.add_argument(
        "--hard-negatives-per-positive",
        type=int,
        default=1,
        help=(
            "Number of same-contract chunks sampled for each positive example "
            "that do not overlap any answer for that contract/category."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="Random seed for negative chunk sampling.",
    )
    return parser.parse_args()


def split_paths(input_dir: Path) -> list[Path]:
    return [input_dir / f"{split}.jsonl" for split in ["train", "validation", "test"]]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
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


def make_windows(text_len: int, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if text_len <= 0:
        return []
    if text_len <= chunk_size:
        return [(0, text_len)]

    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("chunk-overlap-chars must be smaller than chunk-size-chars")

    windows: list[tuple[int, int]] = []
    start = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        windows.append((start, end))
        if end == text_len:
            break
        start += step

    final_start = max(0, text_len - chunk_size)
    if windows[-1][0] != final_start:
        windows.append((final_start, text_len))
    return windows


def spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def center_window_on_answer(
    text: str, answer_start: int, answer_end: int, chunk_size: int
) -> tuple[int, int]:
    text_len = len(text)
    answer_len = answer_end - answer_start
    if answer_len > chunk_size:
        return answer_start, answer_end
    if text_len <= chunk_size:
        return 0, text_len

    left_context = (chunk_size - answer_len) // 2
    start = max(0, answer_start - left_context)
    end = start + chunk_size
    if end > text_len:
        end = text_len
        start = max(0, end - chunk_size)

    return snap_positive_window_to_newlines(text, start, end, answer_start, answer_end)


def snap_positive_window_to_newlines(
    text: str,
    start: int,
    end: int,
    answer_start: int,
    answer_end: int,
    search_chars: int = 400,
) -> tuple[int, int]:
    """Move chunk edges to nearby newlines without cutting out the answer."""
    if start > 0:
        left_limit = min(answer_start, start + search_chars)
        newline = text.find("\n", start, left_limit)
        if newline != -1 and newline + 1 <= answer_start:
            start = newline + 1

    if end < len(text):
        right_limit = max(answer_end, end - search_chars)
        newline = text.rfind("\n", right_limit, end)
        if newline != -1 and newline >= answer_end:
            end = newline

    return start, end


def chunk_instruction(instruction: str) -> str:
    instruction = instruction.replace(
        "from the contract.", "from this contract chunk."
    )
    instruction = instruction.replace(
        f"If the clause is not present, return {NO_ANSWER}.",
        f"If this chunk does not contain the clause, return {NO_ANSWER}.",
    )
    return instruction


def positive_span_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        row["split"],
        row.get("source_file", ""),
        row["contract"],
        row["category"],
    )


def collect_positive_spans(input_dir: Path) -> dict[tuple[str, str, str, str], list[tuple[int, int]]]:
    spans: dict[tuple[str, str, str, str], list[tuple[int, int]]] = defaultdict(list)
    for path in split_paths(input_dir):
        for row in iter_jsonl(path):
            if not row.get("is_positive"):
                continue
            start = row.get("answer_start")
            end = row.get("answer_end")
            if isinstance(start, int) and isinstance(end, int):
                spans[positive_span_key(row)].append((start, end))
    return spans


def chunk_overlaps_any_answer(
    chunk_start: int, chunk_end: int, answer_spans: list[tuple[int, int]]
) -> bool:
    return any(
        spans_overlap(chunk_start, chunk_end, answer_start, answer_end)
        for answer_start, answer_end in answer_spans
    )


def make_chunk_row(
    row: dict[str, Any],
    chunk_start: int,
    chunk_end: int,
    chunk_type: str,
    output: str,
    is_positive: bool,
    chunk_index: int,
) -> dict[str, Any]:
    text = row["input"]
    answer_start = row.get("answer_start")
    answer_end = row.get("answer_end")

    answer_start_in_chunk: int | str = ""
    answer_end_in_chunk: int | str = ""
    if is_positive and isinstance(answer_start, int) and isinstance(answer_end, int):
        answer_start_in_chunk = answer_start - chunk_start
        answer_end_in_chunk = answer_end - chunk_start

    return {
        "split": row["split"],
        "source_file": row.get("source_file", ""),
        "contract": row["contract"],
        "category": row["category"],
        "parent_id": row.get("id", ""),
        "qa_id": row.get("qa_id", ""),
        "chunk_index": chunk_index,
        "chunk_type": chunk_type,
        "chunk_start": chunk_start,
        "chunk_end": chunk_end,
        "chunk_chars": chunk_end - chunk_start,
        "instruction": chunk_instruction(row["instruction"]),
        "input": text[chunk_start:chunk_end],
        "output": output,
        "is_positive": is_positive,
        "answer_start": answer_start if is_positive else "",
        "answer_end": answer_end if is_positive else "",
        "answer_start_in_chunk": answer_start_in_chunk,
        "answer_end_in_chunk": answer_end_in_chunk,
        "answer_text_raw": row.get("answer_text_raw", "") if is_positive else "",
    }


def validate_positive_chunk(row: dict[str, Any]) -> tuple[bool, str]:
    start = row.get("answer_start_in_chunk")
    raw = row.get("answer_text_raw", "")
    if not isinstance(start, int):
        return False, "missing relative answer_start"
    observed = row["input"][start : start + len(raw)]
    if observed != raw:
        return False, "relative answer span does not match chunk text"
    return True, ""


def dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        key = (
            row["split"],
            row["contract"],
            row["category"],
            row["chunk_start"],
            row["chunk_end"],
            row["output"],
            row["is_positive"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def build_chunked_rows(
    input_dir: Path,
    chunk_size: int,
    overlap: int,
    negative_chunks_per_example: int,
    hard_negatives_per_positive: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    positive_spans = collect_positive_spans(input_dir)
    chunked_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for path in split_paths(input_dir):
        for row in iter_jsonl(path):
            text = row["input"]
            windows = make_windows(len(text), chunk_size, overlap)

            if row.get("is_positive"):
                answer_start = row.get("answer_start")
                answer_end = row.get("answer_end")
                if not isinstance(answer_start, int) or not isinstance(answer_end, int):
                    rejected.append(
                        reject_row(row, "positive row has missing answer offsets", "", "")
                    )
                    continue

                chunk_start, chunk_end = center_window_on_answer(
                    text, answer_start, answer_end, chunk_size
                )
                positive_row = make_chunk_row(
                    row=row,
                    chunk_start=chunk_start,
                    chunk_end=chunk_end,
                    chunk_type="positive_answer",
                    output=row["output"],
                    is_positive=True,
                    chunk_index=0,
                )
                is_valid, reason = validate_positive_chunk(positive_row)
                if is_valid:
                    chunked_rows.append(positive_row)
                else:
                    rejected.append(
                        reject_row(row, reason, chunk_start, chunk_end)
                    )

                if hard_negatives_per_positive <= 0:
                    continue
                answer_spans = positive_spans.get(positive_span_key(row), [])
                candidate_windows = [
                    window
                    for window in windows
                    if not chunk_overlaps_any_answer(window[0], window[1], answer_spans)
                ]
                sampled = sample_windows(candidate_windows, hard_negatives_per_positive, rng)
                for idx, (chunk_start, chunk_end) in enumerate(sampled, start=1):
                    chunked_rows.append(
                        make_chunk_row(
                            row=row,
                            chunk_start=chunk_start,
                            chunk_end=chunk_end,
                            chunk_type="negative_same_contract_no_answer",
                            output=NO_ANSWER,
                            is_positive=False,
                            chunk_index=idx,
                        )
                    )
                continue

            if negative_chunks_per_example <= 0:
                continue
            sampled = sample_windows(windows, negative_chunks_per_example, rng)
            for idx, (chunk_start, chunk_end) in enumerate(sampled):
                chunked_rows.append(
                    make_chunk_row(
                        row=row,
                        chunk_start=chunk_start,
                        chunk_end=chunk_end,
                        chunk_type="negative_absent_contract",
                        output=NO_ANSWER,
                        is_positive=False,
                        chunk_index=idx,
                    )
                )

    return dedupe_rows(chunked_rows), rejected


def reject_row(
    row: dict[str, Any],
    reason: str,
    chunk_start: int | str,
    chunk_end: int | str,
) -> dict[str, Any]:
    return {
        "split": row.get("split", ""),
        "contract": row.get("contract", ""),
        "category": row.get("category", ""),
        "parent_id": row.get("id", ""),
        "qa_id": row.get("qa_id", ""),
        "answer_start": row.get("answer_start", ""),
        "answer_end": row.get("answer_end", ""),
        "chunk_start": chunk_start,
        "chunk_end": chunk_end,
        "reason": reason,
    }


def sample_windows(
    windows: list[tuple[int, int]], sample_count: int, rng: random.Random
) -> list[tuple[int, int]]:
    if sample_count <= 0 or not windows:
        return []
    if len(windows) <= sample_count:
        return windows
    return rng.sample(windows, sample_count)


def assign_ids(rows: list[dict[str, Any]]) -> None:
    counters: dict[str, int] = defaultdict(int)
    rows.sort(
        key=lambda row: (
            row["split"],
            row["contract"],
            row["category"],
            row["parent_id"],
            row["chunk_type"],
            row["chunk_start"],
        )
    )
    for row in rows:
        counters[row["split"]] += 1
        row["id"] = f"{row['split']}_chunk_{counters[row['split']]:06d}"


def summarize_by_category(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "positive": 0,
            "negative_absent_contract": 0,
            "negative_same_contract_no_answer": 0,
            "contracts": set(),
        }
    )
    for row in rows:
        key = (row["split"], row["category"])
        if row["is_positive"]:
            stats[key]["positive"] += 1
        else:
            stats[key][row["chunk_type"]] += 1
        stats[key]["contracts"].add(row["contract"])

    summary = []
    for (split, category), values in stats.items():
        negative_total = (
            values["negative_absent_contract"]
            + values["negative_same_contract_no_answer"]
        )
        summary.append(
            {
                "split": split,
                "category": category,
                "positive_chunks": values["positive"],
                "negative_absent_contract_chunks": values["negative_absent_contract"],
                "negative_same_contract_no_answer_chunks": values[
                    "negative_same_contract_no_answer"
                ],
                "negative_chunks": negative_total,
                "total_chunks": values["positive"] + negative_total,
                "contracts": len(values["contracts"]),
            }
        )
    summary.sort(key=lambda row: (row["split"], row["category"]))
    return summary


def summarize_lengths(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_split: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row["chunk_chars"])

    summary = []
    for split, values in sorted(by_split.items()):
        ordered = sorted(values)
        summary.append(
            {
                "split": split,
                "chunks": len(values),
                "min_chars": ordered[0],
                "p50_chars": percentile(ordered, 0.50),
                "p90_chars": percentile(ordered, 0.90),
                "p95_chars": percentile(ordered, 0.95),
                "p99_chars": percentile(ordered, 0.99),
                "max_chars": ordered[-1],
            }
        )
    return summary


def percentile(ordered_values: list[int], q: float) -> int:
    if not ordered_values:
        return 0
    index = int((len(ordered_values) - 1) * q)
    return ordered_values[index]


def write_readme(
    path: Path,
    counts_by_split: dict[str, int],
    chunk_size: int,
    overlap: int,
    negative_chunks_per_example: int,
    hard_negatives_per_positive: int,
    rejected_count: int,
) -> None:
    count_lines = "\n".join(
        f"- `{split}.jsonl`: {count} chunks"
        for split, count in sorted(counts_by_split.items())
    )
    text = f"""# Chunked Selected Clause Fine-Tuning Dataset

This folder was generated by `scripts/create_chunked_finetuning_dataset.py`.

## Files

{count_lines}
- `chunked_dataset_rows.csv`: compact metadata for chunk inspection.
- `summary_by_category.csv`: positive and negative chunk counts by split/category.
- `length_summary.csv`: chunk length distribution by split.
- `rejected_chunks.csv`: positive chunks that failed answer-span validation.

## Chunking Choices

- Maximum chunk size: `{chunk_size}` characters
- Negative window overlap: `{overlap}` characters
- Negative chunks per full negative example: `{negative_chunks_per_example}`
- Hard negative chunks per positive example: `{hard_negatives_per_positive}`
- Rejected chunks: `{rejected_count}`

## Label Meaning

- `positive_answer`: chunk contains the target answer span.
- `negative_absent_contract`: original contract does not contain that category.
- `negative_same_contract_no_answer`: category exists elsewhere in the same contract, but not in this chunk.

The hard negative type is important for chunk-based inference because most chunks in a
positive contract still do not contain the target clause.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)

    rows, rejected = build_chunked_rows(
        input_dir=input_dir,
        chunk_size=args.chunk_size_chars,
        overlap=args.chunk_overlap_chars,
        negative_chunks_per_example=args.negative_chunks_per_example,
        hard_negatives_per_positive=args.hard_negatives_per_positive,
        seed=args.seed,
    )
    assign_ids(rows)

    out_dir.mkdir(parents=True, exist_ok=True)

    counts_by_split: dict[str, int] = {}
    for split in ["train", "validation", "test"]:
        split_rows = [row for row in rows if row["split"] == split]
        if not split_rows:
            continue
        counts_by_split[split] = write_jsonl(out_dir / f"{split}.jsonl", split_rows)

    compact_rows = [
        {
            "id": row["id"],
            "split": row["split"],
            "contract": row["contract"],
            "category": row["category"],
            "parent_id": row["parent_id"],
            "chunk_type": row["chunk_type"],
            "is_positive": row["is_positive"],
            "chunk_start": row["chunk_start"],
            "chunk_end": row["chunk_end"],
            "chunk_chars": row["chunk_chars"],
            "answer_start": row["answer_start"],
            "answer_end": row["answer_end"],
            "answer_start_in_chunk": row["answer_start_in_chunk"],
            "answer_end_in_chunk": row["answer_end_in_chunk"],
            "output_chars": len(row["output"]),
            "output_preview": row["output"][:300],
        }
        for row in rows
    ]
    write_csv(
        out_dir / "chunked_dataset_rows.csv",
        [
            "id",
            "split",
            "contract",
            "category",
            "parent_id",
            "chunk_type",
            "is_positive",
            "chunk_start",
            "chunk_end",
            "chunk_chars",
            "answer_start",
            "answer_end",
            "answer_start_in_chunk",
            "answer_end_in_chunk",
            "output_chars",
            "output_preview",
        ],
        compact_rows,
    )
    write_csv(
        out_dir / "summary_by_category.csv",
        [
            "split",
            "category",
            "positive_chunks",
            "negative_absent_contract_chunks",
            "negative_same_contract_no_answer_chunks",
            "negative_chunks",
            "total_chunks",
            "contracts",
        ],
        summarize_by_category(rows),
    )
    write_csv(
        out_dir / "length_summary.csv",
        [
            "split",
            "chunks",
            "min_chars",
            "p50_chars",
            "p90_chars",
            "p95_chars",
            "p99_chars",
            "max_chars",
        ],
        summarize_lengths(rows),
    )
    write_csv(
        out_dir / "rejected_chunks.csv",
        [
            "split",
            "contract",
            "category",
            "parent_id",
            "qa_id",
            "answer_start",
            "answer_end",
            "chunk_start",
            "chunk_end",
            "reason",
        ],
        rejected,
    )
    write_readme(
        out_dir / "README.md",
        counts_by_split=counts_by_split,
        chunk_size=args.chunk_size_chars,
        overlap=args.chunk_overlap_chars,
        negative_chunks_per_example=args.negative_chunks_per_example,
        hard_negatives_per_positive=args.hard_negatives_per_positive,
        rejected_count=len(rejected),
    )

    print(f"Wrote chunked dataset to: {out_dir}")
    for split, count in sorted(counts_by_split.items()):
        print(f"{split}: {count} chunks")
    print(f"Rejected chunks: {len(rejected)}")


if __name__ == "__main__":
    main()
