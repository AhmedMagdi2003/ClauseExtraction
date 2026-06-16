#!/usr/bin/env python3
"""Flatten the tiny CUAD-style practice file into one row per QA pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("data/practice_cuad_tiny.json")
DEFAULT_OUTPUT = Path("data/processed/practice_cuad_tiny_flattened.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Practice flattening CUAD/SQuAD-style contract QA JSON."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument(
        "--max-context-chars",
        default=None,
        type=int,
        help="Optional character limit for the context field.",
    )
    return parser.parse_args()


def load_payload(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def context_stats(context: str) -> dict[str, int]:
    return {
        "context_lines": len(context.splitlines()),
        "context_chars": len(context),
        "context_words": len(context.split()),
    }


def maybe_truncate_context(context: str, max_chars: int | None) -> tuple[str, bool]:
    if max_chars is None or len(context) <= max_chars:
        return context, False
    return context[:max_chars], True


def answer_matches_context(context: str, answer_start: int, answer_text: str) -> bool:
    observed = context[answer_start : answer_start + len(answer_text)]
    return observed == answer_text


def flatten(payload: dict[str, Any], max_context_chars: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for document in payload["data"]:
        title = document["title"]
        for paragraph_index, paragraph in enumerate(document["paragraphs"]):
            full_context = paragraph["context"]
            context, was_truncated = maybe_truncate_context(
                full_context, max_context_chars
            )
            for qa in paragraph["qas"]:
                first_answer = qa["answers"][0] if qa["answers"] else {}
                answer_text = first_answer.get("text", "")
                answer_start = first_answer.get("answer_start", -1)
                rows.append(
                    {
                        "contract_title": title,
                        "paragraph_index": paragraph_index,
                        "qa_id": qa["id"],
                        "question": qa["question"],
                        "answer_text": answer_text,
                        "answer_start": answer_start,
                        "is_impossible": qa["is_impossible"],
                        "answer_in_context": answer_matches_context(
                            context, answer_start, answer_text
                        ),
                        "context_was_truncated": was_truncated,
                        **context_stats(context),
                        "context": context,
                    }
                )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    args = parse_args()
    payload = load_payload(args.input)
    rows = flatten(payload, args.max_context_chars)
    write_jsonl(args.output, rows)

    print(f"Wrote {len(rows)} flattened rows to {args.output}")
    for row in rows:
        status = "OK" if row["answer_in_context"] else "CHECK"
        print(
            f"{status} | {row['contract_title']} | "
            f"{row['qa_id'].split('__')[-1]} | "
            f"{row['context_lines']} lines | {row['context_chars']} chars"
        )


if __name__ == "__main__":
    main()
