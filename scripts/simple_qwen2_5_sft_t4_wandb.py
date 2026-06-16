#!/usr/bin/env python3
"""Simple Qwen2.5 SFT script for one Tesla T4 16GB GPU.

Run once before training:

    pip install transformers datasets accelerate peft trl bitsandbytes wandb
    wandb login

This script uses QLoRA, so it trains small LoRA adapter weights instead of
full model weights. That is the practical setup for a T4 16GB GPU.
"""

from __future__ import annotations

import json
import os
import random
import re
import string
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import wandb
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer


# Qwen2.5-1.5B is the safest Qwen2.5 model for one T4 16GB.
# You can try "Qwen/Qwen2.5-7B-Instruct", but lower MAX_SEQ_LENGTH first.
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DATA_DIR = Path("data/processed/full_contract_128k_sft")
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALIDATION_FILE = DATA_DIR / "validation.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"

OUTPUT_DIR = Path("outputs/qwen2_5_clause_sft_t4_lora")

WANDB_PROJECT = "clause-extraction-sft"
WANDB_RUN_NAME = "qwen2.5-1.5b-t4-simple-sft"

NO_ANSWER = "NO_ANSWER"
SEED = 42

# Full 128k-context training will not fit on a T4.
# 2048 is safest. 4096 may work for Qwen2.5-1.5B with batch size 1.
MAX_SEQ_LENGTH = 4096

# Keep these as None for real training. Use small numbers for a smoke test.
MAX_TRAIN_SAMPLES = None
MAX_VALIDATION_SAMPLES = None
MAX_TEST_SAMPLES = None

# Generation metrics are slower than eval loss because the model must generate.
# Set to None to evaluate every validation/test row that passed length filtering.
MAX_GENERATION_EVAL_SAMPLES = 200

MAX_NEW_TOKENS = 256


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def limit_rows(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None:
        return rows
    return rows[:limit]


def messages_to_text(tokenizer: AutoTokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def add_text_and_filter_by_length(
    rows: list[dict[str, Any]],
    tokenizer: AutoTokenizer,
    max_seq_length: int,
    split_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept = []
    dropped = []

    for row in rows:
        text = messages_to_text(tokenizer, row["messages"])
        token_count = len(tokenizer(text, add_special_tokens=False)["input_ids"])

        new_row = dict(row)
        new_row["text"] = text
        new_row["token_count"] = token_count

        if token_count <= max_seq_length:
            kept.append(new_row)
        else:
            dropped.append(new_row)

    print(
        f"{split_name}: kept {len(kept)} rows, "
        f"dropped {len(dropped)} rows over {max_seq_length} tokens"
    )
    return kept, dropped


def make_dataset(rows: list[dict[str, Any]]) -> Dataset:
    return Dataset.from_list(rows)


def clean_for_metric(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def normalize_for_metric(text: str) -> str:
    text = clean_for_metric(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_no_answer(text: str) -> bool:
    return normalize_for_metric(text) == normalize_for_metric(NO_ANSWER)


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_for_metric(prediction).split()
    gold_tokens = normalize_for_metric(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    overlap = sum((pred_counts & gold_counts).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_for_metric(prediction).split()
    gold_tokens = normalize_for_metric(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    # Longest common subsequence dynamic programming.
    previous = [0] * (len(gold_tokens) + 1)
    for pred_token in pred_tokens:
        current = [0]
        for j, gold_token in enumerate(gold_tokens, start=1):
            if pred_token == gold_token:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current

    lcs = previous[-1]
    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def generate_answer(
    row: dict[str, Any],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
) -> str:
    prompt_messages = row["messages"][:2]
    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def evaluate_generation(
    rows: list[dict[str, Any]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    split_name: str,
    max_samples: int | None,
) -> dict[str, float]:
    eval_rows = limit_rows(rows, max_samples)
    results = []

    if not eval_rows:
        metrics = {f"{split_name}/generation_examples": 0}
        wandb.log(metrics)
        return metrics

    for index, row in enumerate(eval_rows, start=1):
        gold = row["messages"][2]["content"]
        prediction = generate_answer(row, model, tokenizer)

        exact_match = clean_for_metric(prediction) == clean_for_metric(gold)
        normalized_exact_match = (
            normalize_for_metric(prediction) == normalize_for_metric(gold)
        )
        gold_is_no_answer = is_no_answer(gold)
        pred_is_no_answer = is_no_answer(prediction)

        results.append(
            {
                "exact_match": float(exact_match),
                "normalized_exact_match": float(normalized_exact_match),
                "token_f1": token_f1(prediction, gold),
                "rouge_l_f1": rouge_l_f1(prediction, gold),
                "no_answer_correct": float(pred_is_no_answer == gold_is_no_answer),
                "gold_is_no_answer": float(gold_is_no_answer),
            }
        )

        if index <= 3:
            wandb.log(
                {
                    f"{split_name}/sample_{index}_category": row.get("category", ""),
                    f"{split_name}/sample_{index}_gold": gold[:1000],
                    f"{split_name}/sample_{index}_prediction": prediction[:1000],
                }
            )

    metrics = {
        f"{split_name}/generation_examples": len(results),
        f"{split_name}/exact_match": mean(r["exact_match"] for r in results),
        f"{split_name}/normalized_exact_match": mean(
            r["normalized_exact_match"] for r in results
        ),
        f"{split_name}/token_f1": mean(r["token_f1"] for r in results),
        f"{split_name}/rouge_l_f1": mean(r["rouge_l_f1"] for r in results),
        f"{split_name}/no_answer_accuracy": mean(
            r["no_answer_correct"] for r in results
        ),
        f"{split_name}/no_answer_rate": mean(r["gold_is_no_answer"] for r in results),
    }
    wandb.log(metrics)
    return metrics


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_train = limit_rows(read_jsonl(TRAIN_FILE), MAX_TRAIN_SAMPLES)
    raw_validation = limit_rows(read_jsonl(VALIDATION_FILE), MAX_VALIDATION_SAMPLES)
    raw_test = limit_rows(read_jsonl(TEST_FILE), MAX_TEST_SAMPLES)

    train_rows, dropped_train = add_text_and_filter_by_length(
        raw_train, tokenizer, MAX_SEQ_LENGTH, "train"
    )
    validation_rows, dropped_validation = add_text_and_filter_by_length(
        raw_validation, tokenizer, MAX_SEQ_LENGTH, "validation"
    )
    test_rows, dropped_test = add_text_and_filter_by_length(
        raw_test, tokenizer, MAX_SEQ_LENGTH, "test"
    )

    if not train_rows:
        raise ValueError(
            "No training rows fit MAX_SEQ_LENGTH. Lower context length in data prep "
            "or increase MAX_SEQ_LENGTH if your GPU can handle it."
        )

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "model_name": MODEL_NAME,
            "max_seq_length": MAX_SEQ_LENGTH,
            "max_new_tokens": MAX_NEW_TOKENS,
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "test_rows": len(test_rows),
            "dropped_train_rows": len(dropped_train),
            "dropped_validation_rows": len(dropped_validation),
            "dropped_test_rows": len(dropped_test),
            "method": "QLoRA",
            "gpu_target": "Tesla T4 16GB",
        },
    )

    train_dataset = make_dataset(train_rows)
    validation_dataset = make_dataset(validation_rows)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=2e-4,
        fp16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        gradient_checkpointing=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
        group_by_length=True,
        report_to="wandb",
        run_name=WANDB_RUN_NAME,
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
    )

    trainer.train()

    validation_loss_metrics = trainer.evaluate()
    wandb.log({f"validation/{k}": v for k, v in validation_loss_metrics.items()})

    adapter_dir = OUTPUT_DIR / "final_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    wandb.config.update({"final_adapter_dir": str(adapter_dir)}, allow_val_change=True)

    model.eval()
    validation_generation_metrics = evaluate_generation(
        validation_rows,
        model,
        tokenizer,
        split_name="validation",
        max_samples=MAX_GENERATION_EVAL_SAMPLES,
    )
    test_generation_metrics = evaluate_generation(
        test_rows,
        model,
        tokenizer,
        split_name="test",
        max_samples=MAX_GENERATION_EVAL_SAMPLES,
    )

    metrics_path = OUTPUT_DIR / "generation_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "validation": validation_generation_metrics,
                "test": test_generation_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Saved adapter to:", adapter_dir)
    print("Saved metrics to:", metrics_path)
    wandb.finish()


if __name__ == "__main__":
    os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)
    main()
