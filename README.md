# Clause Extraction

Clause Extraction is an NLP project for preparing, exploring, and fine-tuning contract clause extraction datasets from CUAD-style legal QA data. It includes scripts for dataset auditing, clause-category analysis, instruction-format JSONL generation, chunked training data creation, and Qwen2.5 supervised fine-tuning with QLoRA.

## GitHub Description

CUAD-based contract clause extraction pipeline with dataset exploration, fine-tuning data preparation, and Qwen2.5 QLoRA training scripts.

## Project Structure

- `scripts/` - Python utilities for dataset exploration, preprocessing, chunking, and model training.
- `notebooks/` - Experiment notebooks for Qwen2.5 SFT and QLoRA training.
- `reports/training_data_exploration/` - Generated audit summaries and co-occurrence analysis.
- `data/` - Local raw and processed datasets. Large dataset files are intentionally ignored by git.

## Main Workflow

1. Place CUAD-style input files in `data/`.
2. Explore the training data:

   ```powershell
   python scripts/explore_training_data.py
   ```

3. Build selected-clause fine-tuning data:

   ```powershell
   python scripts/create_finetuning_dataset.py
   ```

4. Create chunked datasets for shorter context training:

   ```powershell
   python scripts/create_chunked_finetuning_dataset.py
   ```

5. Train a Qwen2.5 model with QLoRA:

   ```powershell
   python scripts/simple_qwen2_5_sft_t4_wandb.py
   ```

## Setup

Create a Python environment and install the training dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For Weights & Biases tracking, log in before training:

```powershell
wandb login
```

## Data Notes

The CUAD dataset and generated JSONL training files can be large, so `data/` is excluded from git except for its placeholder `.gitignore`. Keep raw and processed datasets locally, or publish them separately through a dataset host if needed.

