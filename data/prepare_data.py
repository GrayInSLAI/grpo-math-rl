#!/usr/bin/env python3
"""Download datasets/models from Hugging Face and build fixed-order training & eval files.

Usage:
    python data/prepare_data.py --models 1.5B          # Download datasets + 1.5B model & build parquet
    python data/prepare_data.py --models 1.5B 7B       # Also download Qwen2.5-7B-Instruct
"""
import argparse
import json
import os
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed

REPO_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_DIR / "data"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", REPO_DIR / "models"))

INSTRUCTION = (
    r"Please reason step by step, and put your final answer within \boxed{}. "
    r"If the question asks for multiple answers, include all of them in the final answer."
)

DATASETS = [
    ("lighteval/MATH", "math", ["*/train-*.parquet"]),
    ("HuggingFaceH4/MATH-500", "math500", ["test.jsonl"]),
    ("AI-MO/aimo-validation-amc", "amc", ["data/*.parquet"]),
    ("Hothan/OlympiadBench", "olympiadbench", ["OlympiadBench/OE_TO_maths_en_COMP/*.parquet"]),
]
MODELS = {
    "1.5B": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"),
    "7B": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
}


def download_all(selected_models, skip_datasets=False):
    if not skip_datasets:
        for repo_id, folder, patterns in DATASETS:
            print(f"Downloading dataset {repo_id} ...")
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=DATA_DIR / "raw" / folder,
                allow_patterns=patterns,
            )
    for tag in selected_models:
        repo_id, folder = MODELS[tag]
        print(f"Downloading model {repo_id} ...")
        snapshot_download(repo_id=repo_id, repo_type="model", local_dir=MODEL_DIR / folder)


def build_olympiad_eval():
    out_dir = DATA_DIR / "processed" / "olympiadbench"
    out_file = out_dir / "test.jsonl"
    if out_file.exists():
        print(f"OlympiadBench eval file already exists at {out_file}")
        return
    rules = {"language": "English", "subject": "Math", "modality": "Text-only", "question_type": "Open-ended"}
    selected = []
    for path in sorted((DATA_DIR / "raw/olympiadbench/OlympiadBench/OE_TO_maths_en_COMP").glob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            if all(row.get(k) == v for k, v in rules.items()):
                record = {k: v for k, v in row.items() if not k.startswith("image")}
                selected.append(record)
    selected.sort(key=lambda r: r["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    print(f"Saved OlympiadBench text-only English subset: {len(selected)} problems -> {out_file}")


def build_math_train():
    out_dir = DATA_DIR / "processed" / "math"
    train_file = out_dir / "train.parquet"
    if train_file.exists():
        print(f"MATH training parquet already exists at {train_file}")
        return
    tokenizer_dir = MODEL_DIR / "Qwen2.5-1.5B-Instruct"
    if not tokenizer_dir.exists():
        tokenizer_dir = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    rows = []
    for path in sorted((DATA_DIR / "raw/math").glob("*/train-*.parquet")):
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            boxed = last_boxed_only_string(row["solution"])
            answer = remove_boxed(boxed)
            prompt = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": row["problem"].strip() + "\n\n" + INSTRUCTION},
            ]
            tok_len = len(tok.apply_chat_template(prompt, add_generation_prompt=True))
            rows.append({
                "data_source": "lighteval/MATH",
                "prompt": prompt,
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "index": f"{path.parent.name}/{i}",
                    "split": "train",
                    "subject": path.parent.name,
                    "prompt_tokens": tok_len,
                },
            })

    # Fixed shuffle (seed=42) guarantees identical prompt order across all G and model scales
    random.Random(42).shuffle(rows)
    val_stub = [max(rows, key=lambda r: r["extra_info"]["prompt_tokens"])]
    val_stub += [r for r in rows if r["extra_info"]["index"] != val_stub[0]["extra_info"]["index"]][:47]

    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), train_file)
    pq.write_table(pa.Table.from_pylist(val_stub), out_dir / "val_stub.parquet")
    print(f"Saved MATH training set: {len(rows)} problems (seed=42 fixed order) -> {train_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", choices=["1.5B", "7B"], default=["1.5B"])
    parser.add_argument("--skip-datasets", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Skip downloads and only build local files")
    args = parser.parse_args()

    if not args.prepare_only:
        download_all(args.models, skip_datasets=args.skip_datasets)
    build_olympiad_eval()
    build_math_train()
