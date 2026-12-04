#!/usr/bin/env python3
"""Zero-shot greedy math evaluation on MATH-500, AMC23, and OlympiadBench.

Two-stage workflow:
  1. `generate`: Run vLLM greedy decoding (temperature=0, max_tokens=2048).
  2. `grade`:    Extract the final \\boxed{} answer and score via symbolic equivalence.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import signal
import time

REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_DIR / "data"))

INSTRUCTION = (
    r"Please reason step by step, and put your final answer within \boxed{}. "
    r"If the question asks for multiple answers, include all of them in the final answer."
)


def load_benchmarks(data_dir: Path):
    import pyarrow.parquet as pq

    math500_path = data_dir / "raw/math500/test.jsonl"
    amc_path = data_dir / "raw/amc/data/train-00000-of-00001.parquet"
    olympiad_path = data_dir / "processed/olympiadbench/test.jsonl"

    data = {
        "math500": [
            {"id": r["unique_id"], "question": r["problem"], "answer": r["answer"]}
            for r in map(json.loads, math500_path.read_text(encoding="utf-8").splitlines())
        ],
        "amc23": [
            {"id": str(r["id"]), "question": r["problem"], "answer": str(r["answer"])}
            for r in pq.read_table(amc_path).to_pylist()
            if "2023_" in r["url"]
        ],
        "olympiadbench": [
            {
                "id": r["id"],
                "question": r["question"],
                "context": r.get("context"),
                "answer": r["final_answer"],
                "error": r.get("error"),
            }
            for r in map(json.loads, olympiad_path.read_text(encoding="utf-8").splitlines())
        ],
    }
    return data


def generate(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    benchmarks = load_benchmarks(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(args.model))

    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        seed=42,
        max_model_len=8192,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
    )
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, n=1, seed=42)

    for name, rows in benchmarks.items():
        t0 = time.perf_counter()
        prompts = []
        for row in rows:
            body = ((row.get("context") or "") + "\n\n" + row["question"]).strip() + "\n\n" + INSTRUCTION
            prompts.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        out_path = args.output / f"{name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for start in range(0, len(rows), args.batch_size):
                end = start + args.batch_size
                outputs = llm.generate(prompts[start:end], params, use_tqdm=False)
                for row, res in zip(rows[start:end], outputs):
                    gen = res.outputs[0]
                    record = {
                        **row,
                        "output": gen.text,
                        "output_tokens": len(gen.token_ids),
                        "finish_reason": gen.finish_reason,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{name}] generated {len(rows)} responses in {time.perf_counter() - t0:.1f}s")


def extract_last_boxed(text: str):
    matches = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth = 1
        for idx in range(m.end(), len(text)):
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
            if depth == 0:
                matches.append(text[m.end() : idx])
                break
    return matches[-1] if matches else None


def _score_row(row):
    from olympiadbench_judge import AutoScoringJudge

    class StrictJudge(AutoScoringJudge):
        def numerical_equal(self, a, b, include_percentage=False):
            return super().numerical_equal(a, b, include_percentage=False)

    class EvalTimeout(BaseException):
        pass

    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(EvalTimeout()))
    signal.setitimer(signal.ITIMER_REAL, 8)

    pred = extract_last_boxed(row["output"])
    res = {"id": row["id"], "prediction": pred, "correct": False, "parse_failed": pred is None, "error": None}
    try:
        if pred is not None:
            ref = ",".join(row["answer"]) if isinstance(row["answer"], list) else str(row["answer"])
            tol = float(row["error"]) if row.get("error") else 1e-8
            res["correct"] = bool(StrictJudge().judge(ref, pred, precision=tol))
    except EvalTimeout:
        res["error"] = "timeout_8s"
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return res


def grade(args):
    summary = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        for name in ("math500", "amc23", "olympiadbench"):
            in_path = args.output / f"{name}.jsonl"
            if not in_path.exists():
                continue
            rows = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines()]
            scores = list(pool.map(_score_row, rows, chunksize=1))
            correct = sum(s["correct"] for s in scores)
            total = len(rows)
            summary[name] = {
                "correct": correct,
                "total": total,
                "accuracy_pct": round(100.0 * correct / total, 2),
                "parse_failures": sum(s["parse_failed"] for s in scores),
                "truncated": sum(r["finish_reason"] == "length" for r in rows),
                "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / total, 1),
            }
            print(f"[{name}] {correct}/{total} ({summary[name]['accuracy_pct']:.2f}%)")

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["generate", "grade"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--model", type=Path, help="Model path (required for generate)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    cli_args = p.parse_args()
    (generate if cli_args.mode == "generate" else grade)(cli_args)
