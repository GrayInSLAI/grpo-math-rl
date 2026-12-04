#!/usr/bin/env python3
"""Summarize GRPO reward-group degeneracy, response lengths, memory, and step timing.

Supports both live training directories and lightweight saved per-step CSV curves (no GPU required):
    python src/summarize_logs.py --curves results/runs/sweep16.csv --at 64
    python src/summarize_logs.py --curves results/runs/7b-g16.csv --at 64 128
    python src/summarize_logs.py --run-dir outputs/1p5b-g16-s64 --at 64
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

INT_COLS = {"step", "groups", "responses", "all_0", "all_1", "uniform", "response_tokens", "capped_responses"}
METRIC_COLS = [
    "response_length/mean",
    "response_length/clip_ratio",
    "critic/score/mean",
    "actor/grad_norm",
    "actor/kl_loss",
    "actor/lr",
    "perf/max_memory_allocated_gb",
    "perf/max_memory_reserved_gb",
    "timing_s/step",
    "timing_s/gen",
    "timing_s/old_log_prob",
    "timing_s/ref",
    "timing_s/update_actor",
    "timing_s/save_checkpoint",
]


def load_curves_csv(csv_path: Path):
    with csv_path.open(encoding="utf-8") as f:
        return [
            {k: int(v) if k in INT_COLS else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def load_run_dir(run_dir: Path):
    clean_log = re.sub(r"\x1b\[[0-9;]*m", "", (run_dir / "train.log").read_text(encoding="utf-8", errors="replace"))
    metrics_by_step = {}
    for line in clean_log.splitlines():
        if "training/global_step:" not in line:
            continue
        kv = {
            k: float(v)
            for k, v in re.findall(r"([A-Za-z0-9_./-]+):\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", line)
        }
        if "training/global_step" in kv:
            metrics_by_step[int(kv["training/global_step"])] = kv

    steps = []
    for step, m in sorted(metrics_by_step.items()):
        rows = [json.loads(line) for line in (run_dir / f"rollouts/{step}.jsonl").read_text(encoding="utf-8").splitlines()]
        groups = defaultdict(list)
        for row in rows:
            groups[row.get("question_id", row["input"])].append(row["score"])
        all0 = sum(all(v == 0 for v in s) for s in groups.values())
        all1 = sum(all(v == 1 for v in s) for s in groups.values())
        tokens = (
            sum(r["response_tokens"] for r in rows)
            if rows and "response_tokens" in rows[0]
            else round(m.get("response_length/mean", 0.0) * len(rows))
        )
        capped = (
            sum(r["response_tokens"] == 2048 for r in rows)
            if rows and "response_tokens" in rows[0]
            else round(m.get("response_length/clip_ratio", 0.0) * len(rows))
        )
        steps.append({
            "step": step,
            "groups": len(groups),
            "responses": len(rows),
            "all_0": all0,
            "all_1": all1,
            "uniform": all0 + all1,
            "response_tokens": tokens,
            "capped_responses": capped,
            **{col: m.get(col, 0.0) for col in METRIC_COLS},
        })
    return steps


def summarize_interval(steps, end_step: int):
    subset = [s for s in steps if s["step"] <= end_step]
    n_steps = len(subset)
    groups = sum(s["groups"] for s in subset)
    responses = sum(s["responses"] for s in subset)
    all0 = sum(s["all_0"] for s in subset)
    all1 = sum(s["all_1"] for s in subset)
    uniform = sum(s["uniform"] for s in subset)
    capped = sum(s["capped_responses"] for s in subset)
    step_s = sum(s["timing_s/step"] for s in subset)

    phases = {}
    for name in ("gen", "old_log_prob", "ref", "update_actor"):
        sec = sum(s[f"timing_s/{name}"] for s in subset)
        phases[f"{name}_s"] = round(sec / max(n_steps, 1), 2)
        phases[f"{name}_pct"] = round(100.0 * sec / max(step_s, 1e-9), 2)

    return {
        "steps": f"1..{end_step}",
        "groups": groups,
        "responses": responses,
        "all_0": f"{all0} ({100.0 * all0 / groups:.2f}%)",
        "all_1": f"{all1} ({100.0 * all1 / groups:.2f}%)",
        "uniform": f"{uniform} ({100.0 * uniform / groups:.2f}%)",
        "mean_response_tokens": round(sum(s["response_tokens"] for s in subset) / max(responses, 1), 2),
        "capped_responses": f"{capped} ({100.0 * capped / responses:.3f}%)",
        "max_allocated_gib": round(max(s["perf/max_memory_allocated_gb"] for s in subset), 3),
        "max_reserved_gib": round(max(s["perf/max_memory_reserved_gb"] for s in subset), 3),
        "mean_step_s": round(step_s / max(n_steps, 1), 2),
        "training_min": round(step_s / 60.0, 2),
        "phase_timing": phases,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--curves", type=Path, help="Path to saved per-step CSV (e.g. results/runs/sweep16.csv)")
    src.add_argument("--run-dir", type=Path, help="Path to a completed verl run output directory")
    p.add_argument("--parent-curves", type=Path, help="Optional step 1..64 CSV when summarizing a resumed run-dir")
    p.add_argument("--at", type=int, nargs="+", help="Step horizon(s) to summarize (default: final step)")
    args = p.parse_args()

    steps = load_curves_csv(args.curves) if args.curves else load_run_dir(args.run_dir)
    if args.parent_curves:
        merged = {s["step"]: s for s in load_curves_csv(args.parent_curves) + steps}
        steps = [merged[k] for k in sorted(merged)]

    horizons = args.at or [steps[-1]["step"]]
    summary = {f"step_{h}": summarize_interval(steps, h) for h in horizons}

    if args.run_dir:
        cols = ["step", "groups", "responses", "all_0", "all_1", "uniform", "response_tokens", "capped_responses"] + METRIC_COLS
        with (args.run_dir / "steps.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(steps)
        (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
