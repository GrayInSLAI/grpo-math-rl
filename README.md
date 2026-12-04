# Empirical Analysis of GRPO for Mathematical Reasoning

Code and experimental logs for our Reinforcement Learning final project studying **Group Relative Policy Optimization (GRPO)** on mathematical reasoning (`Qwen2.5-1.5B-Instruct` on 1×H100 80GB and `Qwen2.5-7B-Instruct` on 4×H100 80GB with FSDP + vLLM).

We investigate four core questions under a strictly controlled prompt order (`seed=42` on `lighteval/MATH`):
1. **Group Size Scaling ($G \in \{4, 8, 16, 32\}$)**: How $G$ governs degenerate zero-variance groups (`all-0` / `all-1`), phase-wise wall-clock bottlenecks (`gen` vs. `log-prob` vs. `update_actor`), and downstream accuracy.
2. **Objective Ablations**: Removing the reference KL penalty ($\beta = 0$) and removing intra-group standard-deviation normalization at $G = 16$.
3. **Rollout Budget Allocation**: Concentrating wide rollouts per prompt vs. extending optimization steps and prompt coverage under an equal rollout budget (`32,768` trajectories).
4. **Model Scale Shift (1.5B $\to$ 7B)**: How stronger base priors invert group degeneracy from `all-0` starvation to `all-1` saturation.

---

## Repository Structure

```text
grpo_code/
├── requirements.txt           # Core Python & CUDA package versions (verl==0.6.1, vllm==0.11.0)
├── data/
│   └── prepare_data.py        # Downloads HF datasets/models & builds fixed-order MATH parquet
├── scripts/
│   ├── train_1p5b.sh          # 1.5B GRPO launcher (main G sweep, no-KL / no-Std ablations, 256-step resume)
│   ├── train_7b.sh            # 7B 4xH100 FSDP + vLLM (TP=2) GRPO launcher (G = 8, 16)
│   └── eval_greedy.sh         # Merges FSDP shards and runs greedy@1 evaluation
├── src/
│   ├── evaluate_math.py       # vLLM greedy decoding + symbolic math grading
│   ├── olympiadbench_judge.py # Symbolic math equivalence scorer (adapted from OlympiadBench)
│   └── summarize_logs.py      # Aggregates all-0/all-1 group ratios, phase timing, and memory from logs
└── results/
    ├── accuracy.csv           # Evaluation results across MATH-500, AMC23, and OlympiadBench
    ├── training_stats.csv     # Degenerate group counts, response lengths, and per-phase timing
    └── runs/                  # Per-step CSV training curves for all 10 runs (sweep4..32, ablations, 7B)
```

---

## Quick Start

### 1. Environment Setup
Tested on Linux x86-64 with Python 3.12, CUDA 12.8, and NVIDIA H100 80GB GPUs:
```bash
pip install -r requirements.txt
```

### 2. Data & Model Preparation
Downloads `lighteval/MATH` (7,500 train problems), `MATH-500`, `AMC23` (40 problems), `OlympiadBench` (674 English text-only open-ended math problems), and Qwen2.5 base checkpoints, then builds the fixed-order (`seed=42`) training parquet:
```bash
python data/prepare_data.py --models 1.5B        # Add 7B if running 7B experiments
```

### 3. Training
```bash
# 1.5B controlled 64-step group-size sweep (G = 4, 8, 16, 32) on 1x H100
bash scripts/train_1p5b.sh sweep 16

# 1.5B ablations at G = 16 (64 steps)
bash scripts/train_1p5b.sh no-kl
bash scripts/train_1p5b.sh no-std

# 1.5B horizon extension (resume step 64 -> 256 for G = 8 or 16)
bash scripts/train_1p5b.sh resume 16

# 7B scaling experiments (G = 8 or 16, 128 steps) on 4x H100
bash scripts/train_7b.sh 16
```

### 4. Evaluation & Log Analysis
Zero-shot greedy decoding (`temperature=0`, `max_tokens=2048`) on `MATH-500`, `AMC23`, and `OlympiadBench`:
```bash
# Evaluate a base model or a verl FSDP checkpoint (auto-merges actor shards; last arg = TP size)
bash scripts/eval_greedy.sh outputs/1p5b-g16-s64/checkpoints/global_step_64 outputs/eval_g16_s64 1

# Summarize all-0 / all-1 group ratios and step timing from saved per-step CSVs (no GPU required)
python src/summarize_logs.py --curves results/runs/sweep16.csv --at 64
python src/summarize_logs.py --curves results/runs/7b-g16.csv --at 64 128

# Or summarize directly from a newly completed training run directory
python src/summarize_logs.py --run-dir outputs/1p5b-g16-s64 --at 64
```

---

## Summary of Main Results

All checkpoints are evaluated with zero-shot single-sample greedy decoding (`max_tokens=2048`). Full per-step metrics and timing breakdowns are available in [`results/accuracy.csv`](results/accuracy.csv) and [`results/training_stats.csv`](results/training_stats.csv).

| Model & Setting | Steps | Degenerate Groups (`all-0` / `all-1`) | Step Time (s) | MATH-500 | AMC23 | OlympiadBench |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B-Instruct** (Base) | 0 | — | — | 53.4% | 30.0% | 19.88% |
| 1.5B GRPO ($G=4$) | 64 | 60.7% (33.7% / 27.1%) | 44.5 | 53.0% | 30.0% | 18.25% |
| 1.5B GRPO ($G=8$) | 64 | 47.6% (26.1% / 21.5%) | 71.7 | 53.0% | 25.0% | 20.03% |
| 1.5B GRPO ($G=16$) | 64 | 37.3% (22.0% / 15.3%) | 123.7 | 55.4% | 27.5% | 20.62% |
| 1.5B GRPO ($G=32$) | 64 | 29.5% (17.8% / 11.7%) | 233.4 | 55.8% | 27.5% | 20.92% |
| 1.5B GRPO ($G=16$, w/o KL) | 64 | 39.4% (22.8% / 16.6%) | 105.9 | 55.2% | 27.5% | 20.03% |
| 1.5B GRPO ($G=16$, w/o Std Norm) | 64 | 37.9% (22.4% / 15.5%) | 128.2 | 54.8% | 30.0% | 20.18% |
| 1.5B GRPO ($G=8$, extended) | 256 | 50.5% (24.6% / 25.9%) | 90.8 | **57.4%** | **35.0%** | 20.92% |
| 1.5B GRPO ($G=16$, extended) | 128 | 39.4% (21.5% / 17.9%) | 129.4 | 56.0% | 32.5% | 20.33% |
| 1.5B GRPO ($G=16$, extended) | 256 | 41.9% (20.2% / 21.7%) | 130.0 | 55.2% | **35.0%** | **21.07%** |
| **Qwen2.5-7B-Instruct** (Base) | 0 | — | — | 72.4% | 52.5% | 39.61% |
| 7B GRPO ($G=8$) | 64 | 71.1% (14.2% / 56.9%) | 68.0 | 72.2% | 40.0% | 39.76% |
| 7B GRPO ($G=8$) | 128 | 70.3% (13.2% / 57.1%) | 68.8 | **76.6%** | 52.5% | 40.06% |
| 7B GRPO ($G=16$) | 64 | 62.9% (11.6% / 51.3%) | 106.3 | 74.0% | 50.0% | 39.91% |
| 7B GRPO ($G=16$) | 128 | 63.9% (11.1% / 52.7%) | 106.0 | 73.0% | **55.0%** | **40.36%** |
