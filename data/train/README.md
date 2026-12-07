# Training data

- `train_enriched.jsonl`: the 3,000 training questions (1,500 HotpotQA, 1,500 NQ-open), built by notebook 02. A third have 0 < p(q) < 1 under Qwen2.5-0.5B; the rest follow the pool's own mix.
- `boundary_stageB.jsonl`: the labels every stage B run used, measured at the start policy: `p` from 8 closed-book samples and `n_min` from our need-based definition (distinct queries, plus 8 one-search rollouts). `n_min` is null when no correct search-enabled rollout exists.
- `boundary_stageB_own.jsonl`: the same questions with SAAS's own `n_min` (fewest search calls), used by the "SAAS's own N_min" ablation.

`train_grpo.py --train_file data/train/train_enriched.jsonl --boundary data/train/boundary_stageB.jsonl` reads them.
