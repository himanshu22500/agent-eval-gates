# Benchmark data

## `mtbench_human_300.jsonl`

A sample of pairwise human expert judgments from MT-Bench, used by
`benchmarks/judge_agreement.py` to measure how often the pairwise LLM judge
agrees with people.

### Source and license

- **Dataset:** [`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments),
  split `human` (expert and author votes on pairs of model answers to the
  MT-Bench questions). The exact revision fetched is recorded in
  `benchmarks/results/mtbench_sample.json` (`results.revision`).
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as
  declared on the dataset card (checked by the fetch script before anything is
  written; the script refuses licenses that don't allow redistribution).
- **Attribution:** Lianmin Zheng et al., *Judging LLM-as-a-Judge with
  MT-Bench and Chatbot Arena*, NeurIPS 2023 Datasets and Benchmarks Track
  ([arXiv:2306.05685](https://arxiv.org/abs/2306.05685)). Data published by
  LMSYS on Hugging Face.
- **Changes made:** only turn-1 judgments are kept; votes are aggregated into
  one majority label per (question, model pair); a stratified subset is
  sampled; fields are renamed and the conversation is reduced to the first
  question and the two first answers (see below). The answers themselves are
  unchanged.

### How the sample is drawn

`uv run python benchmarks/data/fetch_mtbench.py --n 300 --seed 20261206`

1. Read the dataset card through the Hugging Face API and record its license
   and revision.
2. Download every row of the `human` split through the datasets-server rows
   API (`https://datasets-server.huggingface.co/rows`, 100 rows per request).
3. Keep turn-1 rows only.
4. Group votes by `(question_id, model_a, model_b)`. The source lists some
   pairs in both orders; a row whose two models appear in the other order in an
   existing group is folded into that group with its vote flipped
   (`model_a` <-> `model_b`). The fetch script checks that every repeated or
   folded row carries the same two answers as its group
   (`answer_mismatches` in the results file).
5. Map each vote to `model_a`, `model_b` or `tie` (any `tie*` value).
6. Label each group with its **strict-majority** vote (more than half of the
   group's votes); groups without one are dropped. A group with a single vote
   is labelled by that vote; `n_votes` records how many votes stand behind
   each label, so results can be split by it.
7. Sample 300 groups with `random.Random(20261206)`, stratified by label so
   the `model_a` / `model_b` / `tie` mix matches all labelled groups
   (largest-remainder allocation; within a label, groups are sorted by key
   and drawn with `rng.sample`). Output is sorted by key.

The counts at each step (rows, groups, groups dropped, label mix of the
source and of the sample, votes per sampled pair) and the human-human
agreement on the source are in `benchmarks/results/mtbench_sample.json`.

### Fields

| Field | Meaning |
|---|---|
| `id` | `q{question_id}:{model_a}:{model_b}` |
| `question_id` | MT-Bench question id |
| `model_a`, `model_b` | The two models compared (as named in the source) |
| `question` | The turn-1 user message |
| `answer_a`, `answer_b` | Each model's turn-1 answer |
| `label` | Majority human vote: `model_a`, `model_b` or `tie` |
| `n_votes` | Number of human votes in the group |
| `votes` | Votes per label, e.g. `{"model_a": 2, "model_b": 0, "tie": 1}` |

The raw rows are cached in `benchmarks/.cache/mtbench/` (git-ignored); pass
`--refresh` to download them again.
