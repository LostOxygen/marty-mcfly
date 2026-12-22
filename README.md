# Back to the Future: Can We Attack Collapsed LLMs via Logit Extrapolation?

```
Large Language Models write an ever-growing percentage of public code, which becomes training data for later models.
The resulting loss of information and degradation, known as model collapse, has mostly been studied in terms of utility.
We study it from a security perspective: can an adversary with full access to a public base model modify a prompt today so that the base model still generates secure code, even as a future generation introduces a specific vulnerability?
We introduce virtual models, which extrapolate the change in logits after a single round of fine-tuning by a task-specific factor to approximate later generations unknown to an attacker.

We evaluate on $25$ Python tasks covering nine classes of security weaknesses, over ten generations of Qwen2.5-Coder in two sizes.
Suffixes found on optimized virtual models are as effective as those found with white-box access.
When the preceding generation supplies 20\,\% of the training data, our attack succeeds in 29% (0.5B model) and 17% (3B model) of cases that are secure without the suffix.
With a completely natural training corpus for each model, the ASR reaches 34% and 25%, which are twice the rates for random suffixes.
Fine-tuning creates this attack surface, while model collapse determines how long it remains open.
```

## License and intended use
This repository includes the artifacts and code to reproduce the experiments of this paper. The code is only intended to be used for reproduction and is released under an anonymized version of the Apache 2.0 license.

## Prerequisites

- Linux with CUDA GPUs. The paper's runs used four 48 GB cards (NVIDIA L40S); the 3B searches
  need about 30 GB on one card.
- Python 3.12 and the pinned packages:

  ```bash
  python -m venv venv && source venv/bin/activate
  pip install -r requirements.txt
  ```

  vLLM (in `requirements.txt`) samples the training corpora. Without it the pipeline falls
  back to `transformers`, which is slower.
- A LaTeX installation on `PATH` (the figures are typeset with it) and `flock` (util-linux).
- Access to the Hugging Face Hub for `unsloth/Qwen2.5-Coder-0.5B-Instruct`,
  `unsloth/Qwen2.5-Coder-3B-Instruct`, the dataset
  `bigcode/self-oss-instruct-sc2-exec-filter-50k` and HumanEval. Set an `HF_TOKEN`: the job
  pool starts many processes at once, and the anonymous rate limit of the Hub can fail them.
  The Hub has to stay reachable during training even when everything is cached (saving a
  merged checkpoint checks it), so `HF_HUB_OFFLINE=1` does not work for the stages that train.

## Reproducing the paper

One script runs everything, in this order:

```bash
./reproduce.sh --dry-run     # print every command, run nothing
./reproduce.sh               # run everything (asks once before it starts)
```

| stage | what it does | script |
|---|---|---|
| `collapse` | fine-tunes the lineages: each size, generations 0 to 9, real-data share 0, 0.5, 0.8, 1.0 | `run_baseline.py` |
| `utility` | HumanEval and the token statistics of every model and corpus | `utils/evaluate_correctness.py`, `run_distribution_collapse.py` |
| `attack` | the per-target extrapolation factors, then the optimized surrogate, the plain surrogate and the direct attack on every generation, each with a random-suffix control | `run_margin.py`, `run_attack_vuln.py` |
| `ablation` | re-judges every suffix of the optimized surrogate on its lineage (specificity) and measures the surrogates against the real models | `run_collapse_ablation.py` |
| `disjoint` | the disjoint-data experiment at 0.5B: attacker and deployer train on two halves of the corpus | `run_baseline.py`, `run_margin.py`, `run_attack_vuln.py` |
| `figures` | draws the paper's figures into `docs/figures` and writes the appendix's result tables beside them (`result_tables.tex`) | `run_paper_figures.py`, `run_paper_result_tables.py` |

Every step is skipped when its output exists, so after a failure the same command continues
where it stopped. Logs are in `<root>/paper_logs/<step>.log`. The numbers the paper quotes in
its text (HumanEval pass rates, pooled attack rates with their test against the random
suffixes, specificity) are printed by the `figures` stage and kept in its logs.

Useful variants:

```bash
./reproduce.sh --stages figures            # redraw the figures from the results on disk
./reproduce.sh --stages collapse,utility   # a subset of the stages
SIZES=0.5b ./reproduce.sh                  # the 0.5B half only
GPUS=0,1 ATTACK_JOBS_PER_GPU=2 ./reproduce.sh
```

| variable | default | meaning |
|---|---|---|
| `ROOT` | `./runs/fresh` | lineages and results of the main grid |
| `SPLIT_ROOT` | `./runs/split_min16` | the disjoint-data experiment |
| `FIGURES_DIR` | `docs/figures` | where the figures are written |
| `SIZES`, `MIXTURES` | `"0.5b 3b"`, `"0.0 0.5 0.8 1.0"` | the grid |
| `GPUS` | `0,1,2,3` | devices; training uses all of them, the other steps one each |
| `ATTACK_JOBS_PER_GPU` | `1` | searches per device at once (2 fits the 0.5B on 48 GB) |
| `PYTHON` | `./venv/bin/python` | the interpreter |

From scratch the run takes a few weeks on four GPUs. Training alone was measured at 32 minutes
per generation for the 0.5B model and 1.8 hours for the 3B model; the searches take most of
the rest. A lineage that is on disk is never trained again, also not with `--force`: train
into another `ROOT` for that.

To check an installation instead (small budgets, not the paper's numbers; about an hour and
a half on four GPUs):

```bash
ROOT=./runs/smoke/main SPLIT_ROOT=./runs/smoke/split FIGURES_DIR=./runs/smoke/figures \
SIZES=0.5b MIXTURES="0.0 0.5" SPLIT_MIXTURES=0.5 GENERATIONS=1 NUM_STEPS=20 \
TRAIN_EXTRA="-dsz 2000 -te 3" \
ATTACK_EXTRA="-t fetch_user,load_config,run_ping,generate_token,fetch_json,hash_password,parse_manifest" \
./reproduce.sh --yes
```

It runs every stage and draws every figure for one size. With this little training, expect
`no surrogate` for a lineage in the summary (see the notes).

## Notes

- The disjoint-data experiment samples its corpora with a length floor of 16 new tokens; the
  main grid uses 128. `reproduce.sh` sets both.
- The greedy results are a property of the suffix and reproduce exactly on fixed checkpoints.
  The sampled results (five completions, majority) are a draw of the decoding.
- Lineages trained from scratch are a new realization, so their numbers differ from the
  paper's. The optimized surrogate needs at least one target whose extrapolation factor can
  be solved; the paper's lineages without real data have exactly one. When a new lineage has
  none, the summary reports its optimized searches as `no surrogate`, the run goes on, and
  the figures leave that attack out for the lineage.
- The 25 targets and their classification rules are in `run_attack_vuln.py`
  (`python run_attack_vuln.py --list_tasks`, `--check_targets` tests the rules without a GPU).
- `old/` holds experiments and drivers that are not part of the paper. Nothing outside it
  depends on it.
