# Do MoE Experts Specialize Under Load Balancing?

NYU Machine Learning, Fall 2026 final project.
Team: Achyuthan Sivasankar, Archi Patel, Ashik M John

## Question

When we force the experts in a Mixture-of-Experts model to share work evenly, do they
stop specializing, and does that matter? We reproduce the main finding of Falke et al.
(2026), "MoE Routing Testbed" (balancing *scope* matters more than balancing *method*),
on domains that share vocabulary (stories, code, math), and extend it with per-layer
analysis, expert ablation, a balancing-strength sweep and a no-structure control.

- **Q1.** Does scope still matter more than method when domains overlap?
- **Q2.** Which layers specialize?
- **Q3.** Does routing purity predict what happens when an expert is switched off?

## Repo structure

| Path | What it is |
|---|---|
| `data/prepare.py` | Download, tokenize and split each domain (TinyStories, CodeParrot Python, GSM8K + OpenWebMath, WikiText-103) |
| `src/model.py` | Decoder-only transformer, adapted from nanoGPT |
| `src/moe.py` | MoE layer (6 experts, top-2, no token dropping) and the balancing rules: none, auxiliary loss (local / global scope), bias-based |
| `src/data.py` | Mixed-domain loader: one domain per sequence, all domains in every batch |
| `src/train.py` | Training loop; saves checkpoints at 25/50/75/100% of training |
| `src/evaluate.py` | Routing purity, utilization, NMI, per-domain loss, expert ablation |
| `src/plots.py` | Cross-run plots and summary table (one dot per run) |
| `scripts/final_runs.sh` | **Every remaining run, in priority order** (see below) |
| `scripts/final_runs.slurm` | Slurm wrapper for NYU Torch |
| `scripts/final_figures.py` | Report figures with seed error bars |
| `scripts/aggregate_seeds.py` | Mean ± SD over seeds per setting |
| `scripts/ablation_checks.py` | Purity vs damage: Spearman rho (pooled and within layer), permutation p-values |
| `scripts/make_untrained_ckpts.py` | Random-weight checkpoints for the untrained-router floor |
| `scripts/make_wiki_pseudodomains.py` | WikiText split into 3 random pseudo-domains (control) |
| `scripts/top_tokens.py` | Most frequent and most distinctive tokens per expert |
| `configs/` | One YAML per run (see `configs/README.md`) |
| `results/` | Metrics (JSON), plots and summaries (see `results/README.md`) |
| `docs/` | Checkpoint write-ups and their figures |
| `notebooks/colab_runner.ipynb` | Colab version of the training/eval loop |

## Setup

    pip install -r requirements.txt
    python data/prepare.py --out_dir data            # ~20M train / 1M test tokens per domain
    python src/moe.py                                 # self-test of the MoE layer

## Model and training (identical in every run)

6 layers, width 256, 4 heads, context 256, GPT-2 tokenizer. Every feed-forward layer is
an MoE layer with 6 experts (hidden 1024), top-2 routing, router softmax in fp32, no
token dropping: 33.4M parameters, about 21M active per token. The dense baseline uses
one feed-forward layer of width 2048, so compute per token matches. Batches hold 16
sequences per domain (48 x 256 tokens); AdamW, lr 6e-4 with 200 warm-up steps and cosine
decay to 6e-5, bfloat16, 5,000 steps (61M tokens). One A100 per run, about 4 minutes.

## Runs

| Run | Balancing | Scope | Strength | Seeds |
|---|---|---|---|---|
| dense | none (no MoE) | – | – | 1337, 1338 |
| A | none | – | – | 1337, 1338 |
| B-weak | auxiliary loss | local (per sequence) | 1e-3 | 1337, 1338, 1339 |
| B | auxiliary loss | local | 1e-2 | 1337, 1338, 1339 |
| C | auxiliary loss | local | 1e-1 | 1337, 1338, 1339 |
| D-weak | auxiliary loss | global (whole batch) | 1e-3 | 1337, 1338, 1339 |
| D | auxiliary loss | global | 1e-2 | 1337, 1338, 1339 |
| E | auxiliary loss | global | 1e-1 | 1337, 1338, 1339 |
| F | bias-based (loss-free) | global | step 1e-3 | 1337, 1338, 1339 |
| ctrl_B, ctrl_D, ctrl_F | as B, D, F | | | 1337, on WikiText split at random into 3 pseudo-domains |

Note: the proposal's weak/strong auxiliary strengths are 1e-3 / 1e-2. Our original
configs called 1e-2 "weak" and 1e-1 "strong"; B and D therefore ran at the proposal's
strong value, and B-weak / D-weak are the proposal's weak runs.

## Reproducing everything

On a GPU node (NYU Torch), from the repo root:

    sbatch scripts/final_runs.slurm        # or: bash scripts/final_runs.sh

`final_runs.sh` trains and evaluates every run above (skipping any that already exist),
then writes the summaries and figures. Phases can be run on their own, e.g.
`bash scripts/final_runs.sh 1` for the strength sweep; see the header of the script.
Figures and summary tables only (no GPU, no data download): `bash scripts/final_runs.sh figs`.

Single run by hand:

    python src/train.py --config configs/run_D.yaml --seed 1338 --run_name run_D_s1338
    python src/evaluate.py --ckpt checkpoints/run_D_s1338/ckpt.pt --data_dir data \
        --out_dir results/final --ablation

## Results

- `results/final/summary_seeds.md`: mean ± SD per setting (the report's main table)
- `results/final/figures/`: report figures (trade-off, purity by layer, strength sweep,
  control, purity vs ablation damage, over training)
- `results/final/ablation_checks.txt`: Q3 statistics per run
- `results/control/`: WikiText control
- `results/oct28/`: the MVP runs (seed 1337) and mid-training evaluations

Checkpoints (about 135 MB each) are not in the repo; they are on NYU Torch.

## Acknowledgements

Model code adapted from nanoGPT (Karpathy, MIT License; see `LICENSE-nanoGPT`). Balancing references: Switch
Transformer (Fedus et al., 2022), Auxiliary-Loss-Free Load Balancing (Wang et al., 2024).
Setup and metrics follow Falke et al. (2026), MoE Routing Testbed.
