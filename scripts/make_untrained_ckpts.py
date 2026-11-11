"""
Write untrained (random-weight) MoE checkpoints, to measure the metric floor.

An untrained router already sorts tokens by domain a little, because the
domains use different tokens. Evaluating these checkpoints shows what purity,
utilization and NMI look like with no learning at all.

  python scripts/make_untrained_ckpts.py --out_dir /tmp/untrained
  python src/evaluate.py --ckpt "/tmp/untrained/*/ckpt.pt" --data_dir data --out_dir /tmp/untrained_results

The model shape matches the MoE runs (6 layers, 6 experts, top-2).
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import GPT, GPTConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    kw = dict(n_experts=6, balance="aux", scope="global", aux_coef=0.01)
    for seed in args.seeds:
        torch.manual_seed(seed)
        mcfg = GPTConfig(**kw)
        model = GPT(mcfg)
        name = f"untrained_s{seed}"
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
        cfg = dict(run_name=name, domains=["stories", "code", "math"],
                   max_iters=5000, seed=seed, **kw)
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__,
                    "config": cfg, "step": 5000, "eval_history": [],
                    "train_minutes": 0.0},
                   os.path.join(args.out_dir, name, "ckpt.pt"))
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
