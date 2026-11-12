"""
Extra checks on the expert-ablation results, from the saved result JSONs (no GPU).

  python scripts/ablation_checks.py --results_dir results/oct28

For each run (A, B, D, F) this prints:
  - purity and load-weighted purity (each expert weighted by its tokens)
  - utilization per layer and the smallest expert share per layer
  - ablation concentration and its noise level
  - Spearman correlation between routing purity and damage concentration over
    experts, pooled over layers and within each layer, with permutation p-values
  - how often an expert's main routed domain is also its most-hurt domain

Why these checks exist
  * Damage concentration is the largest share of three positive numbers, so its
    minimum is 1/3 and its value for random noise is about 0.6, not 1/3.
  * Experts differ a lot between layers (layer 1 does the most damage), so a
    correlation pooled over layers can be a layer effect. The within-layer
    version removes that.
"""

import argparse
import json
import os

import numpy as np


def rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # average ranks over ties
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def centered_ranks(x):
    r = rank(x)
    return r - r.mean()


def within_layer_rho(pur, conc, mask):
    """Spearman correlation after ranking inside each layer."""
    P, C = [], []
    for l in range(pur.shape[0]):
        k = mask[l]
        if k.sum() > 1:
            P += list(centered_ranks(pur[l][k]))
            C += list(centered_ranks(conc[l][k]))
    return float(np.corrcoef(P, C)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results/oct28")
    p.add_argument("--runs", nargs="+", default=["run_A", "run_B", "run_D", "run_F"])
    p.add_argument("--n_perm", type=int, default=5000)
    args = p.parse_args()
    rng = np.random.default_rng(0)

    for name in args.runs:
        with open(os.path.join(args.results_dir, f"{name}.json")) as f:
            d = json.load(f)
        c = np.array(d["counts"])                  # layer x expert x domain
        dm = np.array(d["ablation_damage"])        # layer x expert x domain
        n_layers, n_experts, _ = c.shape
        tot = c.sum(2)
        used = tot > 0
        pur = np.where(used, c.max(2) / np.where(used, tot, 1), np.nan)
        pos = np.clip(dm, 0, None)
        dsum = pos.sum(2)
        conc = np.where(dsum > 0, pos.max(2) / np.where(dsum > 0, dsum, 1), np.nan)
        m = used & (dsum > 0)

        print(f"\n== {name}")
        lw = np.mean([c[l].max(1).sum() / c[l].sum() for l in range(n_layers)])
        print(f"purity {d['purity']:.3f} | load-weighted purity {lw:.3f}")
        share = tot / tot.sum(1, keepdims=True)
        print("utilization per layer", np.round(d["util_per_layer"], 2),
              "| min", round(min(d["util_per_layer"]), 2))
        print("smallest expert share per layer (%)", np.round(share.min(1) * 100, 2))
        print(f"ablation concentration {np.nanmean(conc):.3f}; negative damage entries "
              f"{(dm < 0).mean() * 100:.1f}%; total damage per expert (positive part) "
              f"{dsum[used].mean():.3f}")
        print("total damage per layer", np.round(dsum.mean(1), 3))

        P, C = pur[m], conc[m]
        rho = spearman(P, C)
        perm = [spearman(rng.permutation(P), C) for _ in range(args.n_perm)]
        p_pool = (np.sum(np.abs(perm) >= abs(rho)) + 1) / (args.n_perm + 1)

        rho_w = within_layer_rho(pur, conc, m)
        hits = 0
        for _ in range(args.n_perm):
            pp = np.array(pur, copy=True)
            for l in range(n_layers):
                k = np.where(m[l])[0]
                pp[l, k] = rng.permutation(pur[l, k])
            if abs(within_layer_rho(pp, conc, m)) >= abs(rho_w):
                hits += 1
        p_within = (hits + 1) / (args.n_perm + 1)

        main_dom, hurt_dom = c.argmax(2)[m], pos.argmax(2)[m]
        pm = np.bincount(main_dom, minlength=3) / m.sum()
        ph = np.bincount(hurt_dom, minlength=3) / m.sum()
        print(f"n experts {m.sum()} | rho pooled {rho:+.2f} (p {p_pool:.4f}) | "
              f"rho within layer {rho_w:+.2f} (p {p_within:.4f})")
        print(f"main domain = most-hurt domain: {(main_dom == hurt_dom).mean():.0%} "
              f"(chance from the two marginals {float((pm * ph).sum()):.0%})")

    # Noise level of the concentration measure: share of the largest of 3 random positives
    x = rng.exponential(size=(200000, 3))
    y = np.abs(rng.normal(size=(200000, 3)))
    print("\nConcentration for random positive numbers (not 1/3): "
          f"exponential {np.mean(x.max(1) / x.sum(1)):.2f}, "
          f"half-normal {np.mean(y.max(1) / y.sum(1)):.2f}")


if __name__ == "__main__":
    main()
