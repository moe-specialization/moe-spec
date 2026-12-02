"""
scripts/aggregate_seeds.py
Group the result JSONs from src/evaluate.py by configuration (everything except
the seed) and report mean ± standard deviation over seeds. Use these numbers in
the final report tables.

Usage
  python scripts/aggregate_seeds.py --results_dir results/final
  python scripts/aggregate_seeds.py --results_dir results/control

Writes <results_dir>/summary_seeds.md and summary_seeds.json
"""

import argparse
import glob
import json
import os

import numpy as np

METRICS = ["purity", "load_weighted_purity", "util", "min_layer_util", "nmi",
           "ablation_concentration", "loss_mean"]


def load_weighted_purity(counts):
    c = np.asarray(counts, dtype=float)          # layer x expert x domain
    vals = []
    for layer in c:
        tot = layer.sum(axis=1)
        used = tot > 0
        vals.append((layer[used].max(axis=1)).sum() / tot[used].sum())
    return float(np.mean(vals))


def setting(r):
    if r["balance"] == "dense":
        return "dense"
    if r["balance"] == "none":
        return "no balancing"
    if r["balance"] == "bias":
        return f"bias, {r['scope']}"
    return f"aux {r['aux_coef']}, {r['scope']}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/final")
    args = p.parse_args()

    groups = {}
    for path in sorted(glob.glob(os.path.join(args.results_dir, "*.json"))):
        if path.endswith("summary_seeds.json"):
            continue
        with open(path) as f:
            r = json.load(f)
        if "loss" not in r or r.get("step") not in (None, r.get("max_iters")):
            continue  # skip non-results and mid-training checkpoints
        if "counts" in r:
            r["load_weighted_purity"] = load_weighted_purity(r["counts"])
            r["min_layer_util"] = float(min(r["util_per_layer"]))
        key = (setting(r), tuple(r["domains"]))
        groups.setdefault(key, []).append(r)

    # Fixed column order: stories, code, math first, then any other domain alphabetically
    known = ["stories", "code", "math"]
    domains = sorted({d for (_, ds) in groups for d in ds},
                     key=lambda d: (known.index(d) if d in known else len(known), d))
    cols = METRICS + [f"loss_{d}" for d in domains]
    head = ["Setting", "Seeds"] + cols
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out = {}
    order = {"dense": 0, "no balancing": 1}
    for key in sorted(groups, key=lambda k: (order.get(k[0], 2), k[0])):
        runs = groups[key]
        seeds = sorted(r.get("seed") for r in runs)
        row = [key[0], ",".join(map(str, seeds))]
        stats = {"runs": [r["run_name"] for r in runs], "seeds": seeds}
        for c in cols:
            if c.startswith("loss_") and c != "loss_mean":
                vals = [r["loss"].get(c[5:]) for r in runs]
            else:
                vals = [r.get(c) for r in runs]
            vals = [v for v in vals if isinstance(v, (int, float))]
            if not vals:
                row.append("—")
                continue
            m, s = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            stats[c] = {"mean": m, "sd": s, "n": len(vals)}
            row.append(f"{m:.3f} ± {s:.3f}" if len(vals) > 1 else f"{m:.3f}")
        if runs[0].get("purity_per_layer"):
            ppl = np.array([r["purity_per_layer"] for r in runs])
            stats["purity_per_layer_mean"] = ppl.mean(axis=0).tolist()
            stats["purity_per_layer_sd"] = (ppl.std(axis=0, ddof=1) if len(runs) > 1 else 0 * ppl[0]).tolist()
        out[key[0]] = stats
        lines.append("| " + " | ".join(row) + " |")

    table = "\n".join(lines)
    with open(os.path.join(args.results_dir, "summary_seeds.md"), "w") as f:
        f.write(table + "\n\nValues are mean ± sample SD over seeds (one value = one seed).\n")
    with open(os.path.join(args.results_dir, "summary_seeds.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(table)


if __name__ == "__main__":
    main()
