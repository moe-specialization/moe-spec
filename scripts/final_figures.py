"""
scripts/final_figures.py
All figures for the final report, from the result JSONs written by
src/evaluate.py. Runs that differ only in seed are grouped into one setting and
drawn as mean ± standard deviation (error bars or bands).

  python scripts/final_figures.py
  python scripts/final_figures.py --results_dir results/final --control_dir results/control \
      --untrained_dir results/untrained --steps_dir results/oct28 --out_dir results/final/figures

Figures (each skipped, with a message, if its inputs are missing)
  fig1_tradeoff.png          purity vs utilization, one point per setting (Q1)
  fig2_purity_by_layer.png   purity per layer, mean ± SD band per setting (Q2)
  fig3_strength.png          purity vs auxiliary-loss strength, local vs global
  fig4_control.png           purity on real domains vs WikiText pseudo-domains (noise floor)
  fig5_ablation_vs_purity.png per-expert routing purity vs ablation damage concentration (Q3)
  fig6_over_training.png     purity at 25/50/75/100% of training
Reference line: dotted = untrained router (mean over results/untrained if present,
else 0.389 from the Nov 11 checkpoint).
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
UNTRAINED_DEFAULT = 0.389

# Setting -> short label and fixed color slot (never cycled)
LABELS = {
    "no balancing": ("A", 0),
    "aux 0.001, local": ("B-weak", 6),
    "aux 0.01, local": ("B", 1),
    "aux 0.1, local": ("C", 7),
    "aux 0.001, global": ("D-weak", 4),
    "aux 0.01, global": ("D", 2),
    "aux 0.1, global": ("E", 5),
    "bias, global": ("F", 3),
}


def setting(r):
    if r["balance"] == "dense":
        return "dense"
    if r["balance"] == "none":
        return "no balancing"
    if r["balance"] == "bias":
        return f"bias, {r['scope']}"
    return f"aux {r['aux_coef']:g}, {r['scope']}"


def label(s):
    return LABELS.get(s, (s, 0))[0]


def color(s):
    return SERIES[LABELS.get(s, (s, 0))[1]]


def load(dirpath, final_only=True):
    runs = []
    if not dirpath or not os.path.isdir(dirpath):
        return runs
    for path in sorted(glob.glob(os.path.join(dirpath, "*.json"))):
        try:
            with open(path) as f:
                r = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(r, dict) or "loss" not in r:
            continue
        is_final = r.get("step") in (None, r.get("max_iters"))
        if final_only and not is_final:
            continue
        runs.append(r)
    return runs


def group(runs):
    g = {}
    for r in runs:
        if r["balance"] != "dense":
            g.setdefault(setting(r), []).append(r)
    order = list(LABELS)
    return dict(sorted(g.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))


def ms(vals):
    v = np.asarray(vals, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def floor_line(ax, floor, horizontal=True):
    ax.axhline(floor, color=INK_2, linestyle=":", linewidth=1)
    ax.text(0.99, floor, " untrained router", transform=ax.get_yaxis_transform(),
            fontsize=7, color=INK_2, va="bottom", ha="right")


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def seeds_note(groups):
    n = sorted({len(v) for v in groups.values()})
    if n[-1] == 1:
        return "1 seed"
    return f"mean ± SD over {n[0]}" + (f"–{n[-1]}" if len(n) > 1 else "") + " seeds"


# ---------------------------------------------------------------------------

def fig_tradeoff(groups, floor, out):
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    pts = []
    for s, runs in groups.items():
        (um, us), (pm, ps) = ms([r["util"] for r in runs]), ms([r["purity"] for r in runs])
        if us > 0 or ps > 0:
            ax.errorbar(um, pm, xerr=us, yerr=ps, fmt="none", ecolor=color(s), capsize=3, zorder=2)
        ax.plot(um, pm, "o", color=color(s), ms=7, mec="white", mew=1.2, zorder=3,
                label=f"{label(s)}: {s} (n={len(runs)})")
        pts.append((pm, um, s))
    # Short letter labels, staggered so points that sit close together stay readable
    offsets = [(8, 2), (-26, 2), (8, -11), (-26, -11)]
    for i, (pm, um, s) in enumerate(sorted(pts)):
        ax.annotate(label(s), (um, pm), xytext=offsets[i % 4], textcoords="offset points",
                    fontsize=8, color=color(s), fontweight="bold")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    floor_line(ax, floor)
    ax.set_xlabel("Utilization (1.0 = experts used evenly)", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Routing purity (1.0 = fully specialized)", fontsize=8.5, color=INK_2)
    ax.set_title(f"Specialization vs. utilization ({seeds_note(groups)})", fontsize=10,
                 color=INK, loc="left")
    style(ax)
    save(fig, out, "fig1_tradeoff.png")


def fig_by_layer(groups, floor_layers, out):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for s, runs in groups.items():
        P = np.array([r["purity_per_layer"] for r in runs])
        x = np.arange(1, P.shape[1] + 1)
        m = P.mean(0)
        ax.plot(x, m, color=color(s), lw=2, marker="o", ms=5, mec="white", label=f"{label(s)} ({s})")
        if len(runs) > 1:
            sd = P.std(0, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=color(s), alpha=0.15, lw=0)
    x = np.arange(1, len(floor_layers) + 1)
    ax.plot(x, floor_layers, color=INK_2, ls=":", lw=1.2, label="untrained router")
    ax.set_xticks(x)
    ax.set_xlabel("Layer", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Routing purity", fontsize=8.5, color=INK_2)
    ax.set_title(f"Which layers specialize? ({seeds_note(groups)})", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    style(ax)
    save(fig, out, "fig2_purity_by_layer.png")


def fig_strength(groups, floor, out):
    lines = {"local": [], "global": []}
    for s, runs in groups.items():
        if runs[0]["balance"] == "aux":
            lines[runs[0]["scope"]].append((runs[0]["aux_coef"], *ms([r["purity"] for r in runs])))
    if sum(len(v) > 1 for v in lines.values()) == 0:
        print("skip fig3_strength.png: need at least two aux strengths for one scope")
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for i, (scope, pts) in enumerate(lines.items()):
        if not pts:
            continue
        pts.sort()
        c, m, sd = map(np.array, zip(*pts))
        col = SERIES[1] if scope == "local" else SERIES[2]
        if (sd > 0).any():
            ax.errorbar(c, m, yerr=sd, fmt="none", ecolor=col, capsize=3, zorder=2)
        ax.plot(c, m, color=col, marker="o", ms=6, mec="white", lw=2, zorder=3,
                label=f"{scope} scope")
    if "bias, global" in groups:
        m, _ = ms([r["purity"] for r in groups["bias, global"]])
        ax.axhline(m, color=SERIES[3], ls="--", lw=1)
        ax.text(0.01, m, " F: bias, global", transform=ax.get_yaxis_transform(),
                fontsize=7, color=SERIES[3], va="bottom")
    floor_line(ax, floor)
    ax.set_xscale("log")
    ax.set_xlabel("Auxiliary-loss coefficient (per layer)", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Routing purity", fontsize=8.5, color=INK_2)
    ax.set_title("Does balancing strength matter?", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False)
    style(ax)
    save(fig, out, "fig3_strength.png")


def fig_control(groups, ctrl_groups, floor, out):
    common = [s for s in groups if s in ctrl_groups]
    if not common:
        print("skip fig4_control.png: no control results matching a real-data setting")
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    x = np.arange(len(common))
    w = 0.38
    for j, (src, name, c) in enumerate([(groups, "stories / code / math", SERIES[0]),
                                        (ctrl_groups, "WikiText random pseudo-domains", SERIES[7])]):
        vals = [ms([r["purity"] for r in src[s]]) for s in common]
        ax.bar(x + (j - 0.5) * w, [v[0] for v in vals], yerr=[v[1] for v in vals], width=w * 0.92,
               color=c, capsize=3, label=name)
    floor_line(ax, floor)
    ax.axhline(1 / 3, color=INK_2, ls="--", lw=0.8)
    ax.set_xticks(x, [f"{label(s)}\n({s})" for s in common], fontsize=7.5)
    ax.set_ylim(0.3, None)
    ax.set_ylabel("Routing purity", fontsize=8.5, color=INK_2)
    ax.set_title("Is it real specialization? Real domains vs. no-structure control",
                 fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    style(ax)
    ax.xaxis.grid(False)
    save(fig, out, "fig4_control.png")


def expert_points(r):
    c = np.array(r["counts"], float)
    dm = np.array(r["ablation_damage"], float)
    tot = c.sum(2)
    pos = np.clip(dm, 0, None)
    dsum = pos.sum(2)
    m = (tot > 0) & (dsum > 0)
    pur = c.max(2)[m] / tot[m]
    conc = pos.max(2)[m] / dsum[m]
    same = (c.argmax(2) == pos.argmax(2))[m]
    return pur, conc, same


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fig_ablation(groups, out):
    picks = [s for s in ("aux 0.01, local", "aux 0.01, global", "bias, global", "no balancing")
             if s in groups and all("ablation_damage" in r for r in groups[s])]
    if not picks:
        print("skip fig5_ablation_vs_purity.png: no results with --ablation")
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(3.1 * len(picks), 3.3), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, picks):
        P, C, S, rhos = [], [], [], []
        for r in groups[s]:
            p, c, same = expert_points(r)
            P += list(p); C += list(c); S += list(same)
            rhos.append(spearman(p, c))
        ax.scatter(P, C, s=14, color=color(s), alpha=0.7, edgecolor="white", linewidth=0.5)
        ax.axvline(1 / 3, color=INK_2, ls="--", lw=0.8)
        ax.axhline(1 / 3, color=INK_2, ls="--", lw=0.8)
        rm, rs = ms(rhos)
        ax.set_title(f"{label(s)} ({s})\nrho {rm:+.2f}" + (f" ± {rs:.2f}" if len(rhos) > 1 else "")
                     + f" | same domain {np.mean(S):.0%}", fontsize=8, color=INK)
        style(ax)
        ax.set_xlabel("Routing purity of expert", fontsize=8, color=INK_2)
    axes[0].set_ylabel("Damage concentration", fontsize=8, color=INK_2)
    fig.suptitle("Does routing predict function? One dot per expert per layer (all seeds pooled)",
                 fontsize=9.5, color=INK, y=1.03)
    save(fig, out, "fig5_ablation_vs_purity.png")


def fig_over_training(steps_runs, floor, out):
    by = {}
    for r in steps_runs:
        if r["balance"] == "dense" or r.get("seed") != 1337:
            continue
        st = r.get("step") or r["max_iters"]
        by.setdefault(setting(r), {})[st] = (st, r["purity"], r["max_iters"])  # one point per step
    by = {s: sorted(v.values()) for s, v in by.items() if len(v) > 1}
    if not by:
        print("skip fig6_over_training.png: no mid-training results")
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    for s in [k for k in LABELS if k in by]:
        st, p, mx = zip(*by[s])
        ax.plot(np.array(st) / mx[0] * 100, p, color=color(s), lw=2, marker="o", ms=5,
                mec="white", label=f"{label(s)} ({s})")
    floor_line(ax, floor)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("% of training", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Routing purity", fontsize=8.5, color=INK_2)
    ax.set_title("When does specialization appear? (seed 1337)", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    save(fig, out, "fig6_over_training.png")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results/final")
    p.add_argument("--control_dir", default="results/control")
    p.add_argument("--untrained_dir", default="results/untrained")
    p.add_argument("--steps_dir", default="results/oct28",
                   help="folder with <run>_step<N>.json mid-training results")
    p.add_argument("--out_dir", default=None, help="default: <results_dir>/figures")
    args = p.parse_args()
    out = args.out_dir or os.path.join(args.results_dir, "figures")
    os.makedirs(out, exist_ok=True)

    groups = group(load(args.results_dir))
    if not groups:
        raise SystemExit(f"No MoE result JSONs in {args.results_dir}")
    ctrl = group(load(args.control_dir))
    untrained = load(args.untrained_dir)
    if untrained:
        floor = float(np.mean([r["purity"] for r in untrained]))
        floor_layers = np.mean([r["purity_per_layer"] for r in untrained], axis=0)
        print(f"untrained floor from {len(untrained)} runs: {floor:.3f}")
    else:
        floor = UNTRAINED_DEFAULT
        n_layers = len(next(iter(groups.values()))[0]["purity_per_layer"])
        floor_layers = np.full(n_layers, floor)
        print(f"no untrained results in {args.untrained_dir}; using {floor} (Nov 11 value)")

    print("settings:", {label(s): len(v) for s, v in groups.items()})
    fig_tradeoff(groups, floor, out)
    fig_by_layer(groups, floor_layers, out)
    fig_strength(groups, floor, out)
    fig_control(groups, ctrl, floor, out)
    fig_ablation(groups, out)
    steps = load(args.steps_dir, final_only=False) + load(args.results_dir, final_only=False)
    fig_over_training(steps, floor, out)


if __name__ == "__main__":
    main()
