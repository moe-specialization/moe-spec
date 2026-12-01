"""
scripts/top_tokens.py
What does each expert actually handle? For every MoE layer and expert, list
  - its domain mix (share of its routed tokens from each domain),
  - the tokens it receives most often, and
  - its most DISTINCTIVE tokens: tokens (seen at least --min_count times) that
    are sent to this expert more often than to any other, ranked by
    P(expert | token).
No training. Uses the same fixed test windows as src/evaluate.py.

Usage
  python scripts/top_tokens.py --ckpt checkpoints/run_F/ckpt.pt --data_dir data
  python scripts/top_tokens.py --ckpt checkpoints/run_D/ckpt.pt checkpoints/run_B/ckpt.pt \
      --data_dir data --layers 1 5 6

Writes <out_dir>/<run_name>_top_tokens.md and .json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import MixedDomainLoader            # noqa: E402
from evaluate import autocast_ctx, load_model, pick_device  # noqa: E402


@torch.no_grad()
def collect(model, loader, n_batches, batch_size, ctx):
    layers = model.moe_layers()
    L, E, V = len(layers), layers[0].n_experts, model.config.vocab_size
    tok_counts = np.zeros((L, E, V), dtype=np.int64)
    dom_counts = np.zeros((L, E, len(loader.domains)), dtype=np.int64)
    for layer in layers:
        layer.record_routing = True
    for d_i, d in enumerate(loader.domains):
        for x, y, _ in loader.eval_batches(d, n_batches=n_batches, batch_size=batch_size):
            with ctx:
                model(x, y)
            tok = x.reshape(-1).cpu().numpy()
            for l_i, layer in enumerate(layers):
                idx = layer.last_topk_idx.reshape(len(tok), -1).cpu().numpy()
                for j in range(idx.shape[1]):
                    np.add.at(tok_counts[l_i], (idx[:, j], tok), 1)
                    dom_counts[l_i, :, d_i] += np.bincount(idx[:, j], minlength=E)
    for layer in layers:
        layer.record_routing = False
    return tok_counts, dom_counts


def show(enc, t):
    return repr(enc.decode([int(t)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="results/top_tokens")
    p.add_argument("--n_batches", type=int, default=20, help="test batches per domain")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--min_count", type=int, default=50)
    p.add_argument("--layers", type=int, nargs="*", help="1-based layers to print (default all)")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(args.out_dir, exist_ok=True)
    device = pick_device(args.device)

    for path in args.ckpt:
        model, ckpt = load_model(path, device)
        cfg = ckpt["config"]
        run = cfg["run_name"]
        if not model.moe_layers():
            print(f"{run}: dense model, skipping")
            continue
        loader = MixedDomainLoader(args.data_dir, domains=cfg["domains"],
                                   block_size=model.config.block_size, device=device)
        tok_counts, dom_counts = collect(model, loader, args.n_batches, args.batch_size,
                                         autocast_ctx(device))
        L, E, _ = tok_counts.shape
        layers = [l - 1 for l in args.layers] if args.layers else range(L)
        md = [f"# {run}: what each expert receives",
              f"{args.n_batches} test batches x {args.batch_size} x {model.config.block_size} tokens per domain.",
              "Distinctive = tokens seen >= %d times, ranked by P(expert | token), "
              "kept only if this expert is the token's most-used expert." % args.min_count, ""]
        js = {"run_name": run, "layers": {}}
        for l in layers:
            md.append(f"## Layer {l + 1}")
            total_tok = tok_counts[l].sum(axis=0)              # (V,) routing slots per token
            p_e_given_t = tok_counts[l] / np.maximum(total_tok, 1)
            argmax_e = tok_counts[l].argmax(axis=0)
            js["layers"][l + 1] = {}
            for e in range(E):
                n = dom_counts[l, e].sum()
                mix = {d: float(dom_counts[l, e, i] / max(n, 1)) for i, d in enumerate(loader.domains)}
                top = np.argsort(-tok_counts[l, e])[:args.top]
                ok = (total_tok >= args.min_count) & (argmax_e == e)
                cand = np.flatnonzero(ok)
                dist = cand[np.argsort(-p_e_given_t[e, cand])][:args.top]
                md.append(f"**E{e + 1}** ({n:,} slots; " +
                          ", ".join(f"{d} {v:.0%}" for d, v in mix.items()) + ")")
                md.append("- most frequent: " + " ".join(show(enc, t) for t in top))
                md.append("- most distinctive: " + " ".join(
                    f"{show(enc, t)}({p_e_given_t[e, t]:.0%})" for t in dist))
                md.append("")
                js["layers"][l + 1][f"E{e + 1}"] = {
                    "slots": int(n), "domain_mix": mix,
                    "top": [enc.decode([int(t)]) for t in top],
                    "distinctive": [[enc.decode([int(t)]), float(p_e_given_t[e, t])] for t in dist]}
        out = os.path.join(args.out_dir, f"{run}_top_tokens")
        with open(out + ".md", "w") as f:
            f.write("\n".join(md) + "\n")
        with open(out + ".json", "w") as f:
            json.dump(js, f, indent=2)
        print(f"{run}: wrote {out}.md")


if __name__ == "__main__":
    main()
