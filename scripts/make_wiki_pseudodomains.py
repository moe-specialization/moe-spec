"""
scripts/make_wiki_pseudodomains.py
Build the WikiText control: split WikiText-103 into three RANDOM pseudo-domains
(wiki0, wiki1, wiki2). The text in all three is the same kind, so a router has
no real domain structure to find. Purity on this data is the noise floor that
the proposal's validity rule asks for.

Reads  <data_dir>/wikitext_train.bin and wikitext_test.bin (made by data/prepare.py)
Writes <data_dir>/wiki{0,1,2}_{train,test}.bin  (same uint16 GPT-2 format)

Each document (ending in the EOT token) goes whole to one pseudo-domain, chosen
at random with a fixed seed. Train and test stay separate, as in prepare.py.

Usage
  python scripts/make_wiki_pseudodomains.py --data_dir data
"""

import argparse
import os

import numpy as np

EOT = 50256


def split_docs(arr):
    ends = np.flatnonzero(arr == EOT) + 1
    return np.split(arr, ends[:-1]) if len(ends) else [arr]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n", type=int, default=3, help="number of pseudo-domains")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    for split in ("train", "test"):
        src = os.path.join(args.data_dir, f"wikitext_{split}.bin")
        arr = np.fromfile(src, dtype=np.uint16)
        docs = split_docs(arr)
        groups = rng.integers(0, args.n, size=len(docs))
        for g in range(args.n):
            out = np.concatenate([d for d, gi in zip(docs, groups) if gi == g])
            path = os.path.join(args.data_dir, f"wiki{g}_{split}.bin")
            out.astype(np.uint16).tofile(path)
            print(f"{path}: {len(out):,} tokens from {(groups == g).sum():,} documents")
    print("Done. Use domains: [wiki0, wiki1, wiki2]")


if __name__ == "__main__":
    main()
