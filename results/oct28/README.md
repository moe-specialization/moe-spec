Results of the Oct 28 runs behind the MVP update: dense, A, B, D and F, seed 1337,
5,000 steps each, trained on NYU Torch (one A100 per run) from commit `1305ab1`.

- `<run>.json`: metrics for the final checkpoint, from `src/evaluate.py --ablation`
  (routing counts, purity / utilization / NMI per layer, per-domain loss, expert
  ablation damage and concentration).
- `<run>_step1250.json`, `_step2500`, `_step3750`: the same metrics at 25/50/75% of
  training, without ablation.
- `<run>_usage.png`, `<run>_ablation.png`: per-run plots from `evaluate.py`.
- `specialization_vs_utilization.png`, `purity_by_layer.png`, `loss_by_domain.png`,
  `summary.md`: cross-run plots and table from `src/plots.py`.

The checkpoints themselves are not in the repo (about 135 MB each); see the shared Drive
folder `moe-checkpoints`. The `checkpoint` field in each JSON is relative to that folder.
