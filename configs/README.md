One YAML file per run. Every MoE config is identical except for the balancing block
(`balance`, `scope`, `aux_coef`, `bias_update`) and, for the control, `domains`.
Seeds are set on the command line (`--seed 1338 --run_name run_B_s1338`), not with extra files.

| File | Run | Balancing | Scope | aux_coef |
|---|---|---|---|---|
| dense.yaml | dense baseline, FFN width 2048 | – | – | – |
| run_A.yaml | A | none | – | – |
| run_B_weak.yaml | B-weak | aux | local | 1e-3 (proposal's weak) |
| run_B.yaml | B | aux | local | 1e-2 (proposal's strong) |
| run_C.yaml | C | aux | local | 1e-1 |
| run_D_weak.yaml | D-weak | aux | global | 1e-3 |
| run_D.yaml | D | aux | global | 1e-2 |
| run_E.yaml | E | aux | global | 1e-1 |
| run_F.yaml | F | bias (loss-free), step 1e-3 | global | – |
| ctrl_B/D/F.yaml | control | as B, D, F | | on `[wiki0, wiki1, wiki2]` |

The comments inside run_B/D ("WEAK") and run_C/E ("STRONG") use the original labels;
relative to the proposal, B and D are its strong setting (see the main README).
Write small numbers with a decimal point (`1.0e-3`); `train.py` also converts `1e-3`.
