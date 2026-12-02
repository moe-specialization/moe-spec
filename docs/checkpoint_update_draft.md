# Do MoE Experts Specialize Under Load Balancing?
Investigation & Iteration Checkpoint, November 11, 2026

> **Superseded.** This is the Nov 11 checkpoint, based on one seed per run. The final
> results (2 to 3 seeds per setting, the strength sweep and the WikiText control) are in
> `results/final/` and `results/control/`, and they change some conclusions here. In
> particular, the per-layer pattern in 4.7 and H2 (last layer most specialized, layer 5
> least) does not hold across seeds: which layer specializes most depends on the seed.
> The loss pattern in 3.2 also falls within seed-to-seed variation.

Achyuthan Sivasankar, Archi Patel, Ashik M John

Code: github.com/moe-specialization/moe-spec (private; we can add the teaching team)

---

## 1. Experiments completed so far

### Setup shared by every run

All runs use the same model, data, seed and training schedule. The balancing rule is the only thing that changes between MoE runs.

- **Model:** decoder-only transformer adapted from nanoGPT. 6 layers, width 256, 4 heads, 256-token context, GPT-2 tokenizer. Every feed-forward layer is an MoE layer with 6 experts (hidden width 1024) and top-2 routing, with no token dropping. 33.4M parameters in total, about 21M active per token.
- **Data:** three domains that share much of their vocabulary: stories (TinyStories), code (Python from CodeParrot-clean) and math (GSM8K + OpenWebMath). 20M training and 1M test tokens per domain, split by whole document so no text is in both splits.
- **Training:** 16 sequences per domain in every batch (48 x 256 tokens), AdamW, learning rate 6e-4 with 200 warm-up steps and cosine decay to 6e-5, bfloat16, 5,000 steps (61M tokens). Seed 1337 in every run, so initialization and data order are identical.
- **Compute:** one A100 on NYU Torch per run.
- **Evaluation:** every model is scored on the same 409,600 test tokens per domain. Routing metrics come from the experts each token is sent to: routing purity, utilization and normalized mutual information (NMI) with the domain label. We also report per-domain test loss.

### Runs

| Run | Balancing | Scope | Strength | Train time |
|---|---|---|---|---|
| Dense | none (no MoE) | n/a | n/a | 2.2 min |
| A | none | n/a | n/a | 4.1 min |
| B | auxiliary loss (Switch) | local (per sequence) | 0.01 | 4.5 min |
| D | auxiliary loss (Switch) | global (whole batch) | 0.01 | 4.3 min |
| F | bias-based, loss-free | global (whole batch) | step 0.001 | 4.1 min |

One seed (1337) per run, each at the full planned length.

What each run is for:

- **Dense** is the same model with an ordinary feed-forward layer of width 2048 (2 experts x 1024), so it does the same computation per token as the MoE models. It tells us whether MoE helps at equal compute.
- **A** has no balancing. It shows what the router does on its own.
- **B vs D** use the same loss and the same strength and differ only in scope. This is the main comparison.
- **D vs F** use different methods at the same global scope. This tests whether the method matters.

### Results

| Run | Setting | Purity | Util. | NMI | Loss stories | Loss code | Loss math | Loss mean |
|---|---|---|---|---|---|---|---|---|
| Dense | dense baseline | n/a | n/a | n/a | 2.303 | 2.201 | 4.389 | 2.965 |
| A | no balancing | 0.504 | 0.863 | 0.103 | 2.200 | 2.129 | 4.296 | 2.875 |
| B | aux 0.01, local | 0.362 | 0.999 | 0.003 | 2.203 | 2.148 | 4.316 | 2.889 |
| D | aux 0.01, global | 0.542 | 0.999 | 0.151 | 2.194 | 2.131 | 4.289 | 2.871 |
| F | bias, global | 0.551 | 1.000 | 0.169 | 2.187 | 2.122 | 4.285 | 2.865 |

Purity is 0.333 only if routing ignored the tokens. An untrained router already scores about 0.389 (4.4), so we use that as the reference. Purity and NMI are averaged over experts and layers.

Every MoE run has lower mean test loss than the dense baseline: 0.090 (A), 0.076 (B), 0.094 (D) and 0.100 (F) lower. The differences between MoE runs are at most 0.024 and rest on one seed each, so we do not treat the ordering among them as established.

### Pipeline checks run before training

Before the real runs we tested the pipeline on synthetic data where each domain has its own token range. The MoE layer matched a token-by-token reference implementation. A hand-built perfect router scored purity and NMI of 1, a random router scored near chance, and the utilization metric flagged a collapsed router. This testing found three bugs, covered in the Challenges section.

### Configured but not yet run

- **Runs C and E** (strong auxiliary loss, 0.1, local and global scope) have config files in the repo and were never run. Only dense, A, B, D and F exist (NYU Torch, Oct 28). They are above the proposal's strength grid (6.1, row 1).
- **Mid-training checkpoints** at 25/50/75% of training are saved by every run and have now been evaluated (4.6). Nothing earlier than 25% was saved.

---

## 2. Ablations

All numbers in this section come from the Oct 28 runs (one seed, 5,000 steps), computed from the routing counts and ablation results saved by `src/evaluate.py --ablation`, with no retraining. The checks beyond the saved metrics are in `scripts/ablation_checks.py`.

### 2.1 Design ablation: balancing scope vs. method

Runs B, D and F change one thing at a time. B and D use the same auxiliary loss at the same strength (0.01) and differ only in scope. D and F share global scope and differ only in method (auxiliary loss vs. bias). Since the Oct 28 update we added load-weighted purity, where each expert counts in proportion to the tokens it handles.

| Run | Setting | Purity | Load-weighted purity | Util. | NMI | Mean loss |
|---|---|---|---|---|---|---|
| A | no balancing | 0.504 | 0.478 | 0.863 | 0.103 | 2.875 |
| B | aux 0.01, local | 0.362 | 0.361 | 0.999 | 0.003 | 2.889 |
| D | aux 0.01, global | 0.542 | 0.540 | 0.999 | 0.151 | 2.871 |
| F | bias, global | 0.551 | 0.551 | 1.000 | 0.169 | 2.865 |

- **Scope matters far more than method.** Changing scope from global to local (D to B) drops purity from 0.542 to 0.362 and NMI from 0.151 to 0.003. Changing the method at global scope (D to F) moves purity by 0.010. This matches Falke et al. (2026) and the proposal's H1.
- **Two floors.** If routing ignored the token, purity would be 0.334 to 0.337 (a teammate's simulation from each run's expert loads and token counts). An untrained router with random weights reaches about 0.389 (4.4), because the domains use different tokens. We use 0.389 as the reference. A, D and F are well above it, and B (0.362) is below it, in every layer (3.1, 4.4).
- **Load weighting.** It changes nothing for the balanced runs and lowers A from 0.504 to 0.478. The ordering D, F > A > B holds, and A's gap to D and F is larger than the unweighted numbers showed (4.2).
- **Strength.** B and D ran at 0.01, which is the proposal's strong value (weak 1e-3, strong 1e-2), although our configs label it weak. So B and D are the proposal's C and E, and the B against D gap may partly reflect a strong penalty and not local scope alone (4.3).
- **Figures.** Figures 2 and 3 show both reference levels: the untrained router (0.389, dotted) and the independent-routing floor (dashed). Figure 1 plots experts, not run-level purity, so it has neither line.

### 2.2 Expert ablation: does routing predict function? (H3)

For every expert in every layer (36 per run) we switched that one expert off by masking it in the router and measured the rise in test loss on each domain, using 10 test batches per domain. For each expert we compare two things.

- **Routing purity:** the share of its tokens that come from its main domain.
- **Damage concentration:** the share of its loss increase (counting only increases) that falls on the single most-hurt domain.

| Run | Purity | Damage concentration | Spearman rho, purity vs concentration (all layers pooled) | rho within each layer | Main domain = most-hurt domain (chance about 34%) | Loss increase per expert, summed over domains |
|---|---|---|---|---|---|---|
| F | 0.551 | 0.686 | +0.85 (p < 0.001) | +0.78 (p < 0.001) | 83% | 0.160 |
| D | 0.542 | 0.687 | +0.79 (p < 0.001) | +0.64 (p < 0.001) | 83% | 0.142 |
| A | 0.504 | 0.653 | +0.67 (p < 0.001) | +0.69 (p < 0.001) | 74% | 0.182 |
| B | 0.362 | 0.518 | +0.23 (p = 0.18) | +0.07 (p = 0.74) | 53% | 0.117 |

p-values are from permutation tests. Run A has 35 experts in the correlation because one expert in layer 1 receives no tokens and has no purity.

![Figure 1. Expert routing purity against damage concentration](figures/fig_ablation_vs_purity.png)

*Figure 1. Each dot is one expert in one layer. Both measures are at least 1/3 by construction (dashed lines). rho is the Spearman correlation with ranks taken within each layer. "Same domain" is how often the domain an expert serves most is also the domain hurt most when it is removed (about 1/3 would be chance).*

- **Routing purity predicts what an expert does in the globally balanced runs.** In D and F, experts that route mostly one domain are also the ones whose removal hurts mostly one domain, and for 83% of experts the domain they serve most is the domain hurt most when they are removed. H3 holds for these runs, and for A (74%).
- **The result is not a layer effect.** Layer 1 experts do far more damage than others (total damage per expert 0.29 to 0.43 in layer 1, against 0.05 to 0.16 elsewhere), and layers differ in purity, so a correlation pooled over layers could come from that. Ranking inside each layer gives the same answer for A, D and F (+0.69, +0.64, +0.78).
- **Local balancing removes the relation.** In B the correlation is +0.23 pooled and +0.07 within layers, with no sign of a relation. B's main domain matches its most-hurt domain for 53% of experts, a little above the 35% expected by chance (binomial p about 0.02), so we call the link weak and not absent. Removing a B expert also does the least damage (0.117, against 0.142 to 0.182). Its experts do close to the same thing.

**What we do not claim.** Damage concentration has a minimum of 1/3 but its value for noise is not 1/3. The largest share of three random positive numbers averages about 0.57 to 0.61 in a simulation, so the concentrations of A, D and F (0.65 to 0.69) are only modestly above a noise-like level and B's 0.518 is below it. (Our proposal's metric table read about 0.33 as diffuse damage. That is the minimum, not a noise level.) We therefore do not read B's concentration as evidence of hidden domain-specific function. The correlation and the same-domain match are the evidence we use.

**Limits.** One seed per run. The ablation uses 10 test batches per domain (about 82k tokens per domain), so small damage values are noisy (4.6% to 5.6% of damage entries in A, D and F are negative). The independent-routing floor treats tokens as independent, and tokens from the same document are not, so that floor is a little higher than shown.

## 3. Failure and error analysis

Each item says what we saw, what we think explains it, how strong the evidence is, and what we do next.

### 3.1 Local balancing removes the domain information from the router (run B)

**Seen.** Run B (aux loss, local scope) has NMI 0.003 and purity 0.362, close to chance (0.333) and below an untrained router (about 0.39, see 4.4), while using the experts almost perfectly evenly (utilization 0.999). Run D has the same loss and strength but global scope, and reaches NMI 0.151 and purity 0.542.

**Why.** We think this follows from how the local loss meets our data. Every training sequence comes from a single domain (the loader draws each sequence from one domain's file). The local loss is computed per sequence and is smallest when that sequence spreads its tokens evenly over all six experts. So it directly penalizes the router for sending a stories sequence mostly to a few experts, and the router's cheapest way to satisfy it is to use every expert for every domain. The global loss only asks for even use over the whole mixed batch, which leaves room for different domains to prefer different experts.

**Evidence.** The mechanism comes from reading the loss and the loader, and the metrics fit it. If every expert took an equal share of every single-domain sequence, purity would be exactly 1/3, and B's 0.362 is close to that. B is also below an untrained router in every layer (0.350 to 0.373, against 0.365 to 0.419 for the three untrained seeds), and it was already at 0.364 at 25% of training (4.6). The ablation agrees: B's experts are close to interchangeable (2.2). We have not tested the mechanism directly. A stronger local loss (run C, 0.1) should push purity and NMI lower still, and a weaker one (0.001) higher. Note that 0.01 is the proposal's *strong* value (4.3), so the local-scope result so far is at that setting only.

### 3.2 The loss cost of local balancing is larger on harder domains

**Seen.** Test loss of B minus D, by domain: stories +0.009, code +0.017, math +0.027. Measured against the dense baseline, B's improvement is also smaller than D's in every domain (stories 0.100 vs 0.109, code 0.053 vs 0.070, math 0.073 vs 0.100).

**Why (hypothesis).** The domains that are harder to predict may be the ones that benefit most from specialized experts, so removing specialization costs them most.

**Evidence.** Weak. Each number is one seed and the gaps are 0.01 to 0.03. We cannot yet separate this from seed-to-seed noise, so we report it as a pattern to check and not as a result. Three seeds per configuration are needed.

### 3.3 Math loss is about twice that of the other domains in every model

**Seen.** Dense test loss is 2.303 (stories), 2.201 (code) and 4.389 (math), and every MoE run shows the same gap (math about 4.3, others about 2.1 to 2.2). MoE does not close it: the improvement over dense on math (0.073 to 0.104) is about the same as on the other domains.

**Why.** The Oct 28 update said the math mix is "more varied". We checked this on the test data. By token statistics, math is clearly the most varied domain:

| Domain | Distinct tokens in 1M test tokens | Share of tokens covered by the 1,000 most common | Unigram entropy (nats) |
|---|---|---|---|
| stories | 8,350 | 91% | 5.95 |
| code | 14,905 | 85% | 5.16 |
| math | 28,211 | 71% | 7.33 |

Math is also a mix of two sources: 37.9% of its test documents are GSM8K-style word problems (counted by document, not by token), and the rest is web text about math.

**Evidence.** Moderate. The statistics fit the explanation, but unigram entropy is only a rough proxy for difficulty, and we have not separated GSM8K from OpenWebMath to measure their losses individually. The gap is a property of the data and the small model, not of routing, so it does not affect the balancing comparison. It does mean that mean test loss is dominated by math, so we report loss per domain and not only the mean.

### 3.4 Blind spots in our own metrics

- **Purity ignores load.** In `evaluate.py`, purity is a plain average over experts, and experts that received no tokens are dropped from the average. A rarely used expert counts as much as a busy one, and a dead expert does not lower the score. This mattered for run A, where some experts are nearly unused (4.1). We now compute a load-weighted purity from the saved routing counts: A falls from 0.504 to 0.478, and B, D and F change by at most 0.002 (2.1). We report both.
- **Purity is a statement about routing, not function.** A router can send a domain's tokens to an expert without that expert being needed for the domain. The expert ablation (2.2) tests this. In the globally balanced runs, routing purity does predict function. In B it does not.
- **Damage concentration has no 1/3 noise level.** We first read 1/3 as the value for an expert unrelated to the domains. It is only the minimum, and random positive damage gives about 0.6 (2.2). We use the correlation with purity and the same-domain match instead.
- **The floor needs two numbers.** Treating tokens as independent gives 0.334 to 0.337, and an untrained router gives about 0.389 (4.4). We use 0.389. A sequence-level permutation baseline cannot be computed from the saved counts, because they are totals per layer, expert and domain and the sequences are already summed together. It needs `evaluate.py` to log counts per sequence and a re-evaluation of the checkpoints (no retraining).

### 3.5 What we have not looked at

All our analysis is at the level of counts per expert and domain. We have not read which tokens each expert receives, so we cannot yet say what a "specialized" expert is specialized in (for example code punctuation vs. a topic). A token-level look at the top tokens per expert is a cheap next step.

The bugs we caught before training are covered in the Challenges section.

## 4. Unexpected findings

### 4.1 Run A partly collapsed, and the average hid it

**Expected.** We labelled run A "expected to collapse" in its config and in the MoE code: with no balancing, the router should send most tokens to a few experts.

**Seen.** Utilization averaged over layers is 0.863 (1.0 is perfectly even, 0 is collapse), which looks uneven but not collapsed. By layer it is 0.86, 0.92, 0.97, 0.94, 0.89 and 0.59, so one layer is much worse than the rest.

- **Layer 6.** Experts 1 and 6 receive 0.04% and 0.01% of the tokens, and two experts take 87% of the layer. They were already starved at 25% of training (0.34% and 0.15%; layer-6 utilization 0.53).
- **Layer 1.** Expert 3 receives no tokens at all at the end. It was at 6.1% at 25% of training, 2.2% at 50%, almost none at 75% (8 tokens in the test set) and none at the end, so it died later than the layer-6 experts.

**Why we missed it.** The Oct 28 update reported the six-layer average only. We now report utilization per layer and its minimum (0.59 for A, 0.996 or more for B, D and F).

**What it changes.**

- Without balancing, collapse is partial and sits mostly in the last layer, not spread across the model. That is a case for balancing that the average hid.
- The nearly unused experts had high purity, which inflated A's purity (0.504 against 0.478 load-weighted, 3.4).
- We still have not tested why collapse stayed partial. Possible reasons are that training is short (5,000 steps), that top-2 of 6 experts gives the router slack, and that mixing three domains in every batch keeps several experts busy. None of these is checked.

### 4.2 Global balancing did not cost any specialization

**Expected.** The project question assumes a tension: forcing experts to share work evenly might stop them specializing.

**Seen.** The two global methods have higher purity and NMI than the unbalanced run: A 0.504 and 0.103, D 0.542 and 0.151, F 0.551 and 0.169. Utilization went from 0.863 to 0.999 or better at the same time. The tension only appeared with local scope (run B). The ablation points the same way: purity predicts function in D and F as well as in A (2.2).

**Caveats.** A's unweighted purity is inflated by nearly unused experts (3.4, 4.1). Load-weighted, A is 0.478, so the gap to D (0.540) and F (0.551) is 0.06 to 0.07, not 0.04. It is still one seed. So the safe reading is "no evidence of a cost, and some evidence of a gain", not a settled benefit. Measured from the untrained floor (4.4), the gains are +0.09 (A, load-weighted), +0.15 (D) and +0.16 (F).

### 4.3 The loss we called "weak" is the proposal's "strong" value

**Expected.** Our configs call 0.01 the weak auxiliary strength (B and D) and 0.1 the strong one (C and E). A weak loss should nudge the router, not remove what it learned.

**Seen.** Run B (0.01, local) has NMI 0.003. By formula, the auxiliary term at perfect balance equals the coefficient per layer, so the total is about 0.06 summed over six layers, roughly 2% of a language-modeling loss near 2.9. It is small in value, yet it was decisive, because the local loss pushes every sequence toward even expert use (3.1).

**The label was off by a factor of 10.** The proposal (section 3.6, Proposed Techniques) says "We use weak α = 1e-3 and strong α = 1e-2", and its run table (5.1) says the same: B weak local, C strong local, D weak global, E strong global. So the 0.01 we call "weak" is the proposal's strong value, our B and D are the proposal's C and E, and our configured 0.1 is 10x the proposal's strong. The proposal's weak value was never run. The Oct 28 update described 0.01 as "10x the proposal", which is only true against the weak value. Whether the factor of 10 was deliberate is not recorded.

**What it changes.** Our headline result (local scope erases specialization) is measured at the proposal's strong setting only. We do not know whether it survives the proposal's weak setting. Rerunning B and D at 0.001 is the first experiment in section 7 (experiment 5).

### 4.4 An untrained router already scores purity near 0.39, not 0.333

This is a finding from our own checks since Oct 28, not from the training runs.

**Seen.** We built MoE models with random weights and no training and ran our normal evaluation (same data, same 50 test batches per domain). Three random initializations gave nearly identical results:

| Model | Purity | Utilization | NMI |
|---|---|---|---|
| Untrained, 3 seeds (range) | 0.385 to 0.391 | 0.980 to 0.981 | 0.013 to 0.014 |
| Untrained, mean | 0.389 | 0.981 | 0.013 |
| A, no balancing | 0.504 | 0.863 | 0.103 |
| B, aux local | 0.362 | 0.999 | 0.003 |
| D, aux global | 0.542 | 0.999 | 0.151 |
| F, bias global | 0.551 | 1.000 | 0.169 |

**Why.** Routing depends on the token being routed, and the three domains use different tokens, so even a random router sorts tokens by domain a little. "Chance" purity of 1/3 assumes tokens are assigned at random regardless of content, which a router never does.

**What it changes.**

- Measured from the untrained level, the gain from training is +0.115 (A), +0.153 (D) and +0.162 (F).
- Run B (0.362) is slightly below the untrained level (0.389), and its NMI (0.003) is below the untrained 0.013. So local balancing did not just fail to add specialization, it left the router at or below what random weights give. The Oct 28 update described B as "barely above chance (0.333)", and this is a more accurate statement. The same holds layer by layer: B scores 0.350 to 0.373 in every layer, below the lowest untrained value in that layer for all three seeds.
- The comparison between runs (scope matters more than method) is unaffected, since it uses the same metric on every run.

**Caveats.** This floor comes from random initialization and not from a trained model with its domain structure removed. A sequence-level permutation baseline cannot be computed from the saved counts (3.4), and the two floors may not agree. Three seeds is a small sample, though the spread is tight (0.006). To reproduce: `scripts/make_untrained_ckpts.py`, then `src/evaluate.py` on the output.

### 4.5 Matched our expectations

The loss-free bias method (F) came out about equal to the auxiliary loss at global scope (D): purity 0.551 vs 0.542, NMI 0.169 vs 0.151, mean loss 2.865 vs 2.871. This is consistent with Falke et al. (2026) that method matters less than scope. The gaps are small and rest on one seed.

### 4.6 Specialization is set by 25% of training, as the proposal expected

**Expected.** The proposal (5.1) expected routing metrics to settle after about a quarter to a third of training, as in the Falke et al. testbed, and planned the 25/50/75% checkpoints to track it. This is a result that matched our expectations.

**Seen.** Purity is nearly flat from the first checkpoint, while test loss keeps falling.

| Run | Purity at 25% | 50% | 75% | 100% | Mean test loss at 25% | 100% |
|---|---|---|---|---|---|---|
| A | 0.497 | 0.507 | 0.513 | 0.504 | 3.683 | 2.875 |
| B | 0.364 | 0.361 | 0.363 | 0.362 | 3.694 | 2.889 |
| D | 0.534 | 0.541 | 0.538 | 0.542 | 3.673 | 2.871 |
| F | 0.536 | 0.541 | 0.549 | 0.551 | 3.671 | 2.865 |

The dense baseline's loss goes from 3.762 to 2.965 over the same steps, so the MoE gap to dense is already there at 25% (0.07 to 0.09).

![Figure 2. Routing purity and test loss during training](figures/fig_over_training.png)

*Figure 2. Left: routing purity at 25/50/75/100% of training (dotted: untrained router; dashed: independent-routing floor). Right: mean test loss over the three domains; the dense baseline is the gray line.*

**What it adds.** B is below the untrained level (0.389) from the first checkpoint, so local balancing seems to prevent specialization and not to erase it later. This answers experiment 6a in section 7.

**Caveats.** One seed. We have nothing earlier than 25% of training, so we cannot say how fast routing specializes, only that it is mostly done by then. Earlier checkpoints are in section 7.

### 4.7 The last layer specializes most and layer 5 least

**Seen.** Purity by layer (layers 1 to 6): D 0.50, 0.52, 0.56, 0.55, 0.46, 0.66. F 0.52, 0.54, 0.52, 0.56, 0.44, 0.73. A 0.47, 0.55, 0.54, 0.54, 0.43, 0.50. B stays at 0.35 to 0.37 in every layer. Averaged over the three untrained seeds, purity is 0.37 to 0.40 in every layer, with no clear trend.

![Figure 3. Routing purity per layer](figures/fig_purity_by_layer.png)

*Figure 3. Routing purity in each of the 6 MoE layers. Dotted: untrained router; dashed: independent-routing floor.*

**What it says.** The proposal's H2 expected specialization to increase with depth, and the data show a mixed picture (6.2). Measured from the untrained level, the gain in layer 6 is +0.26 (D) and +0.33 (F), and in layer 5 only +0.07 and +0.05. Specialization does not simply grow with depth. In A, the last layer is where the collapse happened (4.1), and its purity there (0.50) is not the highest.

**Caveats.** One seed per run, and three untrained seeds for the floor. We have not looked at why layer 5 is lowest.

## 5. Challenges encountered

### 5.1 Three bugs caught before the real runs

We tested the pipeline on synthetic data first (each domain gets its own token range, so the right answer is known). That testing found three bugs. We have since re-checked how each one works.

**A crash at the very end of a run lost the checkpoint.** At the end of training, `train.py` generated sample text and only then saved the checkpoint. Our model's vocabulary is padded from 50,257 to 50,304 ids (for GPU speed), and the tokenizer cannot decode the 47 padded ids: decoding one raises a `KeyError`. Sampling can pick them, so a run could finish training and then crash while printing samples, before anything was saved. For an untrained model, a run of three prompts of 80 tokens would hit one with about 20% probability. A trained model will likely put far less probability on those ids, which would make the crash rare and intermittent, the worst kind for a job that has just spent its whole compute budget. The fix saves the checkpoint first and drops ids the tokenizer cannot decode.

**Config values like `1e-3` were read as text.** PyYAML only reads scientific notation as a number if it has a decimal point (`1.0e-3`). `1e-3` comes back as the string `'1e-3'`. Our existing configs happened to use the decimal form (`6.0e-4`), so they were not hit, but a new config or a command-line override written `1e-3` would pass a string where a number is expected. The fix converts strings that look like scientific notation to numbers when the config is loaded.

**The dense baseline had half the compute per token of the MoE models.** The dense config used a feed-forward width of 1024, the same as one expert. But each MoE token goes through two experts, so it uses 2 x 1024 = 2048 hidden units. The dense model was therefore underpowered for the comparison, which would have exaggerated how much MoE helps. The fix sets the dense width to 2048. We did not run the unfixed version, so we cannot say how large the effect would have been.

All three were fixed in one commit on Oct 28 (`1305ab1`), and the NYU Torch runs we report used that commit (confirmed by Achyuthan, and stated in `results/oct28/README.md`).

### 5.2 Getting results and checkpoints shared across the team

When we tried to re-run the expert ablation on Nov 11, we found that the results behind the Oct 28 update were hard to reach for anyone but the person who ran them. The ablation and mid-training results have since been committed to `results/oct28/` (PR #3), which fixes this for the numbers but not for the checkpoints.

- The shared Drive folder `moe-checkpoints` holds one `config.json` for each of dense, A, B, D and F, and no checkpoint files. The `moe-results` folder is empty. The final checkpoints were produced on NYU Torch, so a teammate has to copy them off the cluster. Checkpoints are about 135 MB each and are not in the repo.
- `evaluate.py` needs the `*_train.bin` files even though it only evaluates on test data, because the data loader opens both splits. That is about 114 MB of extra download for anyone reproducing a result.
- The README and `configs/README.md` list five runs, while the repo has seven configs (C and E were added later). The Colab notebook also still describes C and E as "add later".

Why the Drive checkpoint folders only contain `config.json` is not recorded. We think the Colab runs on Oct 25 and 26 started and did not finish, and the real runs moved to the cluster, but we have not confirmed that.

**What we are doing about it.** We added a script (`scripts/run_ablation.sh`) that checks every input exists before starting, so a missing file fails in seconds and not after a long job. We want results JSONs committed to `results/` as soon as they are produced, so the numbers in a report can be traced to files in the repo.

### 5.3 Limits on what we can conclude

- **One seed per run.** The gaps among MoE runs are at most 0.024 in mean loss, which is within plausible seed noise. We report scope-versus-method differences in purity and NMI, which are much larger, but cannot rank the MoE runs on loss.
- **Two metrics whose baselines we had wrong.** We first treated purity of 1/3 as chance. Untrained routers score about 0.39 (4.4), so some of what we called specialization is just token identity. This changed how we read run B. We then did the same for damage concentration, where 1/3 is the minimum and not the noise level (2.2). We also reported an average utilization that hid a partly collapsed layer in run A (4.1). Each of these was caught by checking a number against what it should be under no effect, and each changed a conclusion.

### 5.4 Compute

The notebook was written for Colab (a free T4 GPU, data on Drive). The runs we report were trained on NYU Torch, one A100 each, at 2 to 5 minutes per run, so compute is not what limits us. The proposal budgeted about 250M tokens and 2 to 3 GPU-hours per run. We trained on 61M tokens in about 4 minutes, so the planned grid with seeds is cheap to run, and a run at the proposal's token budget would take about 16 minutes (assumes linear scaling). Why we chose 5,000 steps is not recorded (6.1, row 3).

## 6. Changes made to the original design

The original design is our submitted proposal (`Project_Proposal.md`, Oct 14). Below, "original" means the proposal and "now" means the repo and the Oct 28 runs. The proposal itself had already narrowed our earlier Topic & Problem Framing doc: it made balancing scope the main independent variable, fixed 6 experts with top-2, and replaced the framing doc's hypotheses with H1 to H3 (6.2).

### 6.1 Where what we did differs from the proposal

| # | Original (proposal) | Now | Why, and status |
|---|---|---|---|
| 1 | Auxiliary strength: weak 1e-3 and strong 1e-2 (section 3.6, and the run table in 5.1: B weak local, C strong local, D weak global, E strong global) | B and D ran at 0.01, which is the proposal's strong value. The configs label 0.01 "weak" and 0.1 "strong", so C and E (0.1) are above the proposal's grid. | Our B and D are the proposal's C and E. The proposal's weak runs have not been run (4.3). Whether the factor of 10 was deliberate is not recorded. |
| 2 | Grid A to F plus dense, with 3 seeds for B to F and 2 for A and dense (5.1) | Dense, A, B, D and F, one seed each. C and E were never run. | The proposal puts "full grid with seeds" at the Nov 11 milestone, so this is behind plan. Seeds and the 0.001 runs are section 7. |
| 3 | Training budget about 250M tokens per run, "to be set after a pilot" (3.5) | 5,000 steps, 61M tokens (48 sequences of 256 tokens per step) | Runs take about 4 minutes, so compute did not force this. We have no record of the pilot or of why 61M was chosen. A run at the proposal's budget would take about 16 minutes (assumes linear scaling). |
| 4 | Context length 512 (3.4) | 256 in every config | The reason is not recorded. The effect on parameters is tiny (33.4M total and about 21M active, against the proposal's estimates of about 30M and 15M). |
| 5 | Noise floor from a WikiText-103 control (B, D and F, one seed) and a label-permutation test (3.5, 4.2, 4.7) | Neither is done. We added two floors the proposal did not plan: independent routing (0.334 to 0.337) and an untrained router (0.389). | The untrained floor was a finding (4.4). The proposal's validity rule says specialization only counts once it clearly exceeds the WikiText and permutation baselines, so those two remain open. The permutation needs per-sequence routing counts, which `evaluate.py` does not save (3.4). |
| 6 | Purity reported unweighted and load-weighted (4.3). Damage concentration read as "about 0.33 = diffuse damage" (4.3). | Load-weighted purity was missing from the Oct 28 update and was added on Nov 11. We stopped using run-level concentration as evidence. | Load-weighted purity changed A from 0.504 to 0.478 (4.1). Concentration has 1/3 as its minimum and about 0.6 for noise, so the proposal's reading was wrong (2.2). |
| 7 | Metrics also include a max-load ratio, token-level routing for shared tokens (H(E given token) against H(E given token and domain)), shifted-mix test sets, and a zeroing ablation as a check on rerouting (4.1, 4.3, 4.4) | Not implemented. Only the router-masking (rerouting) ablation exists. | The token-level analysis is what would explain the layer pattern in 4.7 (experiment 8). The rest are lower priority. |
| 8 | Run A "must collapse" as a check that the metrics work (4.7) | A partly collapsed: one layer at utilization 0.59, one dead expert in another layer, and an overall average that looked healthy (0.863) | The check worked, but the average alone hid it (4.1). Utilization is now reported per layer. |
| 9 | Expert-output similarity (CKA) is a stretch goal, and part of the follow-up only if purity is high but ablation damage is diffuse (3.2, section 6 decision point 2) | Not implemented | That condition did not arise: H3 held for A, D and F (6.2). We treat CKA as dropped unless time allows. |
| 10 | Replication arm on multilingual Wikipedia, scope sweep, 12 experts, OLMoE check (stretch, 3.2) | Not started | Stretch goals. The replication arm was also the proposal's first check for a pipeline bug. We have not needed it, because global scope beat local scope as the literature predicts. |

Things the proposal planned that we did as planned: 6 experts with top-2 and no token dropping (3.4), a dense baseline matched to active compute with hidden width 2048 (3.4; our first config used 1024, a bug we fixed, 5.1), checkpoints at 25/50/75/100% (5.1, added by PR #1), CodeParrot as the fallback for The Stack and GSM8K plus OpenWebMath for math (3.5), and one domain per sequence with all domains in every batch (3.5).

### 6.2 What happened to the proposal's hypotheses

| Proposal hypothesis | Where it stands | Evidence |
|---|---|---|
| **H1 (Q1)** Global scope gives substantially higher purity than local scope at similar utilization. Method (D against F) matters much less than scope. Absolute purity is lower than in script-separated domains. | **Supported, one seed, at one strength.** Purity 0.542 (D, global) against 0.362 (B, local) at the same utilization (0.999). D against F moves purity by 0.010. | Runs B, D, F (2.1). Local balancing leaves routing below an untrained router (4.4) and at that level from the first checkpoint (4.6). The strength is the proposal's strong value (4.3), so the proposal's weak setting is untested. We cannot check "lower than script-separated domains" without the replication arm. |
| **H2 (Q2)** Specialization increases with depth. Local balancing costs the most purity in the later layers. | **Mixed.** In D and F the last layer is the most specialized (0.66, 0.73), but layer 5 is the least (0.46, 0.43), so the rise is not steady. The global-minus-local gap (D minus B) is largest in layer 6 (0.30) and smallest in layer 5 (0.10), with layers 3 and 4 at about 0.20. | Section 4.7. One seed. In A the last layer is where the collapse happened (4.1). |
| **H3 (Q3)** Damage concentration correlates with routing purity. Global-scope models show "one domain hurt a lot", and local-scope models "everything hurt a little". | **Supported for the globally balanced runs, and for A. In B the relation disappears.** Within each layer, rho is +0.78 (F), +0.64 (D), +0.69 (A) and +0.07 (B, p = 0.74). Main routed domain equals most-hurt domain for 83% (F, D), 74% (A) and 53% (B), against about 34% by chance. | Section 2.2. One seed, 10 test batches per domain. We rest H3 on the per-expert correlation and the domain match, not on run-level concentration (2.2). |

### 6.3 Where we stand against the proposal's Nov 11 milestone

The proposal's milestone for today is "full grid with seeds, WikiText control, per-layer and ablation analysis, first answers to Q1 to Q3".

- **Done:** per-layer analysis, expert ablation, first answers to Q1 to Q3 (6.2), mid-training evaluation, and load-weighted purity.
- **Not done:** seeds, runs C and E, the WikiText control and the label-permutation test. These are the main gap, and section 7 puts them first, together with the proposal's weak strength.

Most of our changes since Oct 28 came from checking a number against what it should be under no effect, and not from trying another model: the dense bug (5.1), the purity floor (4.4), the hidden collapse in run A (4.1), the strength labels (4.3) and the concentration floor (2.2). Against the proposal's own iteration plan (its section 6): decision point 1 (no specialization above the noise floor) cannot be settled until the WikiText and permutation baselines exist, although A, D and F are well above the untrained floor. Point 2 (purity high but damage diffuse) did not arise. Point 4 (D and F differ) did not arise either, since they are 0.010 apart. Point 6 (early against late layers, using token-level routing) is open and is what would explain 4.7.

## 7. Next experiments

Each experiment below follows from something we found, and each says what result would change our mind. We are not planning new architectures or new balancing methods. The open questions are about whether the results we already have are solid, whether they survive the proposal's own weak auxiliary strength, and the parts of the proposal's plan we have not done: seeds, the WikiText control and the label-permutation test. Experiments 2b, 3, 6a and 7 are done since the Oct 28 update, and their rows say where.

Costs are training time on one A100. They come from the Oct 28 run times (about 4.3 minutes per MoE run, 2.2 for dense). Runs C and E have not been run, so their time is assumed to be like B and D.

### Tier 1: make the existing claims trustworthy

| # | Experiment | Why (finding) | Cost | What would change our mind |
|---|---|---|---|---|
| 1 | **Seeds, as the proposal planned.** 3 seeds for B, D, F (and C, E once run) and 2 for dense and A, with mean and spread in every table and plot. | One seed per run (5.3). The B against D loss pattern (3.2), F against D (H1) and the layer pattern (4.7) rest on small gaps. | About 32 min for the extra seeds of A, B, D, F and dense. The extra seeds of C and E add about 17 min more. | If the B against D purity gap (0.18 on one seed) is not clearly larger than the seed-to-seed spread, the scope result is not established. If the loss gaps between MoE runs fall inside the spread, we drop 3.2. |
| 2 | **Noise floors.** (a) A label-permutation baseline that shuffles whole sequences. (b) A load-weighted purity. (c) The proposal's WikiText-103 control: B, D and F trained on data with no domain structure (WikiText split at random into three pseudo-domains, so purity is defined). | The floors we have are from independent routing (0.334 to 0.337) and untrained weights (0.389, 4.4). Purity ignores load (3.4). | **(b) done:** A 0.504 to 0.478, others unchanged (2.1). **(a)** cannot come from the saved counts, which are already summed over sequences. It needs `evaluate.py` to log counts per sequence and a re-evaluation of the checkpoints, with no retraining and a few minutes of GPU. **(c)** is three runs of about 13 min in total, plus a small data-prep change to split WikiText into pseudo-domains. | If a trained router on pseudo-domains scores purity near 0.5, then purity measures what routers learn about tokens and not domains, and our reading of D and F changes. The load-weighted result (b) lowered A as expected, so the "global balancing costs nothing" claim (4.2) now rests on a gap of 0.06 to 0.07. |
| 3 | **Expert ablation and purity against damage (H3).** | H3 was untested. Purity describes routing, not function (3.4). | **Done** (2.2). | Result: H3 holds for A, D and F and not for B. Remaining doubt is one seed and 10 test batches per domain, so seeds (experiment 1) will also put error bars on rho. |

### Tier 2: questions our findings opened

| # | Experiment | Why (finding) | Cost | What would change our mind |
|---|---|---|---|---|
| 4 | **Why was run A only partly collapsed?** Read the training-log minimum utilization (free). Then train A for four times as many steps (20,000 steps, about 246M tokens, which is the proposal's budget). | 4.1: layer 6 has two experts holding 87% of tokens, and layer 1 lost an expert late in training. | Reading logs: free. Longer run: about 16 min (assumes linear scaling). Per-layer utilization is already done (4.1). | If utilization falls steadily with longer training, 5,000 steps hides collapse, and our conclusion about whether balancing is needed is limited by training length. |
| 5 | **Strength sweep (first priority).** Run B and D at 0.001 (the proposal's weak value), and run C and E (0.1). | 4.3: our "weak" 0.01 is the proposal's strong value, so the scope result is only tested at one strength. 3.1 predicts that a stronger local loss lowers purity and a weaker one raises it. | The two 0.001 runs about 9 min, C and E about 9 min. | If purity under local scope does not move with strength, our explanation in 3.1 is wrong. If local at 0.001 still erases specialization, the effect comes from local scope itself and not from how strong the loss is. If local at 0.001 keeps purity near D's, the headline result depends on a strong penalty. |
| 6 | **Specialization over training.** (a) **Done** for 25, 50 and 75% (4.6). (b) Add checkpoints earlier than 25% (for example 2, 5 and 10%) and rerun A, B, D and F. | Purity is already set at 25%, so the 25/50/75% points cannot show when routing forms. | (a) none. (b) about 17 min (four runs), and the new run must reproduce the Oct 28 numbers first. | Result so far: B is at the untrained level or below from the first checkpoint, so local balancing blocks specialization and does not erase it. (b) would show how early this happens, and whether B ever rises above the untrained level at the start. |
| 7 | **Which layers specialize.** | Per-layer purity is in the result files. | **Done** (4.7). Still missing: seed spread, and the per-layer plot shows only eight runs (Oct 28 note). | Result: scope matters in every layer, and layer 6 gains most (D +0.26, F +0.33 over untrained) and layer 5 least (+0.07, +0.05). Seeds (experiment 1) will show whether the layer pattern is stable. |

### Tier 3: planned in the proposal, not yet done

| # | Experiment | Why (finding) | Cost | What would change our mind |
|---|---|---|---|---|
| 8 | **Token-level routing per layer.** Compare H(expert given token) with H(expert given token and domain) in each layer, for shared tokens such as `=`, digits and `the` (the proposal's token-level metric). | 4.7: the layer pattern (layer 6 high, layer 5 low) is unexplained, and H2 is mixed (6.2). It tests whether late layers route by context and early layers by token identity. | No training. It needs `evaluate.py` to log token ids with routing, and the final checkpoints. | If routing in layer 6 depends on the domain beyond the token, late-layer specialization is about context. If it depends only on the token, the layer pattern is token identity and not domain structure. |
| 9 | **What do specialized experts handle?** List the tokens each expert in D and F receives most often. | 3.5: all analysis so far is counts per domain. | No training. | If top tokens per expert are mostly punctuation or whitespace, "specialization" is mostly surface form. |
| 10 | **Expert-output similarity (CKA).** A stretch goal in the proposal, and a follow-up only if purity is high but ablation damage is diffuse. | That condition did not arise: H3 held for A, D and F (6.2). | A small amount of code. | We treat it as dropped unless purity and ablation disagree in the seed runs (6.1, row 9). |

### Order and dependencies

1. Experiments 2b, 3, 6a and 7 are done from the committed results. Experiment 4's log reading needs only the training logs. Experiment 2a needs the final checkpoints copied off the cluster and a small change to `evaluate.py`.
2. Experiments 1, 2c, 5 and 6b need cluster time. By the estimates above they come to about 80 minutes of A100 time in total (32 + 13 + 18 + 17), not counting the extra seeds of C and E (about 17 min), seeds of the 0.001 runs, or experiment 4's longer run (about 16 min). Experiment 8 needs the final checkpoints and a small change to `evaluate.py`, and no training.
3. The strength sweep (experiment 5) is the one that could change our headline result, so it goes first. If time before the final deadline is short, run the two 0.001 runs (about 9 min) and then the seeds. The proposal's timeline puts the final report on Dec 1.

Proposed owners: Achyuthan takes the 0.001 runs of B and D and the extra seeds on NYU Torch, and Archi takes the WikiText control (2c). Archi has not yet confirmed the WikiText control, and experiments 2a, 4, 6b, 8 and 9 have no owner yet.
