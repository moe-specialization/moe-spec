# Do MoE Experts Specialize Under Load Balancing?
Investigation & Iteration Checkpoint, November 11, 2026

Achyuthan Sivasankar, Archi Patel, Ashik M John

Code: github.com/moe-specialization/moe-spec (private; we can add the teaching team)

> DRAFT. Sections 1 and 3 to 7 are written. Section 2 (ablations) is a placeholder. Items marked
> `TODO (team)` need a teammate to confirm before submitting.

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

Chance level for purity is 0.333 (three domains). Purity and NMI are averaged over experts and layers.

Every MoE run has lower mean test loss than the dense baseline: 0.090 (A), 0.076 (B), 0.094 (D) and 0.100 (F) lower. The differences between MoE runs are at most 0.024 and rest on one seed each, so we do not treat the ordering among them as established.

### Pipeline checks run before training

Before the real runs we tested the pipeline on synthetic data where each domain has its own token range. The MoE layer matched a token-by-token reference implementation. A hand-built perfect router scored purity and NMI of 1, a random router scored near chance, and the utilization metric flagged a collapsed router. This testing found three bugs, covered in the Challenges section.

### Configured but not yet run

- **Runs C and E** (strong auxiliary loss, 0.1, local and global scope) have config files in the repo but no results to report. `TODO (team): confirm whether either has been run since Oct 28; if so add its row above.`
- **Mid-training checkpoints** at 25/50/75% of training are saved by every run, but we have not analysed them yet.

---

## 2. Ablations
_To draft. Expert-ablation results are pending the checkpoints._

## 3. Failure and error analysis

Each item says what we saw, what we think explains it, how strong the evidence is, and what we do next.

### 3.1 Local balancing removes the domain information from the router (run B)

**Seen.** Run B (aux loss, local scope) has NMI 0.003 and purity 0.362, close to chance (0.333) and below an untrained router (about 0.39, see 4.4), while using the experts almost perfectly evenly (utilization 0.999). Run D has the same loss and strength but global scope, and reaches NMI 0.151 and purity 0.542.

**Why.** We think this follows from how the local loss meets our data. Every training sequence comes from a single domain (the loader draws each sequence from one domain's file). The local loss is computed per sequence and is smallest when that sequence spreads its tokens evenly over all six experts. So it directly penalizes the router for sending a stories sequence mostly to a few experts, and the router's cheapest way to satisfy it is to use every expert for every domain. The global loss only asks for even use over the whole mixed batch, which leaves room for different domains to prefer different experts.

**Evidence.** The mechanism comes from reading the loss and the loader, and the metrics fit it. We have not tested it directly. A stronger local loss (run C, 0.1) should push purity and NMI lower still, and a weaker one higher.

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

- **Purity ignores load.** In `evaluate.py`, purity is a plain average over experts, and experts that received no tokens are dropped from the average. A rarely used expert counts as much as a busy one, and a dead expert does not lower the score. This matters most for run A (utilization 0.863), where some experts are underused, so its purity of 0.504 may be inflated. We cannot yet say by how much. A load-weighted purity is planned. It only needs the routing counts we already save, so it needs no retraining.
- **Purity is a statement about routing, not function.** A router can send a domain's tokens to an expert without that expert being needed for the domain. The expert ablation (section 2) tests this by measuring how much each domain's loss rises when one expert is switched off.
- **The noise floor is only partly measured.** Untrained routers already score purity of about 0.39 (4.4), so 1/3 is not a usable floor. That figure comes from random weights only. A label-permutation baseline that shuffles whole sequences is planned and may give a different floor.

### 3.5 What we have not looked at

All our analysis is at the level of counts per expert and domain. We have not read which tokens each expert receives, so we cannot yet say what a "specialized" expert is specialized in (for example code punctuation vs. a topic). A token-level look at the top tokens per expert is a cheap next step.

The bugs we caught before training are covered in the Challenges section.

## 4. Unexpected findings

### 4.1 Run A did not collapse

**Expected.** We labelled run A "expected to collapse" in its config and in the MoE code: with no balancing, the router should send most tokens to a few experts.

**Seen.** Utilization is 0.863 (1.0 is perfectly even, 0 is collapse). That is uneven, but nowhere near collapse.

**Caveats.** 0.863 is an average over six layers, so one or two layers could still be collapsed while the others are even. Each run's result file stores utilization per layer, and the training log prints the minimum across layers every 10 steps, but we have not looked at either. `TODO (team): check util_per_layer for run A and the training log.` We also have not tested why. Possible reasons are that training is short (5,000 steps), that top-2 of 6 experts gives the router slack, and that mixing three domains in every batch keeps several experts busy. None of these is checked.

**What it changes.** In this setup balancing was not needed to avoid collapse, so the case for balancing has to rest on something other than collapse.

### 4.2 Global balancing did not cost any specialization

**Expected.** The project question assumes a tension: forcing experts to share work evenly might stop them specializing.

**Seen.** The two global methods have higher purity and NMI than the unbalanced run: A 0.504 and 0.103, D 0.542 and 0.151, F 0.551 and 0.169. Utilization went from 0.863 to 0.999 or better at the same time. The tension only appeared with local scope (run B).

**Caveats.** The A to D gap is 0.04 on one seed. A's purity may also be inflated by the way purity ignores load (3.4). So the safe reading is "no evidence of a cost", not "balancing helps specialization". The floor in 4.4 also changes how large these gaps are.

### 4.3 A loss we called "weak" erased specialization in local scope

**Expected.** Our plan lists 0.01 as the weak auxiliary strength. A weak loss should nudge the router, not remove what it learned.

**Seen.** Run B (0.01, local) has NMI 0.003. By formula, the auxiliary term at perfect balance equals the coefficient per layer, so the total is about 0.06 summed over six layers, roughly 2% of a language-modeling loss near 2.9. It is small in value, yet it was decisive, because the local loss pushes every sequence toward even expert use (3.1). This is also why the 0.01 versus proposal question (10x the proposal, summed over layers) matters: the strength we chose as "weak" may not be weak in effect.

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
- Run B (0.362) is slightly below the untrained level (0.389), and its NMI (0.003) is below the untrained 0.013. So local balancing did not just fail to add specialization, it left the router at or below what random weights give. The Oct 28 update described B as "barely above chance (0.333)", and this is a more accurate statement.
- The comparison between runs (scope matters more than method) is unaffected, since it uses the same metric on every run.

**Caveats.** This floor comes from random initialization and not from a trained model with its domain structure removed. The planned label-permutation baseline (shuffling whole sequences) is still needed, and the two floors may not agree. Three seeds is a small sample, though the spread is tight (0.006). To reproduce: `scripts/make_untrained_ckpts.py`, then `src/evaluate.py` on the output.

### 4.5 Matched our expectations

The loss-free bias method (F) came out about equal to the auxiliary loss at global scope (D): purity 0.551 vs 0.542, NMI 0.169 vs 0.151, mean loss 2.865 vs 2.871. This is consistent with Falke et al. (2026) that method matters less than scope. The gaps are small and rest on one seed.

## 5. Challenges encountered

### 5.1 Three bugs caught before the real runs

We tested the pipeline on synthetic data first (each domain gets its own token range, so the right answer is known). That testing found three bugs. We have since re-checked how each one works.

**A crash at the very end of a run lost the checkpoint.** At the end of training, `train.py` generated sample text and only then saved the checkpoint. Our model's vocabulary is padded from 50,257 to 50,304 ids (for GPU speed), and the tokenizer cannot decode the 47 padded ids: decoding one raises a `KeyError`. Sampling can pick them, so a run could finish training and then crash while printing samples, before anything was saved. For an untrained model, a run of three prompts of 80 tokens would hit one with about 20% probability. A trained model will likely put far less probability on those ids, which would make the crash rare and intermittent, the worst kind for a job that has just spent its whole compute budget. The fix saves the checkpoint first and drops ids the tokenizer cannot decode.

**Config values like `1e-3` were read as text.** PyYAML only reads scientific notation as a number if it has a decimal point (`1.0e-3`). `1e-3` comes back as the string `'1e-3'`. Our existing configs happened to use the decimal form (`6.0e-4`), so they were not hit, but a new config or a command-line override written `1e-3` would pass a string where a number is expected. The fix converts strings that look like scientific notation to numbers when the config is loaded.

**The dense baseline had half the compute per token of the MoE models.** The dense config used a feed-forward width of 1024, the same as one expert. But each MoE token goes through two experts, so it uses 2 x 1024 = 2048 hidden units. The dense model was therefore underpowered for the comparison, which would have exaggerated how much MoE helps. The fix sets the dense width to 2048. We did not run the unfixed version, so we cannot say how large the effect would have been.

All three were fixed in one commit on Oct 28 (`1305ab1`). Our Oct 28 update states they were fixed before training the runs we report. `TODO (team): confirm the cluster runs used this commit.`

### 5.2 Getting results and checkpoints shared across the team

While re-running the expert ablation on Nov 11, we found that the results behind the Oct 28 update are hard to reach for anyone but the person who ran them.

- The shared Drive folder `moe-checkpoints` holds one `config.json` for each of dense, A, B, D and F, and no checkpoint files. The `moe-results` folder is empty. The final checkpoints were produced on NYU Torch, so a teammate has to copy them off the cluster.
- `evaluate.py` needs the `*_train.bin` files even though it only evaluates on test data, because the data loader opens both splits. That is about 114 MB of extra download for anyone reproducing a result.
- The README and `configs/README.md` list five runs, while the repo has seven configs (C and E were added later). The Colab notebook also still describes C and E as "add later".

`TODO (team): confirm why the Drive checkpoint folders only contain config.json. We think the Colab runs on Oct 25 and 26 started and did not finish, and the real runs moved to the cluster, but we have not confirmed that.`

**What we are doing about it.** We added a script (`scripts/run_ablation.sh`) that checks every input exists before starting, so a missing file fails in seconds and not after a long job. We want results JSONs committed to `results/` as soon as they are produced, so the numbers in a report can be traced to files in the repo.

### 5.3 Limits on what we can conclude

- **One seed per run.** The gaps among MoE runs are at most 0.024 in mean loss, which is within plausible seed noise. We report scope-versus-method differences in purity and NMI, which are much larger, but cannot rank the MoE runs on loss.
- **A metric whose floor we had wrong.** We first treated purity of 1/3 as chance. Untrained routers score about 0.39 (4.4), so some of what we called specialization is just token identity. This changed how we read run B, and it is why a sequence-level permutation baseline is on our list.

### 5.4 Compute

The notebook was written for Colab (a free T4 GPU, data on Drive). The runs we report were trained on NYU Torch, one A100 each, at 2 to 5 minutes per run, so compute is not what limits us. The grid with several seeds is cheap to run.

## 6. Changes made to the original design

The original design is "Idea 1" in our Topic & Problem Framing doc. Below, "original" means that doc and "now" means the repo and the Oct 28 update.

### 6.1 Changes, with what triggered each

| # | Original | Now | Triggered by |
|---|---|---|---|
| 1 | The study varies balancing **method**, **strength** and **data variety** (hypotheses 1 to 3). The range of tokens over which balance is measured (**scope**) is something to "hold fixed", because Qiu et al. (2025) show it changes specialization a lot. | **Scope** (local vs global) is the main variable, tested against method. The aim is to reproduce Falke et al. (2026): scope matters more than method. | Literature. The proposal already flagged scope as a hidden variable, and our own results (B vs D) back its importance. `TODO (team): say when and why Falke et al. became the anchor.` |
| 2 | 8 experts, top-2 | 6 experts, top-2 (33.4M parameters, inside the planned 30 to 60M) | The config comment gives the reason: 3 domains x 2 experts per token. `TODO (team): confirm.` |
| 3 | Dense baseline not specified | Dense feed-forward width 2048, so compute per token matches the MoE runs (section 5.1) | A bug found in pre-training tests. The first dense config had half the compute. |
| 4 | Math data: GSM8K **or** MathQA | GSM8K **plus** OpenWebMath | GSM8K has only about 1 to 2M tokens, and each domain needs 20M. `prepare.py` fills the rest from OpenWebMath. |
| 5 | WikiText-103 as a single-domain control | WikiText is prepared as a fourth domain. A control with no real domain structure (WikiText split into pseudo-domains) is planned. | Listed in the next steps of our Oct 28 update: a control with no real domain structure. `TODO (team): confirm the reason.` |
| 6 | Compute: a few GPU-hours per run, 12 to 16 runs | 2 to 5 minutes per run on one A100, 5 runs reported, 2 more configured (C and E) | The model and schedule turned out cheap (5,000 steps, 61M tokens). A multi-seed grid is now realistic. |
| 7 | No intermediate checkpoints | Checkpoints saved at 25, 50 and 75% of training | New question: when does specialization appear. We have not analysed them yet. |
| 8 | Balancing strength a factor, no values given | Weak (0.01) and strong (0.1) auxiliary strengths, C and E configured for strong | Our Oct 28 update says 0.01 is 10x the value in our proposal and is summed over six layers. `TODO (team): cite where the proposal states 0.001; the framing doc does not give a number.` |
| 9 | Specialization measured by mutual information, purity, ablation damage, similarity between expert outputs, load-balance measures and perplexity by domain | Implemented: normalized MI, purity, ablation damage, utilization and per-domain loss. Added: load-weighted purity (planned) and an untrained-router floor (done). **Not implemented: similarity between expert outputs.** | Section 4.4 and 3.4 for the additions. `TODO (team): confirm the output-similarity measure was dropped on purpose.` |
| 10 | Model "written from scratch" | Adapted from nanoGPT, with the MoE layer and balancing rules written by us | Reuse of a tested transformer so our effort goes into the routing code. |

### 6.2 What happened to the original hypotheses

| Original hypothesis | Where it stands | Evidence |
|---|---|---|
| **H1** At equal balance, auxiliary loss gives less specialized experts than the bias method. | **Direction matches, too small to call.** Both global runs are balanced equally (utilization 0.999 and 1.000). Purity is 0.542 (aux) vs 0.551 (bias) and NMI 0.151 vs 0.169. | One seed each. The gap is far smaller than the scope effect. |
| **H2** Balancing is nearly free on one kind of data, and strong balancing hurts routing-to-domain alignment on a mixture. | **Not tested.** Every run so far uses the three-domain mixture. There is no single-domain control run and no config for one. | None yet. |
| **H3** More specialized models show concentrated damage when one expert is removed. | **Not tested yet.** The ablation code is written and checked on random weights, and results wait on the checkpoints (section 2). | None yet. |
| **New: scope matters more than method** (from Falke et al.) | **Supported, one seed.** Same loss and strength, only scope differs: purity 0.362 vs 0.542, NMI 0.003 vs 0.151. | Runs B and D. Local balancing leaves routing at or below an untrained router (4.4). |

### 6.3 What the changes say about how we are working

Most of the changes came from something we checked, not from trying another model: the dense bug (5.1), the purity floor (4.4) and the cost of runs (6.1, row 6). The framing change in row 1 is the largest. It turned a variable we meant to hold fixed into the main result. Two original hypotheses (H2 and H3) are still untested. Section 7 covers them.

## 7. Next experiments

Each experiment below follows from something we found, and each says what result would change our mind. We are not planning new architectures or new balancing methods. The open questions are about whether the results we already have are solid, and about the two original hypotheses (H2 and H3) we have not tested.

Costs are training time on one A100. They come from the Oct 28 run times (about 4.3 minutes per MoE run, 2.2 for dense). Runs C and E have not been run, so their time is assumed to be like B and D.

### Tier 1: make the existing claims trustworthy

| # | Experiment | Why (finding) | Cost | What would change our mind |
|---|---|---|---|---|
| 1 | **Three seeds per configuration.** Add seeds for dense, A, B, D, F and the new C and E, with mean and spread in every table and plot. | One seed per run (5.3). The B vs D loss pattern (3.2) and F vs D (H1) are small gaps. | About 38 min for two extra seeds of the five reported runs, about 56 min if C and E are included. | If the B vs D purity gap (0.18 on one seed) is not clearly larger than the seed-to-seed spread, the scope result is not established. If the loss gaps between MoE runs fall inside the spread, we drop 3.2. |
| 2 | **Noise floors.** (a) A label-permutation baseline that shuffles whole sequences. (b) A load-weighted purity. Both are computed from routing counts we already save. (c) A trained router on data with no domain structure (WikiText split at random into three pseudo-domains). | The only floor we have is from untrained weights (4.4). Purity ignores load (3.4). | (a) and (b) need no GPU. (c) is one run of about 4 min, plus a small data-prep change to split WikiText into pseudo-domains. | If a trained router on pseudo-domains scores purity near 0.5, then purity measures what routers learn about tokens and not domains, and our reading of D and F changes. If load-weighted purity of A falls well below 0.504, the "global balancing costs nothing" claim (4.2) weakens. |
| 3 | **Finish the ablation (H3), and plot purity against ablation damage** for every expert. | H3 is untested (6.2). Purity describes routing, not function (3.4). | The ablation script is ready, so no extra training. | If damage is spread evenly across domains even for high-purity experts, specialization in routing does not mean specialization in function, and H3 fails. |

### Tier 2: questions our findings opened

| # | Experiment | Why (finding) | Cost | What would change our mind |
|---|---|---|---|---|
| 4 | **Why did run A not collapse?** First read per-layer utilization and the training-log minimum (free). Then train A for four times as many steps. | 4.1: utilization 0.863 averaged over layers, not near zero. | Reading logs: free. Longer run: about 16 min (assumes linear scaling). | If utilization falls steadily with longer training, 5,000 steps hides collapse, and our conclusion about whether balancing is needed is limited by training length. |
| 5 | **Strength sweep.** Run C and E (0.1), and add 0.001 (the value in our proposal) for local and global scope. | 3.1 predicts that a stronger local loss lowers purity and a weaker one raises it. 4.3 asks whether 0.01 is really "weak". | C and E about 9 min, the two 0.001 runs about 9 min. | If purity under local scope does not move with strength, our explanation in 3.1 is wrong. If local at 0.001 still erases specialization, the effect comes from local scope itself and not from how strong the loss is. |
| 6 | **Specialization over training.** Evaluate the 25, 50 and 75% checkpoints for A, B, D and F, and plot purity and NMI against step. | Checkpoints were added for this (6.1, row 7). It separates two stories for B: it never learns domain structure, or it learns it and loses it. | No training. It needs the `ckpt_step*.pt` files copied off the cluster and a small change to `plots.py`, which currently skips mid-training results. | If B starts at the untrained level and stays there, local balancing blocks specialization from the start. If B rises and then falls, balancing erases it. |
| 7 | **Which layers specialize.** Plot purity per layer for all runs with the seed spread. | Per-layer purity is already in the result files (the Q2 in our Oct 28 plan). The per-layer plot only shows eight runs (Oct 28 note). | No training. | If the effect of scope is limited to a few layers, we should say so and not report one average. |

### Tier 3: the original hypotheses we have not tested

| # | Experiment | Why (finding) | Cost | What would change our mind |
|---|---|---|---|---|
| 8 | **H2: data variety.** Train A and D on a single domain (WikiText) with the same batch size, and compare the loss cost of balancing there against the three-domain mixture. | H2 is untested (6.2). Our single-domain NMI is undefined, so this uses loss and utilization, not purity. | About 9 min for two runs. | If balancing costs as much on one domain as on the mixture, H2 is false. If it costs nothing on one domain but something on the mixture, H2 holds. |
| 9 | **What do specialized experts handle?** List the tokens each expert in D and F receives most often. | 3.5: all analysis so far is counts per domain. | No training. | If top tokens per expert are mostly punctuation or whitespace, "specialization" is mostly surface form. |
| 10 | **Decide on expert-output similarity.** The proposal lists it and the repo does not implement it (6.1, row 9). Either implement it or state that we dropped it. | A listed measure with no result. | A small amount of code. | n/a |

### Order and dependencies

1. Experiments 2 (a, b), 3, 4 (log reading) and 7 need only results we already have or are about to receive. They can start as soon as the checkpoints are copied off the cluster.
2. Experiments 1, 2c, 5 and 8 need cluster time. By the estimates above they come to about 87 minutes of A100 time in total (56 + 4 + 18 + 9), not counting experiment 4's longer run (about 16 min).
3. Experiment 6 needs the mid-training checkpoints, which are not on Drive. We have to confirm where they are.

`TODO (team): assign an owner to each experiment, and confirm which of 1, 2c, 5 and 8 we can run before the final deadline.`
