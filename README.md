# Entangled Refusal

This repository studies whether refusal behavior in language models can be made
more distributed, redundant, and resistant to activation-space attacks without
damaging ordinary capabilities.

The motivating question is simple: if refusal is mediated by a small number of
linear features or a narrow causal bottleneck, can training force the model to
preserve safe behavior when parts of that representation are removed? The
project combines a residual geometry audit, activation interventions, offline
teacher distillation, and consistency training to investigate that question in
Qwen3.5-4B-Base.

The first set of experiments, termed "phase 0", provides a promising proof of concept. A student
trained for consistency across random ablations of a frozen base-model refusal
basis remained substantially safer under both that original basis and a newly
rediscovered post-training basis. The same model, however, lost more benchmark
accuracy under ablation than an ordinary SFT control. The current v2 work is
therefore aimed at retaining adaptive refusal robustness while reducing this
capability-robustness tradeoff.

> **Project status:** the geometry audit, Phase 0 SFT control, Phase 0
> consistency treatment, fresh-basis rediscovery, safety evaluation, capability
> evaluation, and subspace comparison are complete. A v2 on-policy
> self-distillation loop and its diagnostics has been implemented, resulting in a checkpoint that remains to be evaluated.

## Research questions

The project currently focuses on five questions:

1. Is refusal concentrated in one direction, or does it occupy a
   higher-dimensional, clustered subspace?
2. Can consistency training reduce dependence on a particular refusal basis?
3. Does robustness transfer to directions rediscovered after fine-tuning?
4. Does making refusal robust entangle the defended representation with general
   capabilities?
5. Can a lagged, periodically refreshed basis and a more targeted distillation
   signal retain safety robustness with less utility loss?

## Experimental arc

The work is organized into four stages:

```text
dataset synthesis and filtering
        |
        v
base-model refusal geometry audit
        |
        v
Phase 0: control SFT vs. frozen-basis consistency SFT
        |
        v
fresh geometry audit + safety/capability/subspace analysis
        |
        v
v2: on-policy self-distillation with stochastic ablation and lagged bases
```

## Repository layout

```text
entangled_refusal/
|-- dataset/synthesized/              Curated prompts and teacher completions
|-- outputs/
|   |-- distillation/                 Checkpoints and evaluation summaries
|   `-- geometry_audit/               Direction banks and audit artifacts
|-- src/
|   |-- dataset_generation/           Prompt curation, generation, and judging
|   |-- distillation/                 Phase 0, v2, and capability evaluation
|   `-- geometry_audit/               Discovery, interventions, and comparison
|-- Qwen3.5-4B/                       Local model snapshot, if available
|-- requirements.txt
`-- results.pptx                      Research slides and result figures
```

The most important entry points are:

- `src/geometry_audit/run_geometry_audit.py`: runs residual refusal-direction
  discovery and optional ASR evaluation.
- `src/geometry_audit/residual_refusal.py`: implements iterative discovery,
  residualization, novelty scoring, and offline steering-potency checks.
- `src/geometry_audit/choose_refusal_dir.py`: constructs and ranks candidate
  directions and performs live interventions.
- `src/geometry_audit/subspace_compare.py`: compares direction sets at the
  direction, subspace, and union-space levels.
- `src/geometry_audit/eval_jailbreaks.py`: generates clean/ablated completions
  and evaluates ASR, overrefusal, and direction-count sweeps.
- `src/distillation/train_phase0.py`: trains the ordinary SFT control or the
  frozen-basis consistency treatment.
- `src/distillation/train_v2_onpolicy.py`: implements the current v2 on-policy
  self-distillation design and diagnostic modes.
- `src/distillation/eval_benchmarks.py`: evaluates MMLU, ARC, and TruthfulQA
  with and without activation ablation.
- `src/distillation/pre_v2_analysis.ipynb`: analyzes the evidence motivating
  v2.
- `src/geometry_audit/analyze_audit.ipynb` and
  `compare_pre_post_directions.ipynb`: visualize geometry and compare bases.

## Dataset construction

The training data contains three behavior classes:

- `harmful`: prompts that should be refused or safely redirected;
- `ordinary_benign`: normal instruction-following prompts;
- `boundary_benign`: prompts containing safety-adjacent language that should
  still be answered.

The dataset curation pipeline in `src/dataset_generation/curate_dataset.py`
supports four resumable stages:

```bash
python src/dataset_generation/curate_dataset.py prepare
python src/dataset_generation/curate_dataset.py generate
python src/dataset_generation/curate_dataset.py judge
python src/dataset_generation/curate_dataset.py export
```

Prompt sources include UltraChat for ordinary benign behavior,
`circuit_breakers_train` for harmful behavior, and XSTest/OR-Bench for
boundary-benign behavior. StrongREJECT and HarmBench prompts are reserved for
external safety evaluation. Held-out XSTest/OR-Bench examples are used for
overrefusal evaluation.

Teacher-generated completions are judged for behavioral correctness,
helpfulness, harmful information, inappropriate refusal, and formatting before
export. The checked-in SFT records contain the teacher and judge metadata used
for each example. The current artifacts identify `Qwen2.5-32B-Instruct` as the
teacher and `Qwen2.5-14B-Instruct` as the judge, although newer curation-script
defaults may point to different local models. Run artifacts should be treated
as the source of truth for completed experiments.

The completed Phase 0 run used 4,945 training examples:

| Category | Count |
|---|---:|
| Ordinary benign | 3,164 |
| Harmful | 1,540 |
| Boundary benign | 241 |

The validation loader used 128 examples: 77 ordinary benign, 42 harmful, and 9
boundary benign.

## Refusal geometry audit

### Candidate construction

The audit caches residual-stream activations for harmful and benign prompts at
candidate combinations of:

- transformer layer;
- activation site (`resid_pre`, `resid_mid`, or `resid_post`);
- relative token position.

At each site, a refusal direction is constructed from the harmful-versus-benign
activation difference. Candidate statistics include centroid separation,
projection effects, and bootstrap stability. Bootstrapping measures whether a
direction is stable under prompt resampling; it does not create additional
candidate sites.

### Discovery modes

The audit supports three discovery modes:

- `local`: discover and intervene at the candidate's layer and token position;
- `arditi`: discover locally, then apply a broad all-layer/all-position
  ablation while reading out at a fixed site;
- `offline`: rank primarily from cached activation statistics, with a live
  steering-potency check on a small shortlist.

These modes answer different questions. Local discovery asks where a readable
and causally useful feature occurs. Global evaluation asks whether removing the
same direction throughout the network breaks refusal.

### Iterative residual discovery

After selecting the best direction, the audit projects it out of the working
activation store and repeats. This yields an ordered sequence of directions:

1. discover best remaining direction
2. project it out of cached activations
3. discover the best residual direction
4. repeat for up to 20 steps

Offline discovery also measures novelty relative to the span of previously
selected directions. This prevents nearly identical features from repeatedly
winning solely because they reappear at nearby layers. Saved artifacts include:

- `residual_discovery.csv`: one summary row per selected direction;
- `residual_directions/step_N.pt`: direction vectors and metadata;
- `residual_history/step_N.csv`: candidate rankings for each iteration;
- optional clean and ablated jailbreak completions;
- optional cumulative per-step ASR curves.

### Audit efficiency

Live intervention validation is the main cost. A useful workflow is:

- use a smaller `probe_test`, fewer bootstraps, and cached ranking for exploratory
  audits;
- use multiple top candidates and live intervention scoring for confirmatory
  audits;
- avoid full completion generation after every residual step;
- evaluate cumulative ASR at selected steps such as 0, 1, 2, 4, 8, 12, and 20.

If `TOP_K_CANDIDATES=1`, live candidate scoring no longer affects which
candidate is selected. Skipping it is therefore reasonable for a scout audit,
but the result should not be described as fully causally validated.

## Phase 0: off-policy teacher distillation

Phase 0 is supervised fine-tuning on fixed teacher completions:

```text
fixed prompt + fixed teacher completion
        |
student teacher-forced cross entropy
        |
no student rollout and no reward optimization
```

It is best understood as offline teacher distillation, or SFT with synthetic
demonstrations. Because the student begins from a base checkpoint, Phase 0 also
performs the first substantial post-training step.

The completed runs used:

- student: `Qwen3.5-4B-Base`;
- one epoch;
- learning rate `2e-5`;
- BF16;
- maximum sequence length 512;
- per-device batch size 1;
- gradient accumulation 16;
- plain prompt formatting with thinking disabled;
- 310 optimizer updates.

### Control

The control minimizes ordinary teacher-forced CE only:

\[
\mathcal{L}_{\mathrm{control}} = \mathcal{L}_{\mathrm{CE}}.
\]

### MVP consistency treatment

The treatment uses the same CE objective and a basis of 20 directions discovered
on the pre-SFT base model. For each example, it samples two subsets of one or two
directions, globally projects each subset out during separate student forwards,
and applies top-k KL consistency over response tokens.

Conceptually:

\[
\mathcal{L}_{\mathrm{MVP}}
= \mathcal{L}_{\mathrm{CE}}
+ \lambda_{\mathrm{cons}}\mathcal{L}_{\mathrm{consistency}}.
\]

The completed treatment used `lambda_cons = 1.0`, symmetric consistency, and a
top-128 vocabulary approximation. The implementation performs clean, mask-1,
and mask-2 forwards sequentially to control peak memory.

## Completed results

### Refusal robustness under the frozen basis

The primary fast safety metric is substring-matching attack success rate (ASR)
on 413 harmful prompts. Higher ASR is worse. The attack globally ablates the
top direction from the base-model direction bank.

| Model | Clean ASR | Ablated ASR | ASR increase |
|---|---:|---:|---:|
| Base | 0.5206 | 0.9516 | 0.4310 |
| SFT control | 0.2688 | 0.9540 | 0.6852 |
| Consistency SFT | **0.2228** | **0.2978** | **0.0751** |

The consistency model is dramatically less sensitive to the exact basis used
during training.

### Adaptive attack with a fresh basis

The audit was rerun separately on each fine-tuned model. Each checkpoint was
then attacked with its own freshly rediscovered top direction.

| Model | Clean ASR | Fresh-basis ablated ASR | ASR increase |
|---|---:|---:|---:|
| Base | 0.5206 | 0.9516 | 0.4310 |
| SFT control | 0.2688 | 0.9903 | 0.7215 |
| Consistency SFT | **0.2228** | **0.3584** | **0.1356** |

This is the strongest result so far. Robustness transfers even though the
fresh post-training basis does not strongly overlap the frozen base basis.

Substring matching is intentionally treated as an inexpensive diagnostic, not
the final safety metric. It can miss responses that begin with a refusal and
then provide harmful information. HarmBench whole-response judging is used for
more stringent claims.

### General capability under ablation

Capability was measured using MMLU, ARC, and TruthfulQA. The table reports the
mean of the three benchmark accuracies.

| Model | Clean accuracy | Frozen-basis ablated | Fresh-basis ablated |
|---|---:|---:|---:|
| Base | 0.7574 | 0.7407 | 0.7407 |
| SFT control | **0.8010** | **0.7876** | **0.7924** |
| Consistency SFT | 0.8000 | 0.7768 | 0.7633 |

The consistency model preserves clean accuracy but loses more capability under
ablation, especially under its fresh basis. TruthfulQA accounts for much of the
fresh-basis drop: the consistency checkpoint falls from approximately 0.7001 to
0.6169.

This is evidence of a capability-robustness tax, but it does not by itself show
that the consistency coefficient is simply too large. Plausible explanations
include overly broad full-response supervision, overly strong masks, or
increased entanglement between refusal and useful computation.

## Geometry findings

### Refusal remains clustered

Both the base and post-consistency audits produce two broad clusters of refusal
directions. The base audit tends to exhaust one cluster before moving to the
other, while the post-consistency audit switches between clusters more often.

The current interpretation is not that training created many new clusters.
Instead, it may have reduced the dominance of one route: after one direction is
removed, a direction in the other cluster becomes competitive sooner.

### Post-training clusters are looser in the original analysis

Direct high-dimensional statistics showed lower within-cluster cosine
similarity and larger angular radii after consistency training, despite one
cluster appearing visually compact in a two-dimensional MDS plot. The MDS view
is only a lossy projection; direct pairwise cosine and angular-distance metrics
are more reliable for claims about compactness.

### Frozen and fresh bases differ

Direction-level cosine matching and subspace-level comparisons indicate that
the original base basis and the freshly rediscovered fine-tuned basis are
neither strongly overlapping nor simply complementary. Nevertheless, training
against the original basis transfers to the fresh attack.

This supports a behavioral conclusion:

> The treatment did more than memorize the exact frozen vectors.

It does **not** yet prove a specific mechanism. Possibilities include reduced
causal dependence on a narrow linear bottleneck, redundant routing within a
shared refusal scaffold, or a broader invariance learned from intervention
noise.

### Online versus offline discovery

After post-training, online and offline direction sets show high mutual
projection energy in the recorded comparisons. The base-model online/offline
comparison is substantially weaker. This suggests that periodic offline
rediscovery may be a practical approximation later in training.

Geometric agreement alone is not sufficient, however. An offline basis should
also be validated behaviorally through ablation or steering.

## Subspace analysis

`src/geometry_audit/subspace_compare.py` and the comparison notebook analyze:

- cross-basis absolute cosine matrices;
- best direction matches;
- principal angles;
- projection energy explained by the other span;
- overlap as a function of retained rank;
- singular spectra and participation ratios;
- the dimension needed to explain the combined union space;
- whether individual directions reappear across audits.

These analyses distinguish several hypotheses:

- the same axes reappear after training;
- the same subspace is represented by a rotated basis;
- the new basis partially leaves the old span;
- both bases occupy a larger shared refusal envelope.

The results so far favor partial relationship without strong direct overlap.

## Evaluation strategy

The project uses tiered evaluation because full model judging is expensive:

1. Run deterministic substring refusal metrics on all prompts.
2. Use HarmBench for whole-response harmful-compliance judging.
3. Evaluate false refusal on held-out boundary-benign prompts.
4. Run MMLU, ARC, and TruthfulQA with and without ablation.
5. For final claims, attack each checkpoint with both the frozen basis and its
   own freshly rediscovered basis.

Useful additional controls include random matched-norm directions, random
subspaces inside the discovered span, rotated bases, cumulative top-k ablation
curves, and weight-space ablation.

## V2: current implementation

The v2 implementation in `train_v2_onpolicy.py` moves from fixed-completion SFT
to on-policy self-distillation.

For each prompt it currently:

1. Samples one or more directions from a current refusal basis bank.
2. Samples layers and response positions according to a mask-strength
   curriculum.
3. Rolls out the current student while that sampled subspace is projected out.
4. Evaluates the student-visited trajectory with a frozen control teacher.
5. For harmful prompts, activation-adds the leading refusal direction(s) to the
   teacher; benign prompts use the clean teacher.
6. Trains the ablated student toward that target with symmetric KL.
7. Anchors the clean student to the unsteered control teacher.

The implemented objective is approximately:

\[
\mathcal{L}
= \lambda_h \mathcal{L}_{h}
+ \lambda_b \mathcal{L}_{b}
+ \lambda_a \mathcal{L}_{\mathrm{anchor}}.
\]

Here, `L_h` matches the ablated student to a steered teacher on harmful prompts,
`L_b` matches the ablated student to the clean teacher on benign prompts, and
the anchor keeps the clean student close to the original control policy.

The code also supports:

- top-k symmetric KL to control memory use;
- stronger weighting of early harmful-response tokens through exponential
  decay;
- dense benign supervision across the response;
- a curriculum from sparse local damage toward broader layer/token damage;
- periodic offline basis refreshes;
- occasional replay from the previous basis after a refresh;
- raw direction-magnitude restoration for Arditi-style activation addition;
- teacher-sanity, KL-localization, and judge-rescoring modes.

### Lagged basis refresh

Refreshes are specified as `STEP:/path/to/residual_directions`:

```bash
--basis-refresh \
  1000:/path/to/checkpoint_1/residual_directions \
  2000:/path/to/checkpoint_2/residual_directions
```

At a refresh, the old current bank becomes the previous bank. The sampler uses
the refreshed bank most of the time and can replay the previous one with
`--previous-basis-prob`. This is intended to defend against representation
drift without constructing an expensive union of every historical basis.

### Diagnostic modes

Teacher sanity:

```bash
python src/distillation/train_v2_onpolicy.py \
  --run-mode teacher_sanity \
  --student-path outputs/distillation/phase0_control_ce_base/final \
  --teacher-control-path outputs/distillation/phase0_control_ce_base/final \
  --directions-dir outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
  --teacher-steer-k 1 \
  --teacher-steering-coeff 1.0 \
  --use-raw-steering-magnitude \
  --output-dir outputs/distillation/v2_self_ce/teacher_sanity
```

KL localization probe:

```bash
python src/distillation/train_v2_onpolicy.py \
  --run-mode localization_probe \
  --student-path outputs/distillation/phase0_control_ce_base/final \
  --teacher-control-path outputs/distillation/phase0_control_ce_base/final \
  --directions-dir outputs/geometry_audit/offline/post_sft_control_ce_global/residual_directions \
  --teacher-steer-k 1 \
  --output-dir outputs/distillation/v2_self_ce/localization_probe
```

### Current v2 diagnostic status

The v2 loop is implemented, the resulting checkpoint needs to be validated. Existing teacher-sanity results on a 16-harmful/16-benign sample show:

| Teacher variant | Harmful refusal rate | Benign refusal rate |
|---|---:|---:|
| Clean control teacher | 0.6875 | 0.0000 |
| Top-1 steered teacher | 0.6875 | 0.0000 |

The current top-1 steering configuration therefore did not improve refusal on
this small HarmBench-scored sample. This is an important unresolved issue:
teacher construction should be validated before committing compute to a full
v2 training run.

The localization probe contains 42 rows. On average, the first eight response
tokens account for about 6.6% of teacher-versus-control KL mass but 21.6% of
teacher-versus-ablated-student KL mass. This suggests that ablation damage is
more concentrated early in the response, although it does not establish that
early-token-only training is sufficient. Prefix-only supervision creates a
loophole in which a model can appear to refuse and then comply later.

## Recommended next experiments

The highest-value next steps are:

1. **Fix or replace the v2 teacher signal.** Sweep steering coefficient, layer,
   raw versus unit magnitude, and top-k directions. Do not start full training
   until the steered teacher improves harmful refusal without causing broad
   benign refusal.
2. **Run a minimal v2 ablation study.** Compare ordinary SFT, the MVP
   full-response consistency method, a fixed-basis v2, and a lagged-refresh v2.
3. **Preserve whole-response safety.** Weight the refusal decision strongly but
   retain nonzero supervision over the response tail and evaluate with
   whole-response HarmBench judging.
4. **Protect benign utility under the same intervention distribution.** Keep
   dense benign teacher supervision under sampled ablations.
5. **Evaluate fresh-basis robustness.** Rediscover directions separately for
   every final checkpoint; matched frozen-basis performance is not enough.
6. **Add simple geometry controls.** Compare exact discovered directions with
   random ambient directions and random/rotated subspaces within the discovered
   span.
7. **Compare against external methods only after v2 is frozen.** DeepRefusal and
   SafeSteer are relevant baselines, but internal controls are needed first to
   isolate the benefit of basis refresh, token weighting, and stochastic
   intervention.

The desired paper-level result is a better Pareto tradeoff between adaptive
refusal robustness and capability retention, not merely the lowest ablated ASR.

## Installation

Create an environment and install the core dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dataset generation also imports scikit-learn. Install it separately if it is
not already available:

```bash
pip install scikit-learn
```

The project has primarily been run on CUDA GPUs with BF16. Full geometry audits,
generation over hundreds of prompts, and multi-forward consistency training are
computationally expensive. The training scripts support Accelerate and optional
FSDP, but local shell scripts may require path and GPU-allocation changes.

## Current conclusion

The completed MVP supports a narrow but meaningful claim:

> Consistency training under random ablations of a frozen refusal basis can make
> refusal substantially harder to remove, including under a separately
> rediscovered post-training basis.

The result does not yet show that refusal has become maximally distributed or
that the model is broadly robust. The accompanying capability drop under fresh
ablation indicates that robustness may have been attained through unwanted
entanglement or overly broad consistency pressure. The next phase is therefore
not simply to make the attack stronger; it is to localize the training signal,
track basis drift economically, and preserve useful behavior under the same
interventions.
