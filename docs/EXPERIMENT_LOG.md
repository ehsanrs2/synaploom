# Experiment Log

This is the append-only experimental memory for SynapLoom.

## Rules

Every result used to make a project decision should record:

- date
- commit SHA
- experiment ID
- hypothesis tested
- dataset / stream definition
- seed(s)
- configuration
- hardware
- command
- baseline(s)
- metrics
- active/total parameters
- active nodes/edges
- measured FLOPs or wall time when claimed
- artifact/checkpoint location
- conclusion
- known caveats

Do not promote a single-seed exploratory result to PROJECT_STATE.

## Result table

| ID | Date | Commit | Hypothesis | Dataset | Seeds | Status | Main result |
|---|---|---|---|---|---:|---|---|
| EXP-H1A-001 | 2026-10-07 | 188b32ab663301e8486657bf8661d40d58514159 | H1a | CIFAR-100 frozen ResNet-18 features, 10x10 CIL | 10 | INVALID_NUMERICAL_INSTABILITY | 39/50 runs developed NaN/Inf; H1a NOT_EVALUATED |
| EXP-H1A-STABILITY-001 | 2026-10-07 | 7d8622fdb47bdb79fce109c64066b854711bafb2 | numerical calibration only | same frozen H1a feature stream | 3 calibration seeds | COMPLETE | lr=0.01 selected: 15/15 stable; lr=0.03 was 1/15 stable |
| EXP-H1A-002 | 2026-10-11 | 7b301224151882d677403e1ea7a91d4b26b1291c | H1a | CIFAR-100 frozen ResNet-18 features, 10x10 CIL | 10 paired seeds (201..210) | COMPLETE_NUMERICALLY_VALID; INCONCLUSIVE | final accuracy +0.069 pp [0.036, 0.103]; late-task accuracy -0.041 pp [-0.171, 0.087]; preregistered overall verdict INCONCLUSIVE |
| EXP-H1A-ORDER-001 | 2026-10-11 | 4f572068892093124ada78023c1d4bba6eb9f331 | class-order robustness for H1a | CIFAR-100 frozen ResNet-18 features, 10x10 CIL, three fixed orders | 10 paired seeds (301..310) shared across orders | COMPLETE_NUMERICALLY_VALID; ORDER_SENSITIVE | all 60 runs valid; pooled final accuracy Δ -0.0160 pp [-0.0457, +0.0170]; pooled late-task accuracy Δ -0.0082 pp [-0.0738, +0.0538]; late-task point-estimate signs vary by order |
| EXP-H1A-EVALBATCH-001 | 2026-10-21 | `ab6b1d847745` | evaluation batch-size sensitivity for H1a metrics | CIFAR-100 frozen ResNet-18 features, primary order O0 | 10 paired seeds (401..410) shared across variants | COMPLETE_NUMERICALLY_VALID; DIRECTION_FLIP_OBSERVED | 20/20 runs, 120/120 summaries, 4,200 intact state sweeps; near-zero late-task effect switches sign at batches 128 and 512; no established benefit |

## Template

### EXP-XXXX — Title

**Date:**  
**Commit:**  
**Hypothesis:**  
**Status:** exploratory / validation / final

**Dataset / stream**

Describe task order, class/domain splits, preprocessing, and data version.

**Configuration**

Record the exact config file or full relevant parameters.

**Hardware**

Record GPU/CPU and software versions when relevant.

**Command**

Record the exact invocation.

**Baselines**

List fair baselines and what is matched: total parameters, active parameters, FLOPs, or wall time.

**Metrics**

Include continual-learning metrics and SynapLoom structural metrics.

**Results**

Provide seed-level values plus aggregate mean/std when the run is decision-relevant.

**Conclusion**

State what the experiment supports or falsifies.

**Caveats**

List confounds and follow-up tests.


### EXP-H1A-001 — Controlled reserve recruitment on frozen CIFAR-100 features

**Date:** 2026-10-07  
**Commit:** `188b32ab663301e8486657bf8661d40d58514159`  
**Hypothesis:** H1a — controlled reserve recruitment  
**Status:** **INVALID_NUMERICAL_INSTABILITY**  
**Scientific conclusion:** **H1a NOT_EVALUATED**

**Protocol**

The preregistered protocol remains unchanged in `docs/M1_3_PROTOCOL.md`.

**Execution integrity**

The execution itself completed mechanically:

- all 50 expected seed x variant JSON files were produced;
- preflight status was `ready`;
- feature bundle SHA-256 was
  `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`;
- class-order SHA-256 was
  `4deb5f1b28e8f27095dbcdce2db355792a33d70b70e6a5080c787a56743189cf`;
- Python 3.11.15;
- PyTorch 2.14.1+cu130;
- Torchvision 0.29.1+cu130;
- CUDA 13.0;
- NVIDIA GeForce RTX 4090.

**Numerical validity**

Post-run inspection found non-finite training/evaluation values in **39 of 50 runs**:

| Variant | Finite runs | Runs with NaN/Inf |
|---|---:|---:|
| progressive_reserve | 2/10 | 8/10 |
| all_recruited | 0/10 | 10/10 |
| fixed_small | 7/10 | 3/10 |
| dense_active_proxy | 1/10 | 9/10 |
| dense_total | 1/10 | 9/10 |

The primary control `all_recruited` therefore had **zero numerically valid seeds**.

The old runner continued after NaN/Inf and generated finite-looking accuracy summaries from invalid states. Those aggregate statistics must not be interpreted as an H1a result.

**Result**

```text
EXP-H1A-001 = INVALID_NUMERICAL_INSTABILITY
H1a scientific conclusion = NOT_EVALUATED
```

Observed aggregate deltas are retained only as historical artifacts; they are not evidence for or against H1a.

**Decision**

Do not tune H1a based on accuracy from this run.

Next:

1. add fail-fast numerical diagnostics;
2. run `EXP-H1A-STABILITY-001` on independent seeds;
3. select a learning rate using numerical validity only;
4. preregister a new scientific run `EXP-H1A-002` if calibration succeeds.

**Caveats**

The instability occurred in dense and routed variants, so EXP-H1A-001 does not isolate the cause to SynapLoom recruitment. The shared optimization protocol is the first variable to calibrate.

---

### EXP-H1A-STABILITY-001 — Shared optimizer numerical calibration

**Date:** 2026-10-07  
**Commit:** `7d8622fdb47bdb79fce109c64066b854711bafb2`  
**Hypothesis:** none; numerical calibration only  
**Status:** COMPLETE

**Protocol**

See `docs/H1A_STABILITY_PROTOCOL.md`.

Frozen calibration:

- seeds: 101, 102, 103;
- variants: all five H1a variants;
- candidate learning rates, descending: 0.03, 0.01, 0.003;
- all other H1a settings unchanged.

**Selection rule**

Select the highest learning rate that completes all:

```text
3 seeds x 5 variants = 15 runs
```

with no detected NaN/Inf.

Accuracy, forgetting, transfer and routing metrics are explicitly ignored for selection.

If no candidate passes, select no learning rate and open a separate stability experiment before adding mechanisms such as gradient clipping.

**Command**

```bash
uv run --locked python experiments/scripts/m1_3_h1a_stability.py \
  --features data/features/cifar100_resnet18_imagenet1k_v1.pt \
  --output runs/m1_3_h1a_stability \
  --device cuda
```

**Results**

- LR 0.03: **1/15 stable**, 14/15 numerical failures.
- LR 0.01: **15/15 stable**, 0/15 failures.
- LR 0.003: not executed because the preregistered stop rule selected the first fully stable candidate.
- selected learning rate: **0.01**
- feature SHA-256: `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`
- execution environment: Python 3.11.15, PyTorch 2.14.1+cu130, CUDA 13.0, RTX 4090
- maximum gradient L2 norm observed among stable LR=0.01 runs: approximately **49.99**
- maximum absolute parameter value observed among stable LR=0.01 runs: approximately **1.01445**

Accuracy, forgetting, transfer and routing metrics from this calibration were **not used** for optimizer selection.

**Conclusion**

`lr=0.01` satisfies the preregistered numerical-validity rule and is the shared optimizer setting for the next fresh scientific H1a test.

H1a remains `NOT_EVALUATED` until EXP-H1A-002.

---

### EXP-H1A-002 — Controlled reserve recruitment scientific rerun

**Date:** 2026-10-11  
**Commit:** `7b301224151882d677403e1ea7a91d4b26b1291c`  
**Hypothesis:** H1a — controlled reserve recruitment  
**Status:** **COMPLETE_NUMERICALLY_VALID; PREREGISTERED VERDICT INCONCLUSIVE**

**Frozen protocol**

- CIFAR-100 frozen ImageNet ResNet-18 features, 50,000 train / 10,000 eval examples, feature dimension 512.
- Feature bundle SHA-256: `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`.
- Fixed class order, 10 experiences x 10 classes, 100-way classifier with unseen logits masked.
- Variants: `progressive_reserve`, `all_recruited`, `fixed_small`, `dense_active_proxy`, `dense_total`.
- 10 paired seeds: **201..210**; 50 total runs.
- Learning rate **0.01**, selected by EXP-H1A-STABILITY-001 using numerical validity only; SGD momentum=0.9, weight decay=5e-4.
- 20 epochs/task, batch size 128, eval batch size 256, N=16, initial recruited=4, top-k=4.
- No replay, no consolidation, q_max=0, message_rounds=0.
- Primary comparison: `progressive_reserve - all_recruited`.
- Co-primary outcomes: final average accuracy and late-task within-task mean accuracy.
- The original preregistered overall rule is unchanged: FAVORABLE only if both co-primary 95% CIs are strictly above zero; UNFAVORABLE only if both are strictly below zero; otherwise INCONCLUSIVE; INVALID on numerical/artifact failure.

**Command**

```bash
uv run --locked python experiments/scripts/m1_3_h1a_002.py \
  --features data/features/cifar100_resnet18_imagenet1k_v1.pt \
  --output runs/m1_3_h1a_002 \
  --device cuda \
  2>&1 | tee runs/m1_3_h1a_002/console.log
```

**Execution and artifact integrity**

- All **50/50** expected run files were produced and reported complete.
- All 50 files contained the expected experiment ID, variant, and seed metadata; no duplicate variant/seed pairs were found.
- No non-finite values were found in the serialized per-run JSON results.
- Feature hash matched the frozen protocol.
- Environment: Python 3.11.15, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, CUDA 13.0, NVIDIA GeForce RTX 4090.
- Commit recorded in the aggregate: `7b301224151882d677403e1ea7a91d4b26b1291c`.
- Full per-run JSON files, `aggregate.json`, and `console.log` remain in the local `runs/m1_3_h1a_002/` artifact directory; `runs/` is git-ignored.

**Per-variant descriptive results**

Accuracy means are percentages; values after ± are standard deviations in percentage points.

| Variant | Final average accuracy (%) | Late-task within-task mean accuracy (%) | Average forgetting (%) |
|---|---:|---:|---:|
| progressive_reserve | 9.524 ± 0.254 | 86.496 ± 0.280 | 88.467 ± 0.227 |
| all_recruited | 9.455 ± 0.271 | 86.537 ± 0.319 | 88.586 ± 0.271 |
| fixed_small | 9.465 ± 0.252 | 86.463 ± 0.308 | 88.547 ± 0.222 |
| dense_active_proxy | 9.392 ± 0.287 | 86.580 ± 0.287 | 88.382 ± 0.358 |
| dense_total | 9.315 ± 0.345 | 86.619 ± 0.238 | 88.310 ± 0.421 |

The high forgetting values occur under the frozen no-replay/no-consolidation protocol and are descriptive outcomes, not one of the two co-primary criteria.

**Preregistered paired comparison**

Differences and confidence intervals below are in percentage points (pp), for `progressive_reserve - all_recruited`.

| Co-primary outcome | Mean paired delta (pp) | Paired-bootstrap 95% CI (pp) | Outcome |
|---|---:|---:|---|
| Final average accuracy | +0.069 | [+0.036, +0.103] | Favorable |
| Late-task within-task mean accuracy | -0.041 | [-0.171, +0.087] | Inconclusive |

**Paired deltas by seed**

All values are percentage points for `progressive_reserve - all_recruited`.

| Seed | Final average accuracy delta (pp) | Late-task within-task mean accuracy delta (pp) |
|---:|---:|---:|
| 201 | +0.100 | +0.025 |
| 202 | +0.070 | -0.090 |
| 203 | +0.010 | -0.090 |
| 204 | +0.090 | -0.285 |
| 205 | +0.170 | -0.1075 |
| 206 | +0.120 | +0.0125 |
| 207 | -0.010 | -0.440 |
| 208 | +0.090 | +0.2425 |
| 209 | +0.000 | +0.025 |
| 210 | +0.050 | +0.2975 |

**Preregistered conclusion**

```text
Execution/artifact validity = PASS
Final-average-accuracy co-primary = FAVORABLE
Late-task within-task-accuracy co-primary = INCONCLUSIVE
EXP-H1A-002 overall verdict = INCONCLUSIVE
H1a benefit = NOT ESTABLISHED
```

The final-average-accuracy advantage is statistically above zero under the preregistered paired-bootstrap interval, but it is only **0.069 percentage points**. The late-task within-task outcome is slightly negative on average and its interval crosses zero. Therefore, the experiment does **not** establish that progressive reserve recruitment improves both final retention and late-task learning.

**Caveats and next action**

- This is one fixed class order and one fixed evaluation batch size (256); routing is batch-context dependent.
- Features are frozen; this is a mechanism-isolation test, not an end-to-end encoder result.
- No replay or consolidation is enabled, so the experiment does not test those remedies for forgetting.
- Do not treat the small favorable final-accuracy result as a broad architectural win.
- Next: preregister a separate sensitivity/robustness study for class order and/or evaluation batch size. Keep this primary result frozen and report any follow-up as a separate experiment.


### EXP-H1A-ORDER-001 — Class-order sensitivity of controlled reserve recruitment

**Date:** 2026-10-11  
**Execution commit:** `4f572068892093124ada78023c1d4bba6eb9f331` (PR #15 merge commit)  
**Protocol:** `docs/H1A_CLASS_ORDER_SENSITIVITY_PROTOCOL.md` (frozen before execution)  
**Hypothesis:** robustness of the H1a treatment effect to class order  
**Status:** **COMPLETE_NUMERICALLY_VALID; registered classification ORDER_SENSITIVE**  
**Parent result:** EXP-H1A-002 remains the frozen primary experiment with verdict **INCONCLUSIVE**.

**Question**

Does the paired effect of `progressive_reserve - all_recruited` remain directionally consistent across multiple fixed CIFAR-100 class orders?

**Frozen setup**

- CIFAR-100 frozen torchvision ResNet-18 `IMAGENET1K_V1` feature bundle, 50,000 training and 10,000 evaluation examples; feature dimension 512.
- Feature bundle SHA-256: `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`.
- Three literal class orders O0/O1/O2, each frozen in the protocol and checked against its compact-JSON SHA-256 fingerprint.
- Fresh paired seeds **301–310**, shared across orders and variants.
- Variants: `progressive_reserve` and `all_recruited` only; exactly `3 orders × 10 seeds × 2 variants = 60` runs.
- Model/optimizer settings: LR=0.01, momentum=0.9, weight decay=0.0005, 20 epochs/task, batch size=128, evaluation batch size=256, feature dimension=512, `d_model=128`, `d_hidden=256`, 16 nodes, 4 initially recruited, top-k=4, q_max=0, and no message passing, replay, or consolidation.

**Command**

```bash
uv run --locked python experiments/scripts/m1_3_h1a_order_sensitivity.py \
  --features data/features/cifar100_resnet18_imagenet1k_v1.pt \
  --output runs/m1_3_h1a_order_sensitivity \
  --device cuda \
  2>&1 | tee runs/m1_3_h1a_order_sensitivity.console.log
```

**Environment and execution integrity**

- Local validation before the real run: **43 tests passed**; dry-run confirmed the frozen order fingerprints, seeds 301–310, two variants, and `expected_runs=60`.
- Environment: Python 3.11.15; PyTorch 2.14.1+cu130; CUDA 13.0; NVIDIA GeForce RTX 4090.
- The aggregate reports `COMPLETE_NUMERICALLY_VALID`; all **60/60** expected run JSONs exist with the exact order/seed/variant matrix and a 60-entry run manifest.
- Independent artifact audit found zero non-finite numeric values in the 60 serialized per-run JSONs and no per-run feature-SHA mismatch.
- The feature SHA matches the frozen protocol; the execution commit matches the PR #15 merge commit.

**Registered analysis**

- Primary co-outcomes: final average accuracy and late-task within-task mean accuracy.
- Per-order paired-bootstrap 95% percentile CIs: 10,000 resamples per order, bootstrap seeds O0=1337, O1=1338, O2=1339.
- Pooled result gives each class order equal weight and uses a seed-cluster bootstrap (10,000 resamples, seed 7331), retaining all order blocks for a sampled seed.
- All deltas are `progressive_reserve - all_recruited` in percentage points (pp).

**Results**

| Class order | Final average accuracy Δ (95% CI), pp | Late-task within-task mean accuracy Δ (95% CI), pp |
|---|---:|---:|
| O0 | -0.0010 [-0.0820, +0.0660] | +0.0363 [-0.0825, +0.1658] |
| O1 | -0.0140 [-0.0470, +0.0230] | -0.0283 [-0.1060, +0.0583] |
| O2 | -0.0330 [-0.1240, +0.0390] | -0.0325 [-0.1460, +0.0728] |
| Equal-order pooled, seed-cluster bootstrap | -0.0160 [-0.0457, +0.0170] | -0.0082 [-0.0738, +0.0538] |

Descriptive secondary outcomes (not used by the registered classifier), in pp:

| Class order | Average forgetting Δ | Backward transfer Δ |
|---|---:|---:|
| O0 | +0.0244 | -0.0244 |
| O1 | -0.0344 | +0.0344 |
| O2 | -0.0056 | +0.0056 |
| Equal-order pooled | -0.0052 | +0.0052 |

**Registered classification and interpretation**

`EXP-H1A-ORDER-001 = ORDER_SENSITIVE`.

For the late-task co-primary, the order-specific mean deltas have mixed signs (O0 positive; O1 and O2 negative), which satisfies the preregistered directional-heterogeneity rule. Both pooled co-primary CIs include zero. The label is not evidence of a statistically significant order-by-treatment interaction and does not show a robust favorable effect.

The outcome **does not** retroactively change the frozen primary result:

```text
EXP-H1A-002 = COMPLETE_NUMERICALLY_VALID; INCONCLUSIVE
H1a benefit = NOT ESTABLISHED
EXP-H1A-ORDER-001 = COMPLETE_NUMERICALLY_VALID; ORDER_SENSITIVE
```

**Caveats and next action**

- This sensitivity study changes class order only; evaluation batch size remains frozen at 256.
- Features are frozen; this remains a mechanism-isolation study, not end-to-end feature learning.
- No replay or consolidation is enabled.
- The classification is a directional sensitivity flag based on point estimates, not a formal interaction-significance test.
- Next: implement and execute the now-preregistered EXP-H1A-EVALBATCH-001 protocol in `docs/H1A_EVAL_BATCH_SENSITIVITY_PROTOCOL.md`. Do not change the primary EXP-H1A-002 verdict.



### EXP-H1A-EVALBATCH-001 — Evaluation batch-size sensitivity of H1a outcome measurement

**Protocol date:** 2026-10-12  
**Status:** **COMPLETE_NUMERICALLY_VALID; DIRECTION_FLIP_OBSERVED** (see 2026-10-21 execution record below)  
**Pre-execution status (2026-10-13):** PR #18 merged, PR #19 pending local validation, study not run  
**Parent result:** EXP-H1A-002 remains the frozen primary experiment with verdict **INCONCLUSIVE**. EXP-H1A-ORDER-001 remains separately recorded as **ORDER_SENSITIVE**.

**Question**

How much do evaluation batch sizes change the two H1a co-primary accuracy metrics and the paired treatment-control contrast when the model weights at each evaluation checkpoint are held fixed?

The complete frozen protocol is in [docs/H1A_EVAL_BATCH_SENSITIVITY_PROTOCOL.md](H1A_EVAL_BATCH_SENSITIVITY_PROTOCOL.md).

**Important artifact limitation**

The available EXP-H1A-002 and EXP-H1A-ORDER-001 result artifacts record metrics and run provenance but do not contain model state checkpoints. Therefore this study will not claim to re-evaluate those historical weights. It uses a new, fresh paired seed block and evaluates all registered batch sizes at each checkpoint of a single training trajectory. No separate training is permitted for each evaluation batch size.

**Frozen design**

- Feature bundle SHA-256: `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`.
- Primary class order O0 / H1A_CLASS_ORDER; compact-JSON order fingerprint: `81d7f0637b8e61477c1ef80b7eef33270aae8d81dfcaffad6e58252fd004b633`.
- Fresh paired seeds: **401–410**; variants: **progressive_reserve** and **all_recruited**.
- Training settings remain LR=0.01, SGD momentum=0.9, weight decay=0.0005, 20 epochs/task, train batch size=128, evaluation after every epoch, N=16, initially recruited=4, top-k=4, q_max=0, no message passing, replay, or consolidation.
- Evaluation batch sizes: **32, 64, 128, 256, 512, 1024**; 256 is the reference condition.
- Expected training trajectories: **20**. Expected per-run batch-size summaries: **120** (20 trajectories × 6 sizes).

**Registered analysis**

For each batch size, report final average accuracy and late-task within-task mean accuracy, each in percentage points for treatment-minus-control. Also report the paired drift from batch size 256. The primary protocol verdict is not reopened, and this sensitivity study cannot upgrade or downgrade EXP-H1A-002.

**Validity**

The runner must evaluate each registered size on the same in-memory model state at each epoch/stage checkpoint, verify that state hashes remain unchanged through the complete evaluation sweep, and invalidate the full study for a missing run, non-finite value, or state-hash mismatch. No partial scientific aggregate may be interpreted as a valid result.

**Historical pre-execution next action (recorded before the 2026-10-21 run)**

PR #18 was merged. The first local validation run collected 54 tests: 53 passed and `test_multi_eval_fails_closed_if_evaluation_mutates_model_state` failed because a plain Tensor's built-in `.trace` method was treated as a SynapLoom routing trace. The fix is in PR #19; the dry-run did pass, but the full suite must be rerun and must pass all 54 tests before merging the hotfix. The scientific run was not started. Only after the hotfix is validated and merged should the 20 registered trajectories be executed. Batch-size sensitivity is a separate diagnostic and does not replace either previous experiment.


#### Execution result and independent artifact audit — 2026-10-21

**Status:** **COMPLETE_NUMERICALLY_VALID; DIRECTION_FLIP_OBSERVED** (registered descriptive classification; not confirmatory evidence of an interaction).
**Execution commit:** `ab6b1d8477451bc2a3d0c12c3f29a488c8357bd4` (merged PR #19 on `main`).
**Local validation before execution:** locked dependencies; 54/54 pytest tests passed (one nonblocking sparse-invariant warning); registered dry-run and M1.1, M1.2 and M1.3 smoke checks passed.
**Data:** frozen CIFAR-100 / ResNet-18 feature bundle SHA-256 `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`.
**Order:** O0 fingerprint `81d7f0637b8e61477c1ef80b7eef33270aae8d81dfcaffad6e58252fd004b633`.
**Hardware/environment:** NVIDIA GeForce RTX 4090; Python 3.11.15; PyTorch 2.14.1+cu130; CUDA 13.0.
**Configuration:** seeds 401–410 paired across `progressive_reserve` and `all_recruited`; 20 epochs/task; 10 tasks x 10 classes; SGD lr 0.01, momentum 0.9, weight decay 0.0005; train batch 128; evaluation sizes 32, 64, 128, 256, 512, 1024; 256 reference; all other settings exactly as frozen in the protocol.

**Executed command (console log kept outside the empty-required artifact directory):**

```bash
PYTHONUNBUFFERED=1 uv run --locked python experiments/scripts/m1_3_h1a_eval_batch_sensitivity.py \
  --features data/features/cifar100_resnet18_imagenet1k_v1.pt \
  --output runs/m1_3_h1a_eval_batch_sensitivity \
  --device cuda \
  2>&1 | tee runs/m1_3_h1a_eval_batch_sensitivity.console.log
```

**Artifact and provenance audit:** 20/20 trajectory JSONs and 120/120 run-size manifest entries matched the exact preregistered matrix. SHA-256 checks for all 20 trajectory file bytes and all 120 canonical run-size summaries matched their manifests. Every trajectory has 210 state-hash sweeps, all with unchanged before/after hashes: 4,200 valid sweeps total (8,400 digest evaluations). No non-finite JSON values were found in the supplied artifact archive. Independent audit of the supplied ZIP returned SHA-256 `1bc545a1a16c2ed6e164881e57a8ed5c78202cbcafd14100f2c2013bcde38720`. Local artifacts: `runs/m1_3_h1a_eval_batch_sensitivity/` (`aggregate.json`, `preflight.json`, and 20 per-trajectory JSONs). These large local artifacts are intentionally not committed.

**Registered paired effects** (`progressive_reserve - all_recruited`, percentage points; 10,000 paired seed-cluster bootstrap resamples, RNG seed 7331):

| Eval batch | Final average accuracy delta (pp; 95% CI) | Late-task within-task mean delta (pp; 95% CI) |
|---:|---:|---:|
| 32 | +0.0240 [-0.0410, +0.0950] | -0.0100 [-0.1925, +0.2133] |
| 64 | +0.0160 [-0.0650, +0.0980] | -0.0058 [-0.1720, +0.2018] |
| 128 | +0.0320 [-0.0490, +0.1180] | +0.0045 [-0.1738, +0.2228] |
| 256 (reference) | +0.0320 [-0.0410, +0.1130] | -0.0015 [-0.1695, +0.2033] |
| 512 | +0.0150 [-0.0640, +0.0960] | +0.0063 [-0.1578, +0.2045] |
| 1024 | +0.0010 [-0.0780, +0.0870] | -0.0030 [-0.1680, +0.1970] |

At the 256 reference, final accuracy means were 9.539% (`progressive_reserve`) and 9.507% (`all_recruited`); late-task within-task accuracy means were 86.849% and 86.8505%, respectively. All displayed treatment-effect 95% intervals cross zero.

**Drift in treatment effect relative to evaluation batch size 256 (pp):** final accuracy: 32 -0.008 [-0.023,+0.009], 64 -0.016 [-0.036,+0.006], 128 ~0 [-0.013,+0.014], 256 0, 512 -0.017 [-0.032,-0.002], 1024 -0.031 [-0.046,-0.016]. Late-task within-task accuracy: 32 -0.0085 [-0.036,+0.016], 64 -0.00425 [-0.0215,+0.012], 128 +0.006 [-0.0095,+0.021], 256 0, 512 +0.00775 [-0.00525,+0.02075], 1024 -0.0015 [-0.0145,+0.01175]. These multiple size comparisons are descriptive, not familywise confirmatory.

**Registered classification:** `DIRECTION_FLIP_OBSERVED` because the late-task within-task point-estimate effect at reference size 256 is negative (-0.0015 pp), but sizes 128 (+0.0045 pp) and 512 (+0.00625 pp) are positive. Final accuracy effect point estimates remain positive at all sizes. This is a very small sign change near zero; it does **not** establish a statistically significant treatment-by-batch-size interaction.

**Forgetting limitation:** at reference 256, average forgetting was 88.552% for progressive reserve and 88.600% for all-recruited. Final-stage mean accuracy for tasks T0–T4 is 0%, while T9 retains about 84.7%; the no-replay/no-consolidation protocol cannot show a solution to catastrophic forgetting.

**Runtime diagnostics (descriptive):** artifact `train_seconds_by_task` sums to 2,860.8 s across 20 trajectories, and `eval_seconds_by_stage` sums to 54.3 s, for 2,915.1 s of recorded time (~48.6 minutes). Note: per-task training timers include within-epoch evaluation and state-hash sweeps; these counters do not isolate GPU training compute. An observed GPU utilization sample ranged 11–36% and the Python process used ~859% CPU, suggesting profiling is warranted, not proving a specific bottleneck.

**Interpretation guardrails:** `EXP-H1A-002 = INCONCLUSIVE` and `EXP-H1A-ORDER-001 = ORDER_SENSITIVE` remain unchanged. This study evaluates a fresh cohort, not the historical model states, because the earlier studies did not save their checkpoints. Any sample-level routing or performance optimization must be preregistered/validated separately and cannot retroactively change these results.

**Next:** keep the study frozen; design independent R&D for prediction dependence on batch composition and separately profile CPU/GPU synchronization costs, with parity/fairness gates before scientific reruns.

## M1.3b D1-A engineering-only — systemd CPU supervisor qualification (2026-12-20)

Execution commit: `f1ef06e71d2067443daf60b23ac24725542f2a07`, merged PR #78. Owner-host report: Python 3.11.15, pytest 9.1.1, uv.lock unchanged. First wrapper invocation rejected incompatible uv 0.13.13 before dispatch. With the existing environment (no install/sync), from the clean pinned checkout, the successful commands were equivalent to:

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/src"
BASE="$HOME/.local/state/synaploom/systemd-cpu-qualification"
STAMP=20261220T053722Z
.venv/bin/python experiments/scripts/m13b_d1a_systemd_cpu_qualification.py \
  --confirm-cpu-only --output-root "$BASE/normal-$STAMP"
SYNAPLOOM_RUN_SYSTEMD_CPU_QUALIFICATION=1 \
  .venv/bin/python -m pytest -v tests/unit/test_m13b_d1a_systemd_cpu_supervisor.py \
  --basetemp "$BASE/pytest-$STAMP"
```

Historical paths above identify retained evidence, not paths to reuse; a new fixture run would require fresh paths and separate need. Normal TIMEOUT_TREE_RELEASE_PASS; 7 passed in 10.12s; archived journal chain and record identities reviewed. Archive SHA-256 `ff606f1fb8b9501ade905c6595d2d3295c8e44f71fdc4377079022592109348e`. See [qualification and evidence review](research/m13b_external_baselines/D1A_SYSTEMD_CPU_SUPERVISOR_QUALIFICATION_V1.md) for precise digests and limits. Engineering CPU-only evidence; no scientific endpoint, no GPU release proof and no empirical cleanup margin. Next is independent custody and pin admission, not science execution.

### D1-A prospective custody decision — 2026-12-20 (no execution)

The owner approved trusted same-host local registration and outcome custody, without mandatory independent human/key custody. See [decision record](research/m13b_external_baselines/D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md). No outcome was generated or inspected; no experiment parameters or prior results changed. Local custody must be implemented and qualified before future execution.

## 2026-12-26 · A03b generated full-width CPU engineering probe

This probe measures the witnessed CPU path and tests the private envelope shape. No scientific trajectories, protected inputs, score release, sampling or GPU time. No systemd, file custody, live release or full occupied-budget qualification in this probe.

Python 3.11.17, torch 2.14.1+cpu, i7-14700K. Use the CI environment procedure, then run the following from the checkout in a shell with GNU time installed. For this host the environment was selected with `UV_PROJECT_ENVIRONMENT`. A synthetic 128 × 512 linear forward, finite check and weight-gradient microbenchmark took median 19.455, 10.860, 6.919 and 10.528 ms for 80 iterations at 1, 2, 4 and 6 threads respectively. Selected four threads for both arms. This does not establish optimal end-to-end throughput.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for arm in progressive_reserve fixed_sparse_mlp
do
  /usr/bin/time -f 'wall=%e max_rss_kib=%M' uv run --no-sync python experiments/scripts/m13b_d1a_generated_cpu.py "$arm" || break
done
```

The generated fixture expands the existing eight features into 64 deterministically scaled blocks, engineering seed 13, O0, full H1a2 dimensions and training schedule. Each fresh process checked 8,000 optimizer hooks, 1,020 evaluation batches, all 255 ordered count events, row identities and the arm-specific mask or recruitment schedule. Both batch chains were `384747b934d4979a6e23478eff05d24c6ec9a85a4b0a856b12e1288d8e0c4406`. The fixed mask matched the reviewed candidate. Observed once each while other CPU tests and dependency downloads were running.

| Arm | In-process seconds | Command wall seconds | Peak RSS KiB |
|---|---:|---:|---:|
| Progressive | 65.1942 | 66.36 | 789160 |
| Fixed | 103.9824 | 105.17 | 820384 |

**Engineering pass only.** No generalization to natural features, speed advantage, GPU timing, deterministic repeats or final supervision. A negative test exposed acceptance of a NaN in the observed stage triangle. The witness now rejects it while leaving undefined future cells alone. Missing post-step hook and reordered evaluation examples also fail closed.

## 2026-12-26 · A03a user-service stop policy

Current host, generated CPU process tree only. The candidate now selects the exercised `TimeoutStopFailureMode=terminate`, `KillSignal=SIGTERM`, `KillMode=control-group`, `FinalKillSignal=SIGKILL`. This permits graceful termination before escalation. The prior candidate `kill` mode can send the final signal immediately on timeout. See [systemd.service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html#TimeoutStartFailureMode=). Reserve the entire stop window plus verified cleanup and commit time. No scientific margin is set.

With `SYNAPLOOM_RUN_SYSTEMD_CPU_QUALIFICATION=1`, the supervisor contract and systemd test modules passed all 15 tests in 10.91 s, including supervisor SIGKILL with a live tree. A separate [manual fixture](../experiments/scripts/m13b_d1a_systemd_cpu_qualification.py) recorded START at 4 ms, running at 90 ms, terminal observation at 4,383 ms and close at 4,392 ms with a 4,000 ms runtime and 300 ms grace. Result TIMEOUT_TREE_RELEASE_PASS. Both process identities disappeared and the cgroup was removed or empty. Close SHA-256 `82115b25d9213d9e5414abf1061a8c96f550824583168124c3ee0c07d4b348eb`. The regression compares candidate properties except arm-specific runtime against the emitted CPU unit. Test the complete real worker unit separately. No GPU release or scientific admission follows.

## 2026-12-26 · A03c RTX 3060 engineering and D4 sensitivity

[Probe, attempt ledger, hardware observations and replay](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Two fresh-process generated trajectories per arm in reversed order, 32,000 total optimizer hooks. Private payloads matched within arm. An initial stop classification failed and the original evidence is retained. Revised forced stop and crash verified both process identities and release. CUDA test modules passed 55/55. Charge 421 s against the 7,200 s engineering ceiling including failed attempt and test time. Zero scientific slots, no protected file. The slower pair projects 18.21 h under illustrative assumptions. At 1.70×, admission fails with 24 unstarted slots. Final D4 and scientific execution remain blocked.

## 2026-12-26 · A02b restricted data admission

[Owner-host recheck](research/m13b_external_baselines/D1A_A02_PIN_HANDOFF_V1.md#owner-workstation-recheck--2026-12-26) on `b252b72` passed against the previously reviewed feature, O0 row and fixed-mask identities. CPU-only restricted admission took 511 ms. This was an input check with zero model calls, zero GPU time and no scientific result. Historical verdicts stand.

## 2026-12-26 · A03 integrated generated service session

[Complete generated timing and stress evidence](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#integrated-generated-journal-session--2026-12-26) at `27f26d7`. Four full-width GPU services on engineering seed 13, progressive then fixed then fixed then progressive. All four passed process release and durable control replay. Repeats and exposure checks matched after closure. The total including verification was 348.580 s. Slowdown sensitivity depends on the selected time envelope. No scientific inference or change to historical results. Cumulative engineering charge 771 seconds.

## 2026-12-27 · D2/D3 internal checks and A03c cost breakdown

[Generated profile](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#generated-component-profile--2026-12-26) completed on 2026-12-26. Fixed post-step observer accounted for about 29% of generated core time. Cumulative engineering usage 1,120 seconds. [Static companion diagnostic and approved-size null cases](research/m13b_external_baselines/D1A_INTERNAL_METHOD_EVIDENCE_V1.md) are pre-outcome checks. Corrected weight-ID lookup after a failed test. The 13-node initialized diagnostic changed predictions in 10 of 24 same-size contrasts at each size. This is neither a trained progressive model nor evidence for H1a. No protected outcome or scientific draw.

## 2026-12-27 · D4 fixed service first after a gap in project use

[Isolated engineering observation and multi-session stress calculation](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#d4-resource-decision-evidence--2026-12-27). Fixed service exit at 58.848 s was the slowest observed for this arm. The host was already booted. Cumulative engineering usage 1,181 seconds. No evidence of scientific benefit or unconditional budget feasibility.

The revised [cleanup wait budget](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#cleanup-wait-correction-and-fault-observations) passed isolated two-process stop and crash observations on `1812645`. Both released. Engineering total 1,195 seconds. D2 internally accepted with grouping and architecture restrictions. D3 remains undecided. No scientific verdict.

## 2026-12-27 · Internal D3 acceptance and independent Phase B engineering

Owner accepted the existing fixed-stake paired mean method with conditional power limitations. D4 remains on hold pending full live qualification. No draw. Synthetic B01/B02 centroid competition example changed one old prediction despite unchanged old prototypes. Grouped sample-routing SGD and checkpoint parity tested on CPU only. No scientific verdict.

### 2026-12-27 · Generated engineering after #101

Three live CPU guard fault cases passed. The detached sleeping child and service group cleared after owner death and deadline expiry. Backup RuntimeMaxSec was 12 s. No GPU allocation. [B01–B03 generated tests](research/B01_STREAM.md) yielded 41 passes and eight CUDA skips. Old-to-new confusion alone missed imposed within-task degradation. No H1a inference.

Generated CPU pair 136c086554a3461491eeb217aa517a05 completed through verification in 170.104 s. The separate [CUDA interruption](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) observed release in about 162 ms after launcher loss. Charged 11 s. No scientific outcomes. With D1A_LIVE_CPU=1 the live guard, local outcomes and generated CUDA control test modules had 72 passes on CPU.

Two opt-in generated fixed_sparse_mlp CUDA boundary tests passed using the d57486c guard. Allocation and optimizer post-hook release observations took 129.7 and 143.1 ms respectively. [Methods and charges](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). No study endpoints were observed.

Review follow-up. Atomic marker publication passed a separate optimizer interruption test, 4.33 s wall, charged 5 s. CPU control and live guard tests passed 25 cases including a shifted reservation, with the opt-in GPU case skipped during CPU testing.

### 2026-12-27 · Guarded generated ABBA and prospective closure reserve

[Engineering ledger](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Session at 210264e verified through 353461 ms. Full command charged 355 s. The historical combined stress envelope remains conservative for these four observations. Reserving final closure in advance changes one prior 170% scenario to stop after 719 slots. Combined 170% stops at 688. No scientific inference.
Local validation of the closure-reserve change passed 83 tests including the generated 720-slot transaction, shifted reservation, exact fit, one-millisecond shortfall and live CPU guard cases.

### 2026-12-27 · D4 one-shot integration

The generated CPU pair at 1a9ccc6 completed through closure at 170932 ms and through accounting at 170948 ms. The guarded-cpu-v1 claim is consumed. Do not repeat. Later changes compacted the service index, bounded the release UUID query, refused missing device fields and rejected orphan evidence. A disposable simulated rehearsal of those changes used the real writer and scheduler with mock services, payload validation and release. It completed 720 slots in 48555 ms and counted 720 starts on recovery. This is bookkeeping under simulation, not training or a production time estimate. Reproduction for changed code only uses D1A_FULL_DISPATCH_CPU=1 with test_full_generated_dispatch_index. No real registry or protected results were used.

291 tests passed and two skipped across D1-A, live CPU guard and B01 before adding the optional rehearsal wrapper. The 17 interruption boundaries include partial session publication and durable receipt/accounting boundaries. No new engineering or scientific GPU seconds. [Finite acceptance review](research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md). D4 HOLD.

### 2026-12-27 · B01 shared-parameter control

[Generated intervention and reproduction](research/B01_INTERFERENCE.md). One CPU thread, no RNG, zero GPU seconds. Sixteen B01 tests passed locally. With new accuracy 2/2 and old-to-new diversion 2/4 under both assignments, the old-only diagnostic was 4/4 with disjoint weights and 0/4 with sharing. Active capacity differs. This is a constructed counterexample, not a result on real continual learning data.

### 2026-12-29 · Interference-aware recruitment

[Generated B01 control](research/B01_RECRUITMENT.md) and [prior art](research/B01_RECRUITMENT_PRIOR_ART.md). Across eight dependent rotations of a designed motif, old within-task accuracy averaged 0.7917 for persistent live and stored scores and 0.6875 for scheduled recruitment at identical 0.75 incoming joint accuracy. Each spent four slots. Five harmful requests remained blocked after exhaustion. Threshold and gradient scaling matter. No population inference, no GPU use, no change to D1-A.

### 2026-12-30 · Shared display monitor and resource decision

[Measured service traces and budget replay](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Monitored generated ABBA completed in 384.36 s command wall. No observed interference, 61 C peak, all four releases verified. Including the prior five-second display check, cumulative charge 1966 engineering seconds, zero science. Full synthetic closure under CPU mock services took 1.363 s. A fresh PyTorch process populated serialization globals, so the isolated worker now uses the same restricted preparation as the admission collector. No protected outcomes, actual draws or confirmatory inference.

### 2026-12-30 · Terminal replay

The 486 generated telemetry rows from 318d090 passed replay against a synthetic terminal envelope in a disposable copy. Original evidence unchanged. This check is not a new signoff for that historical session. Negative fixtures cover missing accounting, shortened log, foreign compute, missing worker coverage, UUID drift, wrong gap, wrong detached hash, overrun and deviation. Local journal, dispatch and supervisor tests passed 124 with one optional rehearsal skipped. The previous full suite on 1611680 passed 1022 with 29 skips and one sparse invariant warning. No scientific data analysis.

## 2026-12-31 · D1-A engineering only

[Generated terminal attempt](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) blocked before GO at f1e9627. Release unverified. Distinct CUDA visibility inventories reproduced. No retry, no scientific outcome or inference. D4 HOLD. Charged 20 additional engineering seconds including diagnostics.

## 2026-12-31 · D1-A generated role-bound pair

[Two generated services and terminal replay](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) passed on aa79d4c. Charged 193 s. At 150 percent stress the updated scenario leaves 3084.280 s. The 170 percent scenario blocks 67 starts. No scientific draws or H1a inference.

## 2026-12-31 · B01 cached interference

[Deterministic development probe](research/B01_CACHED_SIGNAL.md) with eight dependent rotations. Both minimum-score policies ended at .75 old within-head and .0625 old joint accuracy with matched incoming learning. No sampling inference or D1-A outcomes.

## 2026-12-31 · D1-A private admission rehearsal

Generated CPU-only 720-slot transaction verification and private handoff passed with 1.414 s closure through caller observation. The separate full-size telemetry test measured 0.636 s. [Production overhead sensitivity](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) includes restricted feature and identity checks. No scientific result or GPU expenditure.
