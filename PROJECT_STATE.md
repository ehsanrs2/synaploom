# PROJECT_STATE — SynapLoom

> This file is the authoritative project memory. Update it in every PR that changes architecture, experiment status, accepted assumptions, or the next milestone.

**Last updated:** 2026-12-27
**Repository:** ehsanrs2/synaploom  
**Current stage:** M1.3b D1-A preparation. [A01 generated journal](docs/research/m13b_external_baselines/D1A_LOCAL_JOURNAL_V1.md) implemented. A02b original data and mask matched on the owner host. A02a owner history reconciled against the candidate. A01 accepted for generated engineering integration. A03 generated integration and profiling complete. D2 accepted for internal research with grouping limits. D3 accepted internally. D4 held for execution qualification. Final executable pins remain pending. [Generated RTX 3060 measurements](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) are available. Numerical design and trusted same-host custody design approved. Final protocol and scientific GPU execution remain pending. Sample routing is opt-in for inference/diagnostics. Controller-policy identity preflight merged in [PR #28](https://github.com/ehsanrs2/synaploom/pull/28). Default-router replacement, sample training and full resume remain NO-GO.
**Research status:** EXP-H1A-002 = INCONCLUSIVE; EXP-H1A-ORDER-001 = ORDER_SENSITIVE; EXP-H1A-EVALBATCH-001 = COMPLETE_NUMERICALLY_VALID / DIRECTION_FLIP_OBSERVED. The latter is descriptive measurement sensitivity, not proof of a batch-size interaction or benefit of progressive growth. The historical checkpoints were not saved; evaluation used a fresh paired cohort.

**B01 development update, 2026-12-31.** [Cached interference](docs/research/B01_CACHED_SIGNAL.md) changed split choices without improving final old accuracy over live two-batch scoring in a scalar toy. Next separate direction drift from scale under matched exposure. No D1-A change.

## 1. Project objective

Investigate a brain-inspired adaptive neural graph in which pre-existing reserve capacity can be recruited, routed, consolidated, pruned, and associated across modalities during continual learning.

Primary target problems:
- continual learning
- loss of plasticity
- catastrophic forgetting
- multimodal specialization and association
- conditional/sparse computation

## 2. Current architecture baseline

Accepted for v0.1:

- fixed total microcircuit capacity
- microcircuit-level graph nodes, not biological-neuron-level nodes
- node states: DORMANT, PLASTIC, CONSOLIDATED
- recruited structural capacity is separate from runtime executed capacity
- modality-private pathways in later multimodal milestones
- sparse conditional top-k routing
- M1 uses batch-level routing
- structural updates happen on a slower schedule than gradient updates
- backpropagation through executed paths for the first prototype
- growth means recruiting pre-existing dormant capacity
- normal runtime routing scores recruited nodes only
- dormant recruitment is controlled by the structural controller
- logical supergraph is represented with bounded edge slots, not a dense N x N adjacency matrix
- default edge transform is scalar gate + shared relation projection
- automatic calibrated novelty growth remains M2
- cross-modal association requires more than temporal co-occurrence

## 3. Explicit non-claims

We do NOT currently claim:

- SynapLoom is the first dynamic/brain-inspired graph network
- knowledge is proven to be stored as subgraphs
- the architecture is biologically faithful
- sparse routing automatically reduces wall-clock time
- reserve capacity is memory-free
- multimodal private pathways are necessarily superior
- structural growth solves catastrophic forgetting
- local learning is required
- recruited-capacity growth will be sublinear
- graph topology will converge

All are empirical/theoretical questions.

## 4. Foundation architecture corrections

1. Dynamic topology is represented within fixed total model capacity.
2. Removed the extra STABLE node state from the MVP.
3. Rejected per-edge full dense matrices as the default.
4. Rejected raw co-occurrence as sufficient cross-modal association evidence.
5. Rejected a single hand-weighted novelty scalar as the default growth trigger.
6. Separated loss of plasticity from catastrophic forgetting.
7. Deferred dendrites, spiking, neuromodulation, and local predictive learning.
8. Split validation into single-modality structural learning first, multimodal claims later.

## 5. M1 design decisions

1. Separate recruited nodes from executed nodes.
2. Keep executed expert count k bounded even when recruited capacity grows.
3. Use batch-level top-k routing first; per-sample dispatch is deferred.
4. Score only recruited nodes during normal routing.
5. Treat dormant nodes as exchangeable before recruitment in M1.
6. Recruit a deterministic free node and imprint its routing key from triggering context.
7. Materialize topology as O(N q_max) bounded edge slots.
8. Use scalar edge gates plus a shared relation projection by default.
9. Use synchronous bounded message-passing rounds.
10. Mutate structural state only after optimizer.step under no_grad.
11. Implement policy interfaces with scheduled/task-boundary policies before adaptive novelty policies.
12. Apply consolidation with per-node gradient scaling rather than dynamic optimizer groups; node-owned parameters include the microcircuit, routing-key row, and outgoing edge gates. Shared relation projections remain shared/plastic.
13. Use typed Python dataclasses as canonical configuration; YAML may supply run configs.
14. Use a src/ package layout with unit/integration tests.
15. Treat Split CIFAR-100 class-incremental as the current first scientific benchmark candidate after toy/smoke tests.
16. Context-imprinted routing keys preserve the triggering context direction but are norm-calibrated to the median recruited-key norm.
17. `task_boundary=True` means the task ends after the current train step: old capacity is consolidated first, then new capacity may be recruited for the following task.
18. Structural events live in a neutral module so the controller/control plane does not depend on the training package import graph.

## 6. Mathematical/computational position

SynapLoom is currently viewed as a:

- mixed discrete-continuous optimization problem
- non-convex online learner
- hybrid dynamical system with multiple timescales
- dynamic sparse graph under capacity constraints

Target M1 forward cost, excluding encoder/head, is approximately:

O(B A d + B k d h + K B k q d)

for recruited nodes A, executed top-k nodes k, representation width d, microcircuit hidden width h, bounded degree q, and K message rounds.

Total microcircuit parameter memory remains approximately O(N d h); dormant capacity is not memory-free.

See docs/THEORY.md for assumptions and open questions.

## 7. M1.0 implementation status

Implemented:

- typed GraphConfig / ModelConfig
- fixed-capacity GraphState with registered structural buffers
- DORMANT / PLASTIC / CONSOLIDATED state transitions
- trainable routing keys
- batch-level top-k SparseRouter over recruited nodes only
- residual MicroCircuit experts
- bounded q_max edge slots
- scalar edge gates + shared relation projections
- bounded synchronous message passing
- ModelOutput / ForwardTrace
- structural utilization tracking
- consolidation gradient scaling for microcircuits
- total/recruited/executed capacity accounting
- checkpoint/restore for model, optimizer, step, extra metadata, and RNG state
- append-only JSONL structural event logger
- pytest package configuration and GitHub Actions test workflow

Implementation choice recorded for message passing:

- one initial expert pass;
- each message-passing round adds mean incoming messages to the node state;
- the same residual microcircuit is then applied again;
- no explicit message alpha parameter is used in M1.0.

Local validation on 2026-10-05:

- 10 unit tests passed
- PyTorch 2.10.0+cpu
- pytest 9.0.2

The GitHub CI workflow will independently validate the repository branch/PR.

## 8. M1.1 implementation status

Implemented in the current milestone PR:

- StructuralController with observe / propose / apply separation
- deterministic lowest-free-node recruitment
- FixedScheduleRecruitment and TaskBoundaryRecruitment
- NoRecruitment control policy
- context-imprinted routing keys with norm calibration
- bounded ConnectToSelectedTopR edge initialization
- deterministic SeededRandomR edge-init baseline
- NoEdges control policy
- TaskBoundaryTopImportance consolidation
- NoConsolidation control policy
- node-importance EMA from mean |parameter * gradient| over node-owned parameters
- node-owned consolidation for microcircuit parameters, routing keys, and outgoing edge gates
- mutation-safe TrainingEngine
- controller checkpoint/restore state
- controller-integrated structural event logging
- end-to-end controlled-growth integration test
- standalone controlled-growth smoke script executed by CI

Validation on GitHub Actions (Python 3.11, CPU-only PyTorch):

- 17 pytest tests passed
- controlled-growth smoke passed
- smoke structural outcome: recruited nodes 2 -> 5, active edges 0 -> 3, structural version 0 -> 6
- smoke loss values are engineering diagnostics only and are not interpreted as research results

Automatic novelty-driven recruitment remains explicitly outside M1.1.

## 9. M1.2 implementation status

Implemented in the current milestone PR:

- immutable tensor-backed TensorTask / ContinualStream abstraction
- deterministic seeded batch iteration
- deterministic Gaussian class-incremental engineering stream
- optional real SplitMNIST adapter with lazy torchvision dependency
- common evaluation-after-each-task accuracy/loss matrix
- average accuracy, final accuracy, forgetting, backward transfer, diagonal learning accuracy, and late-task learning proxy
- per-stage structural history: recruited nodes, active edges, executed-node mean, routing selection entropy/share/counts
- DenseControlModel through the same continual harness
- routed SynapLoom no-growth control through the same harness
- controlled-growth SynapLoom through the existing TrainingEngine
- JSON result artifacts with resolved continual config and task-stream manifest
- deterministic synthetic continual smoke in CI
- optional real SplitMNIST functional smoke script

Measurement semantics:

- unseen future tasks are NaN in the standard matrix unless explicitly requested;
- task_boundary is emitted only between tasks by default, avoiding unused final recruitment;
- structural snapshots are post-stage/post-boundary state, while routing selection statistics summarize training on that stage;
- late_task_learning_accuracy is an immediate post-learning accuracy proxy, not by itself a loss-of-plasticity claim;
- the M1.2 dense control validates pipeline comparability but is not yet parameter/compute matched;
- because M1 uses batch-level routing, routed predictions are batch-context dependent; evaluation order and eval_batch_size are therefore part of the frozen protocol until sample-level routing is tested.

## 10. M1.3 H1a protocol status

The first scientific test is now split into H1a and H1b.

H1a asks whether controlled progressive reserve availability helps under equal total capacity and equal top-k expert execution. H1b asks whether the model can detect persistent need for recruitment automatically; H1b remains M2.

H1a is frozen as a mechanism-isolation experiment:

- CIFAR-100 frozen ImageNet ResNet-18 features
- 10 experiences x 10 classes
- fixed explicit class order
- 100-way classifier with unseen logits masked
- no replay
- no consolidation
- q_max=0 and message_rounds=0
- N=16, initial recruited=4, top-k=4
- one recruitment after the first optimization step of each new task after task 0
- 20 epochs/task, SGD lr=0.01 (selected by numerical-validity-only calibration), momentum=0.9, weight decay=5e-4
- 10 paired model seeds: 201..210 for EXP-H1A-002
- fixed eval_batch_size=256 because routing is batch-level

Primary causal comparison:

progressive_reserve vs all_recruited

Both use the same total parameter tensors and the same top-k expert execution count.

Additional controls:

- fixed_small
- dense_active_proxy
- dense_total

Outputs include per-seed results, paired bootstrap CIs, full continual matrices, within-task learning curves, structural histories, parameter-budget views, linear-MAC estimates, wall time, peak CUDA memory, commit/environment metadata, and feature-bundle provenance.

See docs/M1_3_PROTOCOL.md.

## 11. EXP-H1A-001 execution status

EXP-H1A-001 was executed on 2026-10-07 at commit `188b32ab663301e8486657bf8661d40d58514159`.

Artifact integrity passed, but numerical validity did not:

- progressive_reserve: 2/10 finite, 8/10 NaN/Inf
- all_recruited: 0/10 finite, 10/10 NaN/Inf
- fixed_small: 7/10 finite, 3/10 NaN/Inf
- dense_active_proxy: 1/10 finite, 9/10 NaN/Inf
- dense_total: 1/10 finite, 9/10 NaN/Inf

Therefore:

```text
EXP-H1A-001 = INVALID_NUMERICAL_INSTABILITY
H1a = NOT_EVALUATED
```

Do not interpret the aggregate accuracy/forgetting deltas from that run.

## 12. EXP-H1A-STABILITY-001 result

Calibration completed at commit `7d8622fdb47bdb79fce109c64066b854711bafb2`.

- lr=0.03: 1/15 stable
- lr=0.01: 15/15 stable
- lr=0.003: not run because the stop rule selected the first fully stable candidate
- selected learning rate: **0.01**

Selection used numerical validity only. Scientific metrics from the calibration were not used.

## 13. EXP-H1A-002 scientific result

EXP-H1A-002 completed on 2026-10-11 at commit `7b301224151882d677403e1ea7a91d4b26b1291c`.

- Execution/artifact validity: PASS — all 50 expected runs completed; the 50 per-run JSON files had the expected variant/seed metadata and no non-finite serialized values.
- Feature bundle SHA-256 matched the frozen artifact: `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`.
- Environment: Python 3.11.15, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GeForce RTX 4090.
- Primary comparison: `progressive_reserve - all_recruited`.
- Final average accuracy delta: +0.069 percentage points; paired-bootstrap 95% CI [+0.036, +0.103] pp.
- Late-task within-task mean accuracy delta: -0.041 percentage points; paired-bootstrap 95% CI [-0.171, +0.087] pp.
- Preregistered overall verdict: **INCONCLUSIVE**. The final-average-accuracy co-primary is favorable, but the late-task co-primary is inconclusive, so the two-outcome rule is not satisfied.

H1a is **not established** by this experiment. Do not relabel the outcome as favorable or change the frozen primary protocol to improve the result after seeing it. The separately preregistered EXP-H1A-ORDER-001 class-order sensitivity study has since completed; it has its own ORDER_SENSITIVE classification and does not change the frozen primary verdict. See section 14 and `docs/EXPERIMENT_LOG.md` for its execution and limitations.

See `docs/EXPERIMENT_LOG.md` for per-variant summaries and paired seed-level deltas.

## 14. EXP-H1A-ORDER-001 — class-order sensitivity result

The frozen protocol is documented in `docs/H1A_CLASS_ORDER_SENSITIVITY_PROTOCOL.md`. The runner and tests were merged in [PR #15](https://github.com/ehsanrs2/synaploom/pull/15); local validation passed (43 tests, plus the registered dry-run).

Execution completed on 2026-10-11 at merge commit `4f572068892093124ada78023c1d4bba6eb9f331`.

- Integrity: **PASS** — all 60 registered order × seed × variant runs are present, with no non-finite numeric values in the per-run JSON files.
- Feature bundle SHA-256 matched the frozen artifact: `c635bebdc5c67b231b4ff97ab09e01572e0cd5bf843a427091e518113a2b8a47`.
- Environment: Python 3.11.15, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GeForce RTX 4090.
- Run matrix: orders O0/O1/O2 × seeds 301–310 × `progressive_reserve`/`all_recruited` = 60 runs.
- Analysis: 10,000 paired-bootstrap resamples per order; the pooled CI uses 10,000 seed-cluster bootstrap resamples and equal order weighting.

All deltas below are `progressive_reserve - all_recruited` in percentage points (pp).

| Class order | Final average accuracy Δ (95% CI), pp | Late-task within-task mean accuracy Δ (95% CI), pp |
|---|---:|---:|
| O0 | -0.0010 [-0.0820, +0.0660] | +0.0363 [-0.0825, +0.1658] |
| O1 | -0.0140 [-0.0470, +0.0230] | -0.0283 [-0.1060, +0.0583] |
| O2 | -0.0330 [-0.1240, +0.0390] | -0.0325 [-0.1460, +0.0728] |
| Equal-order pooled, seed-cluster bootstrap | -0.0160 [-0.0457, +0.0170] | -0.0082 [-0.0738, +0.0538] |

Registered classification: **ORDER_SENSITIVE**. The late-task point estimate is positive for O0 and negative for O1/O2, satisfying the frozen directional-heterogeneity rule. Both pooled co-primary confidence intervals include zero. This classification does **not** establish a statistically significant order-by-treatment interaction or show a robust benefit for progressive reserve recruitment.

Descriptive secondary metric deltas (not used by the registered classifier), also in pp:

| Class order | Average forgetting Δ | Backward transfer Δ |
|---|---:|---:|
| O0 | +0.0244 | -0.0244 |
| O1 | -0.0344 | +0.0344 |
| O2 | -0.0056 | +0.0056 |
| Equal-order pooled | -0.0052 | +0.0052 |

Artifacts were generated under `runs/m1_3_h1a_order_sensitivity/`; the aggregate records the 60-run manifest, environment, feature provenance, per-order paired results, and seed-cluster pooled results.

**Primary-result guardrail:** EXP-H1A-002 remains the frozen primary experiment with verdict **INCONCLUSIVE**. EXP-H1A-ORDER-001 is a separate sensitivity result and cannot retroactively change that verdict.

**Historical next action (superseded 2026-10-21):** the post-merge test suite and registered study have now completed; see Section 15.

## 15. EXP-H1A-EVALBATCH-001 — evaluation batch-size sensitivity result

**Execution:** 2026-10-21 on `main` at `ab6b1d8477451bc2a3d0c12c3f29a488c8357bd4`. PR #19 merged; local tests 54/54 passed and dry-run/smoke checks passed.
**Status:** `COMPLETE_NUMERICALLY_VALID; DIRECTION_FLIP_OBSERVED`.

- Frozen seeds: 401–410 paired across `progressive_reserve` / `all_recruited` and batch sizes 32/64/128/256/512/1024 (reference 256); exact O0 class order and frozen feature SHA.
- Independent artifact audit: 20/20 trajectories; 120/120 run-size summaries; all manifest SHA-256 values verified; 4,200/4,200 unchanged state-hash sweeps; no non-finite JSON values.
- At reference 256: final accuracy treatment delta +0.0320 pp, paired-bootstrap 95% CI [-0.0410,+0.1130]; late-task within-task accuracy delta -0.0015 pp, CI [-0.1695,+0.2033]. Both intervals cross zero.
- Late-task point-estimate sign flips positive at sizes 128 (+0.0045 pp) and 512 (+0.00625 pp); this descriptive label does not establish a statistically significant interaction.
- Average forgetting at reference 256 remains severe: 88.552% for progressive reserve and 88.600% for all recruited under the no-replay/no-consolidation protocol.
- Recorded execution time summed over 20 artifacts: ~2,915.1 s (training timers include checkpoint evaluations). GPU was not fully utilized in a small observed sample; profile before optimizing.
- Historical results remain `EXP-H1A-002 = INCONCLUSIVE` and `EXP-H1A-ORDER-001 = ORDER_SENSITIVE`.

See `docs/EXPERIMENT_LOG.md` for all six effects, confidence intervals, artifact provenance, execution command, and interpretation limits.

**Next action:** open independent, non-result-changing R&D for sample-level/batch-composition-invariant routing and performance profiling, each with explicit parity checks and a separately frozen evaluation contract before any new confirmatory result.
## 16. Open design questions

Still unresolved:

- exact default d, h, N, k, q_max, K
- exact load-balancing loss
- consolidation coefficient and importance EMA hyperparameters
- first fair dynamic-sparse baseline implementation for M1.3
- measure and mitigate batch-composition dependence without revising the historical H1a scientific verdicts; profile CUDA/CPU synchronization and verify parity before any performance change
- exact fairness reporting table
- when to introduce sample-level or hierarchical routing

## 17. Environment and dependency management

Accepted project tooling:

- uv is the official Python package/environment manager.
- `pyproject.toml` declares project, optional and development dependencies.
- `uv.lock` is committed and is the reproducible dependency resolution.
- `.python-version` pins the default development interpreter.
- use `uv sync` / `uv sync --locked` instead of pip-based project installation;
- use `uv run` for tests, smoke scripts and experiments;
- dependency changes should use `uv add` / `uv remove` and update `uv.lock`;
- CI uses `astral-sh/setup-uv`.

## 18. Documentation rule

For every merged milestone PR:

1. Update this file.
2. Update architecture/design docs if a decision changes.
3. Add all experiment commands/results to docs/EXPERIMENT_LOG.md.
4. Update docs/ROADMAP.md checkboxes.
5. State the next action explicitly.

The repository, not chat history, is the source of truth.


## 2026-10-26 — Routing R&D / provenance engineering status

- M0 and M1.0–M1.2 engineering machinery is implemented. EXP-H1A-002 remains **INCONCLUSIVE**, EXP-H1A-ORDER-001 **ORDER_SENSITIVE**, EXP-H1A-EVALBATCH-001 **DIRECTION_FLIP_OBSERVED**. No learning/forgetting improvement claim has been established.
- Investigated batch-composition dependence, built per-sample row-wise correctness reference and grouped sample-expert executor. In a representative CUDA B128/R4/K4 cell, grouped sample forward was approximately **0.737 ms** vs row-wise **42.179 ms**, but legacy batch forward remained faster at **0.401 ms**; numbers are synthetic/representative routing timing, not scientific training benefit.
- Merged research/evidence PR #22, opt-in diagnostic/inference RoutingSession PR #24, read-only routing checkpoint metadata preflight PR #25, trusted SHA-pinned research model-only loader PR #26, and read-only full-envelope shadow-audit PR #27. PR #23 merged into the research branch, then PR #24 moved the three opt-in files into main.
- PR #27 GitHub CPU CI: 144 passed / 26 skipped, three smoke scripts passed. The GPU/CUDA and representative promotion gates are still **unpassed**. 26 skipped tests must never be counted as CUDA evidence.
- The existing StructuralController checkpoint state only stores last_applied_step, **not** the configured recruitment/edge/consolidation policy identity, observation or event logger. Thus successful model/optimizer/controller shadow validation **does not authorize full scientific resume**.
- Current additive draft R&D work: allowlisted, canonical controller-policy identity and read-only pinned-digest comparison, with explicit resume_authorized=False. This is not a production save/load change; its CI must be qualified on its own commit before merge.
- Immediate priorities after controller policy provenance: immutable run/config/feature/source/stream/event-cursor manifest, full checkpoint envelope compatibility and disposable CPU/CUDA resume experiment. M1.3b strong external controls and M2 adaptive growth remain future research, not achievements already claimed.
- Hosted GitHub Actions uses CPU-only PyTorch; hardware-specific CUDA parity and performance gates require separate qualified GPU execution. Continue GitHub-first and manual expensive runs only when a concrete acceptance decision requires them.

## 2026-11-25 — M1.3b D1-A concrete design candidate

- Verified PR #63 merged at main 9e707167fa76bb630efa1c6a2c5fc9fe2ea21bb4; postmerge CI #43809757842 SUCCESS. D1 option A is owner-approved for design only: O0 and progressive_reserve vs in-house fixed_sparse_mlp. Historical H1a results and historical M1.3b 90-slot proposal remain unchanged; no scientific benefit claim.
- Owner agreed to close D3/D4 and prepare an auditable A-scope experiment before interpreting results and prioritizing M2. New decision candidate: docs/research/m13b_external_baselines/D1A_D3_D4_CONCRETE_DESIGN_CANDIDATE_V2.md and matching JSON. Proposed, not approved: 360 independent paired seed draws, fixed-lambda-one bounded-mean IUT test, conditional 80% joint planning objective, 30 occupied GPU-hours, 300/120 s per-arm attempt timeouts, zero retries. Actual seed distribution and runtime remain unmeasured; conditional power can be very poor under severe-tail alternatives. No numeric decision is recorded as approved.
- Next: owner numeric/assumption decision, then qualified fail-closed D2 runner, frozen source/data/mask/seed/evaluation and externally anchored evidence, watchdog/attempt-accounting qualification, final protocol review, and distinct manual science authorization. No seed draws, protected outcomes, training, or GPU performed by this document update.
- Current status: D1_A_DESIGN_APPROVED / D3_D4_CONCRETE_CANDIDATE_PENDING_OWNER / D2_REAL_RUNNER_PENDING / SCIENCE_GPU_NO_GO. This section supersedes earlier next-action descriptions, not earlier scientific findings.

## 2026-11-25 — Owner-approved D1-A numeric design; Runner preparation phase 1

- Verified PR #64 merged at b3de8b22d23a24e8b5f959f25dc2ec9c41562925, exact-head CI #45561722804 SUCCESS. Owner explicitly approved the D3/D4 numerical design (not final protocol or GPU): n=360 paired draws / 720 trajectories; fixed-stake bounded-mean IUT, conditional 80% planning target, 30 occupied GPU-hours, worker timeout 300s/120s, zero retries. D1 A/O0/two-arm remains the scope; historical M1.3b 90-slot proposal and H1a verdicts remain unchanged.
- New design approval JSON and research report: docs/research/m13b_external_baselines/D1A_OWNER_APPROVED_NUMERIC_DESIGN_V1.json and D1A_APPROVED_RUNNER_CONTROL_AND_COUNT_OBSERVER_V1.md.
- Runner phase 1: full-shape synthetic closed-replay guard, exact count-based IUT/lower-bound arithmetic, opt-in actual evaluation count observer and full-event-shape adapter implemented, awaiting hosted CI. The optional evaluator count field and trusted observer do not change legacy run-result serialization or default evaluation policy. Offline budget accounting is NOT a process watchdog or independent scientific provenance. No scientific seeds generated, protected data accessed or GPU used.
- Next: durable START/terminal journal with crash handling and independent pin custody; real monotonic clock/process watchdog qualification on CPU artificial processes; RNG population/mask/source/feature/real sample identity audit and actual optimizer witnesses; sealed output and qualified real Runner; separate final protocol review and explicit manual GPU GO. Actual termination margin is still open (10s in the synthetic fixture is not an approved real setting).
- Status: OWNER_NUMERIC_DESIGN_APPROVED / RUNNER_PREPARATION_PHASE1_AWAITING_CI / SCIENCE_GPU_NO_GO.

## 2026-11-28 — D1-A Runner preparation phase 2: CPU supervisor and durable journal

- Verified PR #65 merged at main 5483ba3c382dc02a8e592242fd4abc6db9695df4, exact-head CI #45565010557 SUCCESS. All approved D1/D3/D4 parameters unchanged; no final protocol or GPU authorization.
- Added Linux-only fixed CPU fixture process supervisor and exclusive fsync journal; actual direct-child timeout/reap path, advisory lock, chained local records, no reopening/repair/retry, conservative unknown-release and unclosed-state blocking. Unit tests for real CPU process lifecycle, supervisor SIGKILL after durable START before spawn, malformed evidence and budget admission await hosted CI. Report: docs/research/m13b_external_baselines/D1A_CPU_SUPERVISOR_JOURNAL_V1.md.
- This two-slot qualification is not the integrated 720-slot scientific runner, a hard GPU wall-clock watchdog, an authenticated witness or proof of resource release. Next: independent review, full registry composition and live-worker-parent-death isolation/independent watchdog, trusted manifest/custody and sealed output; RNG/source/data/mask/sample/optimizer audit. No real seeds, protected outcomes or GPU.
- Status: OWNER_NUMERIC_DESIGN_APPROVED / RUNNER_PHASE2_IMPLEMENTED_AWAITING_CI / SCIENCE_GPU_NO_GO.

## 2026-11-28 — D1-A Runner phase 3: integrated CPU registry and lifecycle

- Verified PR #66 merged at 3b5a3a3c4a90a4330c531c71c09ac9896d91cf8d and exact-head CI #46111964963 SUCCESS. Approved D1/D3/D4 design unchanged.
- Integrated full 720-slot artificial CPU subprocess fixture, durable exclusive linked journal, exact count validation and closure-gated IUT with caller-detached head. Added Linux direct-child parent-death signal and pidfd-observed live-worker crash test; no actual training or scientific result. Qualification tests authored; exact-head hosted CI pending. Report: docs/research/m13b_external_baselines/D1A_INTEGRATED_CPU_RUNNER_V1.md.
- Next prioritize actual source/RNG/seed population/mask/sample/optimizer/evaluator evidence contract and independent custody; real process tree and GPU resource watchdog, sealed result access, final protocol and separate manual GO still unqualified. Do not equate complete synthetic fixture with science readiness.
- Status: OWNER_NUMERIC_DESIGN_APPROVED / RUNNER_PHASE3_INTEGRATED_CPU_IMPLEMENTED_AWAITING_CI / SCIENCE_GPU_NO_GO.

## 2026-11-29 — D1-A Runner phase 4: actual training-path instrumentation

- Verified PR #67 merged at 3954a911a2101fcfd429122e39a8fdf9ea7b6e97; exact-head CI #46115754567 SUCCESS. Owner-approved design unchanged.
- Optional actual batch-evidence observers added to existing iterator, continual trainer and evaluator; default calls unchanged. Generated-only full-shape CPU qualification uses real progressive/fixed-sparse builders with reduced width, 8000 actual optimizer hooks and 255 evaluation calls expected per arm, independent original-row mapping/byte hashes, mask and momentum checks, exact count cross-check. Tests authored, awaiting exact-head CI. Report: docs/research/m13b_external_baselines/D1A_ACTUAL_CPU_TRAINING_PATH_V1.md.
- Partial source/RNG audit: maximum existing epoch seed offset 90082 fits proposed uint32 range. Historical exclusion inventory and deterministic CUDA seed mapping remain pending; no actual seed draw. No protected files or GPU used. Next: final full-width source/mask/data membership pins, trusted safe loading, independent custody, real watchdog/worker admission and separate final freeze/manual GO. No scientific benefit claim.
- Status: OWNER_NUMERIC_DESIGN_APPROVED / RUNNER_PHASE4_ACTUAL_CPU_PATH_IMPLEMENTED_AWAITING_CI / SCIENCE_GPU_NO_GO.

## 2026-11-29 — D1-A Runner phase 5: artifact admission and full-width identity

- Verified PR #68 merged at befd6f3e105c27f73e8b27a2f0750337af2c47b1, exact-head CI #46233807967 SUCCESS. Owner-approved design unchanged.
- Added restricted same-byte snapshot loader, O0 original-row membership/byte manifest, future real bundle gate with fixed historical SHA and mandatory detached row-manifest pin. No protected bundle accessed; real restricted-load compatibility remains unknown (historical TorchVersion metadata may need separately reviewed handling).
- Full-width CPU candidate and mask consistency check across engineering initializations, analytical resource gates, model-only source/runtime identity report and CI artifact retention. Tests authored, exact-head CI pending. See docs/research/m13b_external_baselines/D1A_ARTIFACT_ADMISSION_AND_MODEL_IDENTITY_V1.md.
- Remaining closeout: owner-host seed exclusion/runtime audit, separately authorized trusted protected-artifact admission without training or scores, externally held source/mask/data pins, real worker and independent lifecycle/custody/watchdog composition, overhead/30h feasibility review, final freeze and separate GPU GO. Do not equate synthetic admission or CPU mask construction with science readiness.
- Status: OWNER_NUMERIC_DESIGN_APPROVED / RUNNER_PHASE5_ARTIFACT_ADMISSION_IMPLEMENTED_AWAITING_CI / SCIENCE_GPU_NO_GO.

## 2026-11-29 — D1-A owner-host admission closeout

- PR #69 merged at e30ed8186be53f286f4962feccf9fb01c3951287; exact PR-head CI #46239965269 SUCCESS. Model identity artifact existence confirmed, not independently authenticated.
- Prepared manual CPU-only owner-host admission collector (experiments/scripts/m13b_d1a_owner_host_admission.py). Separate host-only mode records full-width model/mask, exact checkout/source inventory, lock/runtime and proposed seed range without opening data. Separate data-only mode requires explicit operator assertion of owner authorization and fixed artifact SHA; emits only membership digests/counts, no training or scores. CI validation of host-only mode and missing approval rejection pending.
- See docs/research/m13b_external_baselines/D1A_OWNER_HOST_ADMISSION_CLOSEOUT_V1.md. Next concrete dependency is the owner-host report and separately authorized data admission, historical seed exclusion inventory, actual worker composition and independent witness/lifecycle/budget qualification. Prior D4 timing omits new instrumentation. No real GPU or protected bundle access, seed draw or final freeze.
- Status: HOST_COLLECTOR_PREPARED / OWNER_HOST_EVIDENCE_PENDING / SCIENCE_GPU_NO_GO. Approved D1/D3/D4 design unchanged.

### D1-A owner data admission approval and CI correction

- Owner explicitly approved limited inspection of the pinned real feature artifact on the trusted owner host: SHA-256, restricted loading, structural validation and row-order digests only. No model training, performance evaluation, scientific seed draw or GPU execution is authorized. This approval is limited to data admission, not final protocol freeze or science GO.
- PR #70 merged at f935ab24acb34d40a7ef05b7451e3bfa4bbb7467. Both exact-head PR CI #46241375215 and main CI #46241453184 failed. Main validation suite and full-width model identity succeeded; host-only collector rejected a nonclean checkout. Workflow writes the unignored ci-validation.log in repository root, a concrete conflict with the new clean-checkout gate. This correction moves that log and its artifact upload path outside the repository to RUNNER_TEMP, and prints/checks Git status before admission. It does not relax the gate. Exact-head CI for the correction is required before owner-host commands are run.
- No actual feature inspection or host report has been received. Preserve existing evidence and errors; no unsafe serialization fallback. Remaining gates unchanged. SCIENCE_GPU_NO_GO.

### 2026-12-02 — owner-host admission result and narrow historical loader correction

- Owner reported clean checkout 3744d99b49f9e2672b104bf9b664f3c171673c64; PR #71 CI #46242262518 and main CI #46244824058 SUCCESS. Owner host-only collector returned record_sha256 831ee636b71085caca90e2b70c950de3620e1f6eeebd73183d4e6726ff5921ec; full host JSON not yet reviewed. Frozen feature SHA check reported OK. Data admission stopped at weights_only=True with Unsupported global torch.torch_version.TorchVersion, matching the documented historical metadata risk. No successful row manifest yet. Preserve previous host report and failure log.
- Original extractor stores torch.__version__ without str conversion. Narrow compatibility correction applies ONLY after the immutable snapshot matches the hard-coded historical H1A2_FEATURE_SHA256. Inspect static unsupported globals and reject anything except torch.torch_version.TorchVersion; use temporary torch.serialization.safe_globals([TorchVersion]) for that restricted load only, keep weights_only=True and CPU, require empty additional allowlist before and after. Generic snapshot loads unchanged. No unrestricted fallback, no on-disk artifact conversion, no global persistent allowlist. Static inspection is supplemental (not a general sandbox); use dedicated trusted single-purpose process. PyTorch references: https://docs.pytorch.org/docs/stable/notes/serialization and https://github.com/pytorch/pytorch/blob/main/torch/torch_version.py .
- Regression tests use generated snapshots only: generic rejection, pinned compatibility, same tensor/row hashes, additional globals rejected before load, scope restored on error. Exact-head and merged-main CI required before authorized manual rerun. Actual compatibility and external row pin remain pending. No new data access, training, performance evaluation, scientific seed draw or GPU authorization. SCIENCE_GPU_NO_GO.

### 2026-12-02 — reviewed owner-host admission evidence

- Owner supplied admission archive SHA-256 3c5d715a2be0b634c4d82a5347e89884a335e977091fcbc75582404d7fc95f90. Actual archive reviewed: all five file hashes and both canonical JSON record digests matched; source/runtime objects identical. Commit/tree matched GitHub, all 86 Python source path names matched, independently recomputed lockfile and nine key source SHA-256 digests matched. Remaining source-content and installed-runtime attestation not completed.
- Restricted historical feature admission passed on owner host. Candidate row manifest SHA-256 0a8b0193487e71e888cf2853e69af8e205b05036fc20f13eed9be92ba98b62d2; fixed mask candidate 70b5bb98f68267cf95d00b328ae16c6ef5991b0ff1cf51f066153c4a063983ba. Ten task digests, 50k train and 10k eval rows, no additional safe globals after scoped load. Reported zero optimizer/forward calls and no GPU or science seed draw. Raw feature tensors and full row manifest absent from archive; candidate pins not independently regenerated or authenticated.
- See docs/research/m13b_external_baselines/D1A_OWNER_HOST_ADMISSION_EVIDENCE_REVIEW_V1.md. Next: independent custody, historical seed inventory, real worker and process-tree watchdog qualification, measured instrumented overhead and final approval. No protocol change, no GPU authorization, no scientific conclusion. CM0 research remains separate.
- Status: REVIEWED_CANDIDATE_PINS / SCIENCE_GPU_NO_GO.

### 2026-12-05 — witnessed full-width worker composition and seed audit

- PR #74 merged at 75ddb9bf61088c746bf8ce223fad65ae827333fc; exact-head CI #46891453191 SUCCESS. Supplied admission archive and candidate pins rechecked.
- Shared actual witnessed trajectory core extracted from the existing full-geometry reduced-width CPU qualification; optimizer constructed after device transfer, fixed-mask guard precedes optimizer witness, actual 255 integer evaluation count events retained privately for future outcome sealing. Existing fixture remains generated-data CPU only. New full-width worker composes frozen snapshot/row/mask gates with H1a2 and the shared core, but public science dispatch is unconditionally disabled. No actual full-width run or GPU qualification yet.
- Prospective seed population exclusion/rank arithmetic implemented, with 200 variable offsets and fixed-mask reservations; no RNG draw. Owner historical seed inventory, complete exclusion review and external custody remain open. See docs/research/m13b_external_baselines/D1A_WITNESSED_FULLWIDTH_WORKER_AND_SEED_AUDIT_V1.md.
- Exact-head CI pending. Actual supervisor, durable sealed observation custody, runtime/determinism and instrumented cost qualification remain necessary. No change to owner-approved numerical design or Cognitive Memory research scope. SCIENCE_GPU_NO_GO.

### 2026-12-05 — real-slot supervisor contract

- PR #75 merged at e1add1056d6a75939612bf01695b22807f71fab3; corrected exact-head CI #47522565078 SUCCESS. Real supervisor contract binds future supplied 360 paired draws/720 slot identities to a prospective population and detached digest, validates occupied-time admission, ordered terminal records, opaque ciphertext/release commitments and closure. No actual draws, launcher, encryption or GPU release proof. Public science dispatch remains disabled.
- Proposed external systemd/cgroup v2 watchdog and independent custody; startup/stop/cleanup margins require qualification, no default scientific margin. Read-only host capability check in docs/research/m13b_external_baselines/D1A_REAL_SUPERVISOR_CONTRACT_V1.md. Real durable journal transport and independent key/release custody remain open.
- Owner seed-only excerpt reviewed, candidate population 4,293,867,086 after 210 known exclusions; historical completeness not yet attested, no frozen population or draw. Exact-head CI pending. No change to approved design or CM0. SCIENCE_GPU_NO_GO.

### 2026-12-08 — owner-host CPU process-tree watchdog qualification

- Owner-host prerequisites PASS: kernel 6.11.0-29, systemd 255, cgroup v2, active user manager/Linger, systemd-run and CLOCK_BOOTTIME.
- Owner supplied transient user-service test: parent and separately-sessioned child observed in same service cgroup; both ignored SIGTERM; systemd Result=timeout, ExecMainCode=2, ExecMainStatus=9; both process identities disappeared and cgroup was empty or removed. Elapsed 6.486s. CPU-only; no training/GPU/science. Evidence and limitations recorded in docs/research/m13b_external_baselines/D1A_OWNER_HOST_CPU_WATCHDOG_QUALIFICATION_V1.md and PR #76 comment.
- Qualifies only this CPU process-tree termination path. No GPU release, supervisor crash recovery, 30h schedule, durable real journal, independent custody or cleanup-margin qualification. Do not infer cleanup margin from 6.486s.
- Hardened contract: all terminal commits must be within cleanup margin; COMPLETE must end within worker timeout; over-budget closure must be BUDGET_EXHAUSTED. Tests added. Exact-head CI pending. PR #76 still open. SCIENCE_GPU_NO_GO.

### 2026-12-20 — reviewed repository-owned systemd CPU supervisor evidence

- PR #78 merged at f1ef06e71d2067443daf60b23ac24725542f2a07; exact PR CI #48048043323 and main CI #50586246017 SUCCESS. Owner run of the normal CPU fixture returned TIMEOUT_TREE_RELEASE_PASS; 7/7 local pytest tests passed with no skips in 10.12s, including live-worker supervisor SIGKILL.
- Recomputed the actual 31-member owner archive SHA-256 ff606f1fb8b9501ade905c6595d2d3295c8e44f71fdc4377079022592109348e, both complete journal chains and crash START/RUNNING chain. Normal close digests ead0f2c772c7f46e20da57fe67ee7817216ea6750541c81143fc1a497471c639 and e514c580893559328e52be458f9f153e0950637042eee1bc7916c81e0143ef14; crash running digest 6d9a74876a980211926ba356074b3a224c3a8150d0354028c0ccb35e17b441a4. Crash remains unclosed with retry forbidden by the test contract. No independent live-host attestation; raw archive not committed.
- Status: CPU_SYSTEMD_FIXTURE_EVIDENCE_REVIEW_PASS / SCIENCE_GPU_NO_GO. Fixture times 4.385s and 4.365s are not real-worker margins. Details: docs/research/m13b_external_baselines/D1A_SYSTEMD_CPU_SUPERVISOR_QUALIFICATION_V1.md. Next: owner names an independent result custodian, independently anchors candidate source/data/mask and seed exclusion evidence, then qualify encrypted handoff and release policy before real durable supervisor composition. GPU release and occupied-budget engineering qualification remain separate authorization gates. No protocol change, no scientific conclusion.

### 2026-12-20 — owner-approved local outcome custody

- Owner explicitly approved keeping the outcome/attempt registration on the existing trusted owner host, without a separate human custodian. Model: OWNER_TRUSTED_LOCAL_AUDIT (design only). See docs/research/m13b_external_baselines/D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md and JSON. This supersedes the preceding independent-custodian next-action statement, not the CPU evidence review or prior scientific verdicts.
- Private local result artifacts, no supported interim score display, prospective Git protocol commitment, complete attempt retention and closure-gated analysis remain required; no claim of independent custody, protection against the host administrator, cryptographic blinding or anti-rollback. Proposed private root is not created or qualified.
- Next: minimal actual durable real-slot journal/local outcome interface, candidate pin and historical exclusion inventory review, then separately approved engineering GPU release/occupied budget qualification, D2/D3 review and final explicit protocol/GO. Numerical scope unchanged; no seeds, training, data access, GPU or analysis authorized. OWNER_LOCAL_CUSTODY_DESIGN_APPROVED / SCIENCE_GPU_NO_GO.

## 2026-12-25 — Research roadmap and next decision

- [Execution plan](docs/SYNAPLOOM_EXECUTION_PLAN.md) · [Persian guide](docs/ROADMAP_FA.md) · [Evidence review](docs/research/STRUCTURAL_LEARNING_REVIEW.md) · [Future study designs](docs/research/EXPERIMENT_DESIGN_GUIDE.md).
- Begin at A01a using generated fixtures. A02 can reconcile history and proposed pins in parallel without sampling. A03 must resolve the CPU fixture versus candidate service stop-mode difference before relying on termination timing. The local custody decision of 2026-12-20 still governs.
- A04/A05 preserve the current D1-A scope, reviews, approvals and closure rules. B01–D04 are planning proposals, including earlier optional replay research after a separate decision. No protocol, source runtime, authorization or historical verdict changed. No scientific seed, protected data, training or GPU used by this documentation work.
- Status: OWNER_LOCAL_CUSTODY_DESIGN_APPROVED / SCIENCE_GPU_NO_GO.

## 2026-12-26 · A01 engineering and workstation inventory

- Baseline verified locally and remotely at `9026ff9412acfb2b4d2997b96e18b6384ca7ebed` ([#80](https://github.com/ehsanrs2/synaploom/pull/80), [main CI](https://github.com/ehsanrs2/synaploom/actions/runs/51834211874) success). [V1 generated private journal and recovery](docs/research/m13b_external_baselines/D1A_LOCAL_JOURNAL_V1.md) reuses the existing slot, count and fsync contracts. Control replay cannot authorize science. Internal review identified and corrected mutable closure time, missing-lock recreation, process identity reuse and pre-start budget denial. Owner review of A01b remains pending.
- Host snapshot at startup, local 00:08. Ubuntu 24.04.1 x86_64, kernel 6.14.0-37-generic, i7-14700K (20 physical, 28 logical), 62 GiB RAM with 55 GiB available, swap unused. Load averages 0.41/0.74/0.84. RTX 3060, 12,288 MiB VRAM with 566 MiB used, graphics clients only, 8% utilization, 46 °C, driver 575.64.03 reports CUDA capability 12.9. This is a display GPU. Private evidence must be outside the fuseblk checkout (29 GiB free, permissive modes). Home had 105 GiB free. No original feature bundle, experiment archive or prior private state located in checkout or bounded host path inventory. No protected data opened.
- System uv 0.11.30 fails the project constraint. Project-local uv 0.12.24 passes `uv lock --check`. Python 3.11.17. Default sync was stopped because it selects CUDA 13 libraries while [NVIDIA's compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) requires driver 580 or newer for CUDA 13. Use the CI CPU installation procedure for validation. Qualify a separate torch 2.14.1 cu126 build before GPU work. Neither runtime is an approved scientific pin.
- Owner authorized at most two cumulative local GPU-hours for engineering with synthetic or explicitly permitted train-only inputs. A01 used zero GPU-hours and no draws. The separate 30 h scientific ceiling and all previous verdicts stand. Next reconcile A02 inputs without sampling and review generated A01 acceptance. SCIENCE_GPU_NO_GO.
- The five A01 modules in the execution plan passed 80 tests in 36.36 s with torch 2.14.1+cpu, including full 720-slot generated replay, interruption injection and both disabled dispatch paths. No live worker or protected outcome was involved.

## 2026-12-26 · A02 input audit

- [A01 #81](https://github.com/ehsanrs2/synaploom/pull/81) head `a161c06` supplies the generated interface. [Candidate A02 inventory](docs/research/m13b_external_baselines/D1A_SEED_INVENTORY_CANDIDATE_V1.json) proposes reserving two additional numbers, the synthetic composite entropy root and a registry fixture ID. These are conservative numerical reservations. Neither is evidence of a scientific trajectory. With the two mask reserves, 411 excluded bases leave 4,293,866,885 candidates. Owner-host history completeness and reservation policy remain open. Do not draw.
- [A02 pin handoff](docs/research/m13b_external_baselines/D1A_A02_PIN_HANDOFF_V1.md) separates reviewed content, clean runtime checks and the later pre-run record. Verify unfiltered tracked bytes and exact loaded module paths. 34 CPU tests passed across seed inventory, admission and worker gates, including all gap boundaries, shifted rows, label, mask, import and source changes. No protected feature file located or read. No GPU time.
- Next verify the merged executable with the host-only collector. A02 cannot close without original data admission and historical reconciliation. Generated worker fault tests and internal D3 checks can proceed. SCIENCE_GPU_NO_GO.

## 2026-12-26 · Generated worker checks

- [A02 #82](https://github.com/ehsanrs2/synaploom/pull/82) clean detached head `7994bce85976b64f90deb724307ba4eaf5480b9c`, tree `7dc5842bbfa21705390bffdeb9d6b40ef6c6b07d`, CPU host-only record `c69b13db803f035601296172ee300599f97e1417ab01b4dbdb322c4a31a2481b`. Fixed mask reproduced and 41 imported paths checked. Recheck after source changes.
- A03b prerequisite [full-width generated CPU probe](docs/EXPERIMENT_LOG.md#2026-12-26--a03b-generated-full-width-cpu-engineering-probe) passed both arms. A seen-stage NaN could escape tolerance comparison. Fixed and tested, with removed hook and batch permutation faults. No change to training or RNG. A concurrent CPU suite including opt-in systemd tests passed 865 with 26 CUDA skips and one sparse-tensor warning before the new width test. Additional targeted suite passed 55 tests with the slow pair deselected. CPU-only, zero GPU-hours.
- Next resolve the service stop policy and assess instrumented GPU engineering cost. A01 owner review, A02 historical and feature gates and integrated A03 supervisor acceptance remain open. No scientific execution.

## 2026-12-26 · Internal D2 and D3 evidence

- [A03b probe #83](https://github.com/ehsanrs2/synaploom/pull/83) at `81bfd22`. [D2 internal review](docs/research/m13b_external_baselines/D1A_D2_INTERNAL_RESOURCE_REVIEW_V1.md) supports the allocated-parameter comparison only. Dense masked kernels, different head initialization and controller state matter. Three full mask hashes per update warrant actual CUDA timing. [D3 internal review](docs/research/m13b_external_baselines/D1A_D3_INTERNAL_ARITHMETIC_REVIEW_V1.md) reproduced exact boundaries and planning scenarios. The unconditional size bound cannot justify survivor analysis or retries.
- 73 tests passed across D2 resources, stagewise budget, D3 boundaries, conditional planning and runner control. Internal AI evidence only. Neither signoff nor protocol freeze. No draws, protected outcomes or GPU usage. Continue engineering supervision, deterministic mapping and resource measurement before D4.

## 2026-12-26 · A01 and A02 integration, A03a stop policy

- A01a generated V1 accepted after internal review and [#81](https://github.com/ehsanrs2/synaploom/pull/81) [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51845867922) success, merged `ac31937`. The following push superseded that main CI. A01b owner review and integrated crash/release acceptance remain open.
- [#82](https://github.com/ehsanrs2/synaploom/pull/82) [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51845977360) success, merged main `3cf9aa3604ad2ecfe27963d26af19014d1396654` verified against the reviewed tree. [Internal checks #84](https://github.com/ehsanrs2/synaploom/pull/84) do not close scientific review.
- Adopt the CPU fixture's graceful stop then escalation in the candidate. [Host evidence](docs/EXPERIMENT_LOG.md#2026-12-26--a03a-user-service-stop-policy) covers timeout and supervisor loss. No GPU time used. Next measure generated GPU execution, observe release independently and keep all unresolved admission gates closed.

## 2026-12-26 · A03c generated GPU probe

- [#83](https://github.com/ehsanrs2/synaploom/pull/83), [#84](https://github.com/ehsanrs2/synaploom/pull/84) and [#85](https://github.com/ehsanrs2/synaploom/pull/85) passed PR CI and merged. Last verified main `6d9a7ff2b3b5b0217268841fd4b3ff0185a51c63`. [Generated device procedure](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Python 3.11.17, torch 2.14.1+cu126, CUDA 12.6, driver 575.64.03. CPU-only tests of service policy, control allowlist and dispatch gates passed 16/16.
- Allocation passed. The first forced stop recorded verified release but failed the original success-only exit check. Preserved the blocked attempt. A new exact manager check distinguished the expected stop timeout after parent SIGTERM from a worker failure. Revised stop and induced crash passed with both GPU processes observed and released. Four initial command wall times total 28 seconds. Account for later service attempts before any further launch. No scientific execution.

## 2026-12-26 · A03c measured, D4 preliminary

- [#86](https://github.com/ehsanrs2/synaploom/pull/86) source `cbfe8de`. [Engineering evidence](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) includes all attempts, failures, release and repeated full-width generated payload checks. Four training services and six other GPU commands charged **421 / 7,200 seconds**. At most 6,779 seconds remain. No scientific budget used. Do not repeat completed probes without a new question.
- 55 tests passed on the CUDA host across the five modules with CPU skips. Five CPU schedule tests passed. The 18.21 h baseline replay and 27.31 h at 1.50× are conditional. Reservation fails at 1.70×. No final D4 estimate. A03a/c still require integrated session supervision, timing breakdown, cold conditions and evidence of release for the eventual admitted environment. A01b ownership review and A02 inputs remain open.
- No matching original feature bundle, admission archive or external seed inventory located by bounded name search under home and mounted media. Next reconcile the original snapshot and complete owner history before any sampling or protected access. Do not infer approval from these engineering results. SCIENCE_GPU_NO_GO.

## 2026-12-26 · A01 generated crash and pair acceptance

- [#86](https://github.com/ehsanrs2/synaploom/pull/86) passed [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51893962843) and merged at `4036d97`. [#87](https://github.com/ehsanrs2/synaploom/pull/87) supplies the measured engineering ledger and D4 scenarios. No further GPU usage. Engineering balance remains at most 6,779 seconds.
- [A01 tests](tests/unit/test_m13b_d1a_local_outcomes.py) now kill a fresh writer with SIGKILL at eight durable boundaries, recheck interrupted inventory from another process and reject restart. Checkout paths fail before creation. Explicit generated release also requires matching batch commitments within every indexed pair. The five A01 modules passed 82 tests in 22.52 s on CPU. Internal acceptance covers generated fixtures. A01b owner review remains open. This does not certify the integrated live worker.
- Resume from the reviewed main tree. Use the CI CPU environment recipe or the existing workstation setup with `PATH="$PWD/.git/tools/bin:$PATH"`, `UV_PROJECT_ENVIRONMENT="$PWD/.git/cpu"` and `uv run --no-sync`. Re-run the host-only collector after source changes. Next A02 inputs are the original pinned file location and complete historical seed declaration including previous hosts. Avoid any outcome access, draw or dispatch. D1-A remains SCIENCE_GPU_NO_GO and H1a benefit remains unestablished.

## 2026-12-26 · A02b original feature admission on the RTX 3060 workstation

- [#88](https://github.com/ehsanrs2/synaploom/pull/88) and [merged main CI](https://github.com/ehsanrs2/synaploom/actions/runs/51895492145) passed. The owner supplied the original feature bundle under `data/features/`. [CPU-only admission evidence](docs/research/m13b_external_baselines/D1A_A02_PIN_HANDOFF_V1.md#owner-workstation-recheck--2026-12-26) supersedes the earlier missing-bundle status. Feature bytes, O0 row identity and grouping, source/runtime and fixed mask matched the reviewed candidates on clean `b252b72d49c031b91aa7bcdde7d69f457e1249a6`.
- Exclude root `/data/` from Git. Keep private reports outside the checkout. No forward, training, scoring, draw or GPU use. Engineering balance remains at most 6,779 s. H1a benefit remains unestablished. SCIENCE_GPU_NO_GO.
- Next reconcile manual and previous-host seed history against the [candidate inventory](docs/research/m13b_external_baselines/D1A_SEED_INVENTORY_CANDIDATE_V1.json). No such declaration was in the supplied directory. Keep A02 open until history and final executable/runtime pins are reviewed. Revisit affected pins on revision changes. A01b review and integrated A03 supervision are still pending.

## 2026-12-26 · A02a history reconciliation

- [#89](https://github.com/ehsanrs2/synaploom/pull/89) head `5abe919` records admission. The [seed-only command](docs/research/m13b_external_baselines/D1A_WITNESSED_FULLWIDTH_WORKER_AND_SEED_AUDIT_V1.md#4-private-history-reconciliation--2026-12-26) reproduced the candidate population digest with generated overlapping IDs. Review of tracked seed literals through this revision found no additional in-range reservation. This cannot establish completeness for manual work or previous hosts.
- Next reconcile the owner's consolidated declaration and review any unknown history and reservation policy before freezing. Retain the declaration privately. No draw, optimizer steps or additional GPU use. SCIENCE_GPU_NO_GO.

## 2026-12-26 · A01 generated recovery corrections

- [#89](https://github.com/ehsanrs2/synaploom/pull/89) merged at `aff30f5` after [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51993827078). The fetched tree matched the reviewed branch. [#90](https://github.com/ehsanrs2/synaploom/pull/90) head `db17a55` adds seed reconciliation.
- Internal review found three [journal](docs/research/m13b_external_baselines/D1A_LOCAL_JOURNAL_V1.md) gaps. Recovery now rejects ambiguous attempt inventories. Private write and release errors discard payload-bearing journal frames. Exact elapsed time checks reject a one-nanosecond overrun through durable commit. Ten new negative cases reproduced failures before correction. The five focused CPU modules passed 95 tests after correction.
- Next connect the generated journal to exact post-closure paired reporting and recheck affected source pins on merged main. Owner review, historical reconciliation and live supervision remain open. No additional GPU use or scientific execution.

## 2026-12-26 · A01c generated paired analysis

- [#90](https://github.com/ehsanrs2/synaploom/pull/90) merged at `850345e` with [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51994467655) success and identical fetched tree. [#91](https://github.com/ehsanrs2/synaploom/pull/91) head `fb564a2` corrects generated recovery and timing.
- The [explicit private generated analysis](docs/research/m13b_external_baselines/D1A_LOCAL_JOURNAL_V1.md#generated-post-closure-analysis) connects the existing integer count and fixed-stake functions to a completely verified local session. The six CPU modules including D3 boundaries passed 112 tests. Deliberately unequal generated pairs check index order, sign, both denominators and a split decision. A damaged final payload blocks even the first endpoint computation. No study data, draw or GPU use. H1a benefit remains unestablished.
- Resume with a clean merged executable and repeat the host-only check against its independently verified commit. Keep the prior feature evidence bound to its original revision. Resolve A01b owner review and the A02a history declaration before integrated A03 qualification. Do not infer formal signoff or enable science from these checks. GPU engineering usage remains 421 of 7,200 seconds.

## 2026-12-26 · A02a owner history reconciled

- Owner confirmed after checking that no manual, pilot or previous-host runs used seeds outside the recorded list. [Reconciliation evidence](docs/research/m13b_external_baselines/D1A_SEED_HISTORY_RECONCILIATION_V1.json) at [#92](https://github.com/ehsanrs2/synaploom/pull/92) head `0e0ffd0` binds the exact inventory and arithmetic. [#90 main CI](https://github.com/ehsanrs2/synaploom/actions/runs/51995171451) passed. This supersedes the earlier missing declaration. The private seed-only record stays outside Git.
- No new exclusions. Retain all 411 reservations and 4,293,866,885 candidates. The proposed population record digest remains `5886fdad612ca4a8966820aa6d00dc81af790be45a6b90e15d1d6ee20b30ff06`. The 54 targeted CPU tests passed. No independent audit of earlier hosts, population freeze, draw, scientific run or additional GPU use.
- Recheck new RNG uses and engineering reservations before freeze. A01 owner review and A02 final source/runtime binding remain open. Next verify merged source and host, then complete applicable custody and input reviews before integrating A03. SCIENCE_GPU_NO_GO.

## 2026-12-26 · A01 owner acceptance and A03a integration

- The owner reviewed and accepted the local journal implementation at [#92 head](https://github.com/ehsanrs2/synaploom/commit/0e0ffd05af3c7adb8883e269a9c8e97f4cb0d724) for engineering integration only, including plaintext and administrator limitations. No endorsement of future changes or scientific GO. [#91](https://github.com/ehsanrs2/synaploom/pull/91) and [#92](https://github.com/ehsanrs2/synaploom/pull/92) merged after successful PR checks. Full clean #92 CPU suite passed 903 tests, with 26 CUDA and two opt-in systemd skips and one sparse tensor warning.
- [#93](https://github.com/ehsanrs2/synaploom/pull/93) merged after [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51995955750). Verified main `0dabda83b9427ff4418a8e93e8acac2bb6b3d604`, tree `a6a72fc12ee65fa7e27d23f789754a50e66f612e`. CPU host-only report `0e5c1cf803dbd47edefceb22f028c2c918b23430ecb910f1111d644e4fba691c` reproduced prior runtime, launcher, lock, imports, model and fixed mask. Only journal and runner control package files changed from the admitted baseline. No repeat data read. Candidate evidence suffices for generated integration. Revisit affected pins before final approval.
- A03a uses only the existing generated seed 13 in a distinct engineering manifest. The 720-slot registry validator and both science entry points remain unchanged. No draw or scientific data access. Formal D2, D3, D4 and final freeze remain outstanding.

## 2026-12-26 · A03 integrated qualification and D4 sensitivity

- [#94](https://github.com/ehsanrs2/synaploom/pull/94) at `27f26d7234261c8cbc80a4b380aac219d6c8ba9e` passed [CI](https://github.com/ehsanrs2/synaploom/actions/runs/51997715319) and merged at `ea97b4e2faa3b645194b27ad24114e15ad7ded8d` with identical tree. 125 local focused tests passed. [#93 main CI](https://github.com/ehsanrs2/synaploom/actions/runs/51996772791) passed.
- [Generated engineering measurements](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#integrated-generated-journal-session--2026-12-26). Four fresh RTX 3060 services including reversed order closed in 348.560 s. Verification finished at 348.580 s. All releases and repeated private envelopes matched. Charge 350 s including process overhead. Cumulative **771 / 7,200 seconds**, at most 6,429 remaining. No scientific draws, protected outcomes or scientific GPU use.
- The 720-slot timing replay at 1.50× uses 26.45 h, or 27.45 h with earlier slower exits. At 1.70× only the newer measurements fit. D4 remains open. Next isolate component costs and review cold-start limits, final source and device pins, resource margin and internal method acceptance before any freeze. Keep SCIENCE_GPU_NO_GO. No H1a verdict changes.

## 2026-12-27 · A03 profile and internal candidate method decisions

- [#95](https://github.com/ehsanrs2/synaploom/pull/95) and [#96](https://github.com/ehsanrs2/synaploom/pull/96) passed PR CI and merged. Local and remote main checked at `6934e6d856e08811a97ac6777a0d05436698be11`. [Profiled session](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#generated-component-profile--2026-12-26) finished verified at 347.013 s, four services released, full private evidence matched within each arm. Charge 349 s. **1,120 / 7,200 s** engineering consumed. At most 6,080 s left. No scientific budget used.
- [D2/D3 evidence](docs/research/m13b_external_baselines/D1A_INTERNAL_METHOD_EVIDENCE_V1.md) at `a578def`. 242 CPU tests passed after fixing a diagnostic weight lookup. Companion effects on the untrained 13-node fixture restrict interpretation to exact grouping. New 360-draw null checks support retaining the method. No claim about trained outcomes.
- Next obtain explicit internal owner method decisions, review the final population mapping, address cold conditions and resource margins, and recheck all affected source/runtime pins. No change to numerical design. Neither method acceptance nor passing CI permits a draw. SCIENCE_GPU_NO_GO.

## 2026-12-27 · A02/D3 registry mapping rehearsal

- [#97](https://github.com/ehsanrs2/synaploom/pull/97) head `05739c9` contains D2/D3 evidence. The [mapping rehearsal](docs/research/m13b_external_baselines/D1A_WITNESSED_FULLWIDTH_WORKER_AND_SEED_AUDIT_V1.md#5-deterministic-ordinal-rehearsal--2026-12-27) binds a supplied 360-index sequence to a detached population digest. It rejects numerically equal type substitutions and preserves duplicate draw indices. 122 focused CPU tests passed. No entropy generation or study selections.
- Next recheck final candidate source and host evidence, complete internal owner method decisions, review cold conditions and resource margins, and keep the actual random draw and science disabled. No additional GPU use. Engineering charge remains 1,120 seconds.

## 2026-12-27 · D4 after-idle timing and combined limits

- [#98](https://github.com/ehsanrs2/synaploom/pull/98) head `788697b` ran a single generated fixed service after over six hours between project sessions. Exit 58,848 ms, release verified. Charge 61 s. Cumulative **1,181 / 7,200 s**, remaining 6,019 s. No scientific budget consumed. No reboot or system changes.
- [Integrated D4 sensitivity](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#d4-resource-decision-evidence--2026-12-27) combines the slowest recorded exits with both sessions' overhead. At 1.50× the scenario takes 27.66 h. At 1.63× the last two attempts cannot be admitted. This is conditional engineering evidence. No evidence justifies reducing the numerical design.
- Keep D4 open. The cleanup wait issue and owner decisions are updated below. Do not enable a draw or science.

## 2026-12-27 · Owner decision and D4 cleanup verification

- [#97](https://github.com/ehsanrs2/synaploom/pull/97) merged at `a86599a` after [CI](https://github.com/ehsanrs2/synaploom/actions/runs/52042869564). The owner explicitly **accepted D2 for internal research only** on the [reviewed evidence](docs/research/m13b_external_baselines/D1A_INTERNAL_METHOD_EVIDENCE_V1.md). Retain O0 and the exact B256/B232 grouping for a comparison of architectures of similar allocated size. Time and memory differ. No causal interpretation of recruitment. The owner explicitly **has not decided on D3**. The previously approved numerical design does not close this gate.
- At `1812645`, timed-out manager requests and process release checks share the remaining engineering wait budget. 29 CPU tests passed. Stop and crash services both released parent and separate-session child. Charge 14 seconds. **Cumulative engineering charge 1,195 of 7,200 s, 6,005 s remaining.** No outstanding compute PID. No scientific budget consumed.
- Resume with a clean merged checkout and verify affected source and host pins. Keep the 10 s margin provisional. D3 owner decision remains outstanding. D4 needs final live supervisor qualification, margin and resource review. No protocol freeze, random selection, launch or retry authorized. Do not repeat completed synthetic probes without a specific remaining decision. H1a benefit remains NOT ESTABLISHED.

## 2026-12-27 · Owner D3 acceptance and delegated D4 review

- Verified main 7409e61, PR #99 and local handoff. The owner now explicitly accepts the existing D3 method for internal research with its documented power and sensitivity limitations. This supersedes the earlier undecided status. No external certification. Retain O0, 360 independent pairs with replacement, 720 complete trajectories, exact counts, fixed unit stake, threshold ≥20 on both endpoints, zero retries and no incomplete inference.
- Owner delegated D4 and authorized the unchanged freeze, draw and manual host execution conditionally on all gates passing. No additional routine approval required. D4 disposition HOLD. The generated worker could allocate after delayed dispatch or start training after an expired handshake. Check BOOTTIME before either action. The service lifetime still begins after dispatch. The live science supervisor, durable one-shot transaction and absolute reservation across supervisor loss are unqualified. No freeze, draw or study launch. Engineering GPU remaining 6,005 s. Scientific ceiling 108,000 s unused.
- Next verify delayed-launch rejection and complete the live reservation and release proof before any scientific draw. Independent synthetic Phase B CPU engineering is now authorized separately.

## 2026-12-27 · Independent Phase B synthetic CPU work

- B01 task confusion decomposes seen-class errors by true-task restriction on the same scores. B02 streaming Euclidean class means use 410,400 persistent tensor bytes for 100 classes and 512 features. A controlled example loses one of two correct old predictions after adding a new centroid with unchanged old means. This demonstrates cross-task competition without demonstrating representation drift.
- B03 grouped and row-wise sample routing matched through three synthetic SGD steps including momentum and a model/optimizer checkpoint. Structural updates, true resume and hardware qualification remain open. No production routing change.
- Next development protocol proposal uses generated streams, frozen encoders and disjoint probe splits for paired old/new confusion and within-task retention. Start on CPU with one thread and a 15 minute cap, zero scientific GPU allocation. Keep all development independent of D1-A outcomes.

### Generated CPU evidence after 8209832

D4 HOLD. A separate transient-service guard now monitors the supervisor via pidfd and the pre-dispatch BOOTTIME deadline for generated training arms. On the owner host three opt-in fault tests passed, including a separate-session child. A 2 s reservation terminated in 2.028 s including observation. This is measured latency, not a hard bound. Kernel stalls, suspend, simultaneous guard loss and GPU teardown remain risks. Next bind one-shot recovery to the study identity and qualify allocation and training interruptions before margin review. No scientific draw or launch. Engineering GPU remains 6,005 s, scientific consumption zero. [Phase B CPU evidence](docs/research/B01_STREAM.md) covers competition, imposed drift and scheduled recruitment across checkpoint restore.

### Generated one-shot transaction and hardware evidence

At 4056868 the generated CPU pair closed in 170.104 s through verification. An interrupted generated CUDA probe cost 11 s ([ledger](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md)). **5,994 engineering GPU seconds remain. Scientific 0 / 108,000 s.** The generated transaction uses a fixed claim per private custody root, binds its receipt and withholds the full ceiling on ambiguity. Withholding is a scheduling block, not measured spending. 72 targeted tests passed including 720-slot closure and three live CPU faults. The guard PID file now uses mode 0600. D4 HOLD. Next verify actual allocation and optimizer boundaries, pin a single production custody root across invocations and integrate admission with the live runner. No freeze, draw or study execution.

### Generated CUDA boundary faults following d57486c

Two opt-in RTX 3060 tests passed after allocation and at the first optimizer post-hook with a disposable owner. [Ledger](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) now records **1,216 / 7,200 engineering seconds, 5,984 remaining** and zero scientific seconds. D4 HOLD. No sample drawn or retry. Next bind the reservation to the live dispatch and sole custody path, check interruption recovery and late release under that binding, then reassess feasibility and final pins. These boundary tests do not justify repeating GPU timing in isolation.

Review follow-up on the same branch. Bound the complete reservation hash into the release chain and fixed publication of the test boundary marker. The updated optimizer fault test passed. **Engineering 1,221 / 7,200 s, 5,979 s remaining. Scientific 0 / 108,000 s.** D4 remains HOLD.

### 2026-12-27 · Guard integration and closure reservation

[PR #102](https://github.com/ehsanrs2/synaploom/pull/102) merged at 7cf6b84 after PR CI. Local full suite at 210264e passed 960 with 32 skips and one sparse tensor warning. [Guarded ABBA run and revised replay](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) passed generated closure. **1,576 engineering GPU seconds charged, 5,624 remain. Scientific 0 / 108,000 s.** The new replay and generated one-shot and integrated admission paths reserve final closure before each START. One prior 170% scenario now blocks the last trajectory. D4 HOLD. No draw or H1a benefit established. Next verify one-shot interruption accounting and release against the sole host custody path and bind the actual runner, final pins and stop policy before any freeze.

### 2026-12-27 · D4 dispatch binding after cbcd932

[Acceptance matrix](docs/research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md). D2 and D3 remain accepted internally. D4 HOLD. The user manager does not enforce exclusive physical GPU ownership in Default compute mode and the active display shares this device. No hard bound is established for kernel, driver and storage delays. Keep both ten-second reserves provisional. The new generated namespace is permanently consumed after a claim, including failures. Inspect control only with interruption_inventory and never delete or reopen a claim. A generated control receipt cannot authorize science. Engineering remains 1,576 / 7,200 s, scientific 0 / 108,000 s. No new GPU experiment, protected input, seed selection or protocol freeze. Next resolve the host requirement, revalidate final data, executable and registry pins and verify the sole study binding before any launch.

### 2026-12-27 · B01 shared-parameter control

[Generated CPU intervention](docs/research/B01_INTERFERENCE.md). With equal new loss change and equal old-to-new diversion, only the shared update reversed the old feature coefficient. Old-only retention separated interference from competition. Test the hypothesis of rising old-probe loss under overlapping updates on disjoint development probes before attributing forgetting to a routing mechanism. No scientific inference, GPU use, change to D1-A or change to the production router. D4 remains HOLD.

### 2026-12-29 · Prospective D4 decision and B01

Owner authorizes [monitored display sharing and bounded operational failure assumptions](docs/research/m13b_external_baselines/D1A_OPERATIONAL_MODEL_V1.md). This replaces physical exclusivity and an unconditional release bound prospectively. D4 is still HOLD. No protocol change, sampling or scientific execution. The [generated recruitment study](docs/research/B01_RECRUITMENT.md) is exploratory only. Next compare conflict magnitude and persistence under stale gradients at matched active capacity over time.

### 2026-12-30 · Monitored generated execution

[Revised evidence and remaining gates](docs/research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md). The guarded-cuda-v1 engineering claim was consumed at 318d090. Do not retry or remove it. Five seconds charged for display qualification, 385 for monitored ABBA. **Engineering 1966 / 7200 seconds, 5234 remain. Science 0 / 108000 seconds.** D4 HOLD. No draw or freeze. The prospective shared display decision stands. The study branch stays unreachable through the disabled admission provider. Next validate final detached receipt and release, runtime and adapted witness pins and changes since the monitored run on isolated engineering inputs. Preserve the independent A05 draw and launch gates.

### 2026-12-30 · Terminal evidence and analysis boundary

Independent revalidation now requires a detached observation after terminal fsync, a clean session without deviation, matching telemetry and service coverage, and the complete 720-slot chain before paired analysis. The study provider still rejects before I/O. The admission collector records both row layouts and the guard and launcher. Reconcile these candidate hashes on merged main. Do not equate replay with a real terminal receipt. D4 stays HOLD pending final operational qualification and frozen admission. No new GPU charge.

### 2026-12-31 · D4 HOLD after generated START failure

Base main 23e8c29 (#107). [Failure and runtime investigation](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Preserve consumed terminal-pair-v1. Engineering 1986/7200 s, 5214 s left. Science 0/108000 s. The display became inactive. Next verify active display and runtime pins, then qualify role-bound-pair-v1 once on generated inputs. Require release and detached return verification. Reconcile [population V2](docs/research/m13b_external_baselines/D1A_SEED_SUPPLEMENT_V2.json) on merged main before freeze. No registry, draw, claim for science or protected analysis. H1a benefit remains unestablished.

### 2026-12-31 · Generated terminal evidence and rank custody

[Role-bound generated pair](docs/research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) passed at aa79d4c (#108). Both pair namespaces consumed permanently. Engineering 2179/7200 s, 5021 s left. Science 0/108000 s. D4 HOLD. No scientific draw, freeze or execution. The transaction fixture binds 360 supplied ordinal positions to a protocol and population, persists the complete ordered registry and requires a detached closure digest. No entropy provider. Next reconcile final host, adapted row and source pins and verify study-scale closure before D4 review. Keep pre-draw commitment and post-draw external registry commitment separate.

The study adapter now checks the adapted-row witness from the restricted 23e8c29 admission before claim. The host inventory includes the transaction script. Neither change enables study dispatch.

### 2026-12-31 · D4 failure accounting review

[Review and changes](docs/research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md). Preserve every consumed namespace. CPU only. Engineering 2179/7200 s. Science zero. Next verify the revised private caller handoff and admission binding. The generated pair predates these changes. No registry draw or launch.

### 2026-12-31 · A04 admission and bounded resource decision

Base c4b34a5 (#111) passed main CI 52908158332 and 1053 local tests with 29 skips. [D4 decision](docs/research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md) takes effect on successful integration of the private admission revision. Revised replay leaves 1464.280 s at 150 percent and blocks after 643 starts at 170 percent. The CPU-only rehearsal passed. Engineering remains 2179/7200 s. Science 0/108000 s. H1a benefit remains unestablished. Next complete the authenticated release mechanism and pre-draw protocol, sampler and final pin review. The provider rejects before I/O. No scientific registry, freeze, sampling, claim or protected analysis.

### 2026-12-31 · A04 candidate inputs and resumed development

[PR #112](https://github.com/ehsanrs2/synaploom/pull/112) merged at
01344e6 following successful PR CI. The bounded internal D4 resource
decision is in effect. A04 freeze and A05 launch remain closed.
The candidate reconstructs the reviewed V2 population, checks host and
data reports against executable inputs, and rehearses a durable registry
with supplied deterministic ranks. Internal review identified the need
for a separately authenticated draw release and a sole production custody
path. The candidate has no OS entropy or production entry point.
Engineering GPU 2179/7200 s. Science GPU 0/108000 s.
Next verify the final revision against fresh admission evidence, bind the
reviewed reporting contract and authenticate the pre-draw commitment and
separate draw and launch releases. No scientific draw has occurred.
