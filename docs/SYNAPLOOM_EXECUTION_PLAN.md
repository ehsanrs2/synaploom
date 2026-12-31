# SynapLoom execution plan

**Revision 1 · 2026-12-25** | [فارسی](ROADMAP_FA.md) · [Milestones](ROADMAP.md) · [Evidence review](research/STRUCTURAL_LEARNING_REVIEW.md) · [Experiment designs](research/EXPERIMENT_DESIGN_GUIDE.md) · [Project state](../PROJECT_STATE.md)

**Review A03 qualification and internal A04 method decisions.** M1.3b D1-A is in preparation. The owner approved the numerical design and trusted local custody model. Public dispatch is disabled. **SCIENCE_GPU_NO_GO**. This plan authorizes no execution, scientific draw, protected evaluation, engineering GPU use, method change or earlier adoption of replay. The D1-A decisions below remain authoritative. All later studies, estimates and thresholds are proposals for prospective review.

**Completion has two levels.** Close the core research question with a reproducible positive, negative or unresolved result and a documented decision at C04. Proceed to a full multimodal research release at D04 only if the single-modality evidence earns that work. A justified stop produces a scoped report and working research package. Optional M6 work and operational deployment have separate acceptance tests.

## How to use this queue

- Pick the earliest open item whose prerequisites hold. Default to one active scientific contrast. A02 can proceed alongside A01. Paper review and synthetic test design can proceed while host or review work waits.
- Use one reviewable PR per item or split by independently verifiable outputs. Put the ID in the title. Keep an open checkbox for blocked work. Mark it complete only with the review link, version, evidence and disposition in [project state](../PROJECT_STATE.md). Add actual runs, including failed attempts, to the [experiment log](EXPERIMENT_LOG.md) at permissible disclosure time. Keep private records off Git.
- **Roles** — Engineering owns implementation and CI. Research owns the design, analysis and failure interpretation. The owner controls host access, resources and explicit approvals. Independent reviewers assess comparator fidelity (D2), inference (D3) and resources (D4) within the recorded scope. These are roles, not appointments. [#29](https://github.com/ehsanrs2/synaploom/issues/29), [#46](https://github.com/ehsanrs2/synaploom/issues/46) and [#47](https://github.com/ehsanrs2/synaploom/issues/47) track the work. Use the newer D1-A scope when earlier issue text differs.
- At each review, choose **advance**, **revise**, **stop** or **blocked**. Record the disconfirming evidence too. A new scientific question gets a new ID and data plan. No changes to exposed confirmatory outcomes. Review blockers weekly. After two stalled reviews record the smallest unresolved dependency and ask the owner to defer, fund or close it. This timebox never waives an admission condition.

## A Close the existing comparison

Read the [approved design](research/m13b_external_baselines/D1A_OWNER_APPROVED_NUMERIC_DESIGN_V1.json), [method and planning details](research/m13b_external_baselines/D1A_D3_D4_CONCRETE_DESIGN_CANDIDATE_V2.md), [admission evidence](research/m13b_external_baselines/D1A_OWNER_HOST_ADMISSION_EVIDENCE_REVIEW_V1.md), [CPU qualification](research/m13b_external_baselines/D1A_SYSTEMD_CPU_SUPERVISOR_QUALIFICATION_V1.md) and [superseding local custody decision](research/m13b_external_baselines/D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md). The latter replaces mandatory independent outcome custody. Independent scientific review remains a distinct concern.

### A01 Local outcomes and durable journal

- [x] **A01a — Engineering.** [Generated V1 implementation and recovery](research/m13b_external_baselines/D1A_LOCAL_JOURNAL_V1.md) cover a local outcome adapter and tests under `src/synaploom/research/` and `tests/unit/`. Start with generated payloads. Reuse the [journal](../src/synaploom/research/m13b_d1a_cpu_supervisor_journal.py), [slot validator](../src/synaploom/research/m13b_d1a_supervisor_contract.py) and [count observer](../src/synaploom/research/m13b_d1a_actual_cpu_training_path.py). Document the versioned schema and recovery table. No change to trainer, RNG or dispatch defaults.
- [x] **A01b — Engineering + owner review.** Owner accepted the [reviewed version](https://github.com/ehsanrs2/synaploom/commit/0e0ffd05af3c7adb8883e269a9c8e97f4cb0d724) for engineering integration on 2026-12-26. Exercise an exclusive session directory outside the checkout, restrictive access, single writer, durable START before dispatch, process identity, private payload, release evidence, durable terminal, then closure. Record time after durable writes. Keep raw counts, losses, logits, predictions and payloads out of logs, exceptions, CI and public artifacts. Only identity, time, status and private commitments belong in the control path. Local verification must leave external-custody flags false.
- [x] **A01c — Generated acceptance.** [Generated acceptance tests](../tests/unit/test_m13b_d1a_local_outcomes.py) cover writer SIGKILL, pairwise batch identity and a 720-slot round trip with duplicate draw values and alternating arm order. A [separate post-closure action](research/m13b_external_baselines/D1A_LOCAL_JOURNAL_V1.md#generated-post-closure-analysis) checks signed, indexed differences after complete revalidation. Repeat applicable checks after integration. Reject pre-close reads, reordered or swapped slots, corrupt content, wrong source, partial writes, competing writers, disk exhaustion, clock reversal, lost supervisor, unverified release and over-budget closure. Crash at each durable boundary. Preserve blocked sessions, never repair or retry in place. Verify both public science entry points still reject before any data or device access.

**Suggested first validation** from a clean checkout with the locked environment. This command excludes the opt-in live-host exercise.

```bash
uv run --locked pytest -q \
  tests/unit/test_m13b_d1a_cpu_supervisor_journal.py \
  tests/unit/test_m13b_d1a_supervisor_contract.py \
  tests/unit/test_m13b_d1a_runner_control_cpu.py \
  tests/unit/test_m13b_d1a_fullwidth_worker.py \
  tests/unit/test_m13b_d1a_local_outcomes.py
```

### A02 Resolve inputs and prospective sampling

[Candidate exclusion inventory](research/m13b_external_baselines/D1A_SEED_INVENTORY_CANDIDATE_V1.json) · [Source and runtime handoff](research/m13b_external_baselines/D1A_A02_PIN_HANDOFF_V1.md). The [original snapshot recheck](research/m13b_external_baselines/D1A_A02_PIN_HANDOFF_V1.md#owner-workstation-recheck--2026-12-26) passed on the candidate revision. The owner confirmed the recorded history. Final executable/runtime pins remain open.

- [x] **A02a — Owner + engineering.** [Owner history reconciliation](research/m13b_external_baselines/D1A_SEED_HISTORY_RECONCILIATION_V1.json) matched the candidate digest with no additional IDs. The [private reconciliation command](research/m13b_external_baselines/D1A_WITNESSED_FULLWIDTH_WORKER_AND_SEED_AUDIT_V1.md#4-private-history-reconciliation--2026-12-26) uses all variable epoch offsets and both mask reserves. Independent boundary, gap and ordinal checks passed. Reopen for any new history, schedule change or reservation. Population freeze and draw remain pending.
- [ ] **A02b — Engineering.** Reconcile the exact candidate source tree, imported Python paths, launcher, clean checkout, dependency lock, interpreter, device, driver, CUDA, deterministic settings, class order O0, original row IDs and ordered feature/label digests. Bind the original restricted snapshot, row manifest and fixed mask to the final reviewed source. Test wrong mask, shifted row, changed label and source mutation. A new commit requires revisiting affected pins. Keep runtime-generated data off Git.
- [ ] **A02c — Review.** Specify content pins without a self-referential commit hash. Use a separate pre-run record pointing to the executable revision and its tree. Distinguish candidate evidence from approved pins and named file contents from installed runtime identity. No claim of adversarial protection or independent host attestation.

### A03 Compose and qualify the worker

[Measured RTX 3060 engineering evidence and D4 sensitivity](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md) cover isolated services and the [integrated generated run](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#integrated-generated-journal-session--2026-12-26). Account for all previous GPU usage before any additional authorized work.

- [x] **A03a — Generated integration.** [Integrated worker](../experiments/scripts/m13b_d1a_generated_cuda.py) exercised on CPU and RTX 3060. Connect local custody, a single monotonic occupied clock, process-tree observer and [full-width worker](../src/synaploom/research/m13b_d1a_fullwidth_worker.py) behind an isolated generated-data harness. The candidate now matches the CPU stop mode. Historical difference between `TimeoutStopFailureMode=terminate` in the [CPU fixture](../src/synaploom/research/m13b_d1a_systemd_cpu_supervisor.py) and `kill` in the candidate [service properties](../src/synaploom/research/m13b_d1a_supervisor_contract.py). Test the exact emitted worker unit on the admitted host, and document the measured effect. [systemd manual](https://www.freedesktop.org/software/systemd/man/systemd.service.html). No assumption that the two policies have the same grace period.
- [x] **A03b — Generated engineering.** Full geometry, paired exposure and 720-slot synthetic replay passed. Verify one generated full-geometry trajectory per arm plus a lightweight whole-registry replay. For each trajectory require 10 tasks × 20 epochs × 40 updates, 8,000 actual post-hooks, 1,020 evaluation batches, 200 epoch and 55 stage counts. Check train tail 8, evaluation tail 232, seen logits, ordered bytes, finite state, transfer before optimizer binding, mask and momentum zeros, progressive counts 4 through 13, and exact count-to-matrix agreement. Remove a hook and permute an evaluation batch as negative tests. Fail closed even if a generic summary ignores NaNs.
- [ ] **A03c — Owner, separate engineering GPU permission only.** Use a fixed generated or separately authorized train-only fixture and engineering IDs. Qualify full instrumentation, deterministic repeats in fresh processes, cold and warm starts, reversed arm order, stop, crash and independent GPU release observations. Verify no worker or descendant owns the device after termination and that it can be reused. Track startup, training, checks, evaluation, shutdown, release, fsync and final close. Measure margins on the target host. CPU evidence cannot supply those values. Missing release or unacceptable tails block admission.

### A04 Formal decision before any science

Internal preparation only — [D2 resources](research/m13b_external_baselines/D1A_D2_INTERNAL_RESOURCE_REVIEW_V1.md) and [D3 arithmetic](research/m13b_external_baselines/D1A_D3_INTERNAL_ARITHMETIC_REVIEW_V1.md). [Candidate internal decision evidence](research/m13b_external_baselines/D1A_INTERNAL_METHOD_EVIDENCE_V1.md) includes actual generated profiling, companion interventions and null checks at n=360. D2 is accepted for the internal comparison only. D3 is accepted internally. D4 remains open.

- [x] **D2 — Internal method accepted on 2026-12-27.** The owner accepted only the O0, exact-grouping architecture contrast. Confirm the [fixed residual MLP](../src/synaploom/research/fixed_sparse_baseline.py) is adequate for an allocated-capacity contrast (1,172,226 vs 1,172,196 elements). Report enabled weights, mask storage, ideal MACs, dense masked kernels, optimizer work, elapsed time and peak memory separately. This implementation provides no RigL or NISPA ranking. Verify identical exposure, evaluation grouping and all count checks.
- [x] **D3 — Internal method.** Owner accepted the unchanged method and conditional power limitations on 2026-12-27. Review fixed O0, mask, sampling with replacement and paired seed-to-result assumptions, missingness, exact count conversion, both-needed test, power risk and reporting. Independently reproduce boundary and extreme examples below. Resolve any material objection before a draw. A change requires a new prospective design and owner approval.
- [x] **D4 — Delegated internal resource review.** [Combined timing sensitivity and cleanup observations](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md#d4-resource-decision-evidence--2026-12-27) support continued preparation only. Replay the full slot order with measured instrumented timing traces and conservative stress scenarios. Include every occupied interval. Test both possible arm timeouts near exhaustion and charge final closure. Publish feasibility, uncertainty and a stop decision. If infeasible, retain NO-GO and return to the owner for a new prospective choice.
- [ ] **A04 close — Owner.** Record attributable approvals and limitations, resolve host/runtime pins, commit the final reviewed protocol and registry generator before any outcome. Record separate explicit manual authorization for the draw and science execution scope. A merged plan, CPU test or engineering permission cannot supply it.

### A05 Execute once and interpret

- [ ] **A05a — Authorized operator only.** After A04, sample 360 independent uniform draws with replacement from the frozen population. Preserve duplicates and the original index. Commit the complete ordered registry and detached digest as specified before launch. Alternate arm order, same seed for the pair, fresh isolated processes, no replacement or retry. Keep scores private. Only monitor timing, integrity, release and failure state.
- [ ] **A05b — Operator.** Admit each slot only if its full timeout and qualified margin fit. Stop on the first timeout, integrity failure, interruption, uncertain release or insufficient budget. Preserve every attempt and unstarted slot. Unclosed, invalid or incomplete runs yield no partial confirmatory analysis. A supported post-closure release requires complete revalidation and explicit analysis action.
- [ ] **A05c — Research.** If eligible, report both paired means, all permitted paired differences, exact threshold decisions, marginal lower bounds and measured resource ledger. Include per-task retention and forgetting only where covered by the frozen reporting contract. Link the signed-off interpretation, any deviations, and the decision for B01. No retroactive changes to H1a.

### Feasibility calculations for review

These are consequences of the approved numbers and illustrative scenarios. They use no new outcomes.

| Constraint | Calculation | Decision relevance |
|---|---|---|
| Work | 720 × 8,000 = 5,760,000 steps. 30 h = 108,000 s. | Mean allowance is 300 s per pair including all overhead. 300 s progressive plus 120 s fixed, repeated 360 times, would take 42 h before overhead. Individual caps alone cannot ensure feasibility. |
| Prior timing | Historical engineering pair 130.5283 + 35.3144 ≈ 165.84 s → 16.58 h at the same rate. At 1.5×, about 24.88 h. | Diagnostic timings omit parts of the final workload. Reserve admission can also block a last slot. Use measured traces rather than this extrapolation for GO. |
| Zero retries | Under an illustrative independent per-slot failure chance p, completion without failure is `(1-p)^720`. At 0.01% it is 93.05%, at 0.1% it is 48.66%. | This excludes correlated outages and budget stops. Stress the runner before the single attempt. These are hypothetical probabilities. |
| Sensitivity | For one endpoint let d be progressive minus fixed on the 0–1 scale. The test requires `product(1+d_i) >= 20`. By AM–GM, the **observed** mean must reach at least `20^(1/360)-1 ≈ 0.0083562`, or **0.836 pp**. Dispersion can require more. | An observed constant +0.5 pp cannot pass even with zero variance. This is a necessary sample condition, not a population minimum effect or the planning alternative. The prior +0.069 pp comparison used a different control. |

For the exact test form the final count fraction over 10,000 examples and the late fraction over 40,000 evaluations (20 epochs on each of T8 and T9). The independent unit is the draw. Under the bounded conditional mean null, each nonnegative factor has conditional expectation at most 1. A threshold of 20 gives at most 0.05 one-sided size per endpoint by Markov's inequality. Both must pass. Use [exact arithmetic](../src/synaploom/research/m13b_d1a_runner_control_cpu.py) including equality and zero product. The marginal lower bound is `(product(1+d_i)/20)^(1/360)-1`, with conservative grid rounding if used. Verify constant zero, all −1, one −1, constant +0.005 and +0.01, floor/ceiling neighbors, missing pair and swapped sign. Review independence and completeness explicitly. The 80% joint target at +2 pp on each endpoint is conditional on planning scenarios. The severe-tail example in the design gives under 1% marginal power.

| A outcome | Allowed conclusion and route |
|---|---|
| Both endpoints pass in a valid study | Limited evidence for mean advantages over this fixed mask on O0. Audit practical scale and cost. B01 and B02 still isolate mechanism. |
| Valid, one or both fail | Inconclusive under this rule. Preserve estimates, investigate the failure mode at B01. No claim of equality, inferiority or absence of an effect. |
| Blocked, incomplete or invalid | No confirmatory verdict. Log the cause. Stop A until the owner decides whether to close or replace it prospectively. No silent pivot or automatic restart. |

## B Establish what was learned

After a documented A decision and approval of a separate development protocol, follow the [design guide](research/EXPERIMENT_DESIGN_GUIDE.md). Every item below needs its own evidence before completion. No new intervention enters D1-A.

- [ ] **B01 — Research + engineering.** Implement old/new confusion accounting, probe splits, task-mixed evaluation and fresh-state capture. Deliver a per-stage error decomposition and one primary failure hypothesis. If the measurement checks fail, repair them before designing a treatment.
- [ ] **B02 — Research.** Establish streaming prototype, sufficient-statistics, dense and routed controls. Separate final capacity, scheduling and imprinting. Deliver a baseline and resource table. If head correction accounts for recovery, carry the same head across structural arms.
- [ ] **B03 — Engineering.** Qualify an opt-in sample training path against a row-wise reference. Deliver state, gradient, companion, timing and checkpoint evidence. If qualification fails, keep the legacy path and restrict claims to its batch policy. Defer graph-plus-sample claims until the combined topology is qualified.

## C Test the structural mechanism

- [ ] **C01 — Research.** Compare need-triggered growth against time and event-count controls under abrupt, gradual, returning and null streams. Report false activations, saturation and transfer. Keep the simpler policy if adaptive timing adds no useful benefit.
- [ ] **C02 — Research.** Test protection and recycling individually. Then, only if approved as a separate study, run the CM0 replay factorial. Deliver marginal effects, interaction and equal-budget comparisons. Drop unsupported mechanisms independently.
- [ ] **C03 — Research.** Test useful edges and reusable subgraphs with depth controls and blinded held-out interventions. If the edge advantage vanishes, report the modular result and drop knowledge-subgraph language.
- [ ] **C04 — Research + methods review.** Lock a minimal configuration and replicate on new orders, a second stream and an end-to-end setting. Include verified external controls and an equal-time tier. Publish the core package or a failure report. Proceed to D only on replicated meaningful structural value and acceptable resources, or record a separate owner-approved change of research question.

## D Complete the multimodal research program

- [ ] **D01 — M3.** Validate paired data, private pathways and fusion controls. Report clean, missing and noisy modality performance and relative reliance. Stop private-path escalation if a matched fusion baseline explains it.
- [ ] **D02 — M4.** Compare fixed, random and learned associations with counterfactual pairing and transfer tests. Require an edge-specific effect beyond the frozen prior and added computation.
- [ ] **D03 — M5.** Freeze a second realistic stream, benchmark shifts, memory, failures and resource scaling. Deliver a replication table and a list of unsupported conditions. Limit the claim if replication fails.
- [ ] **D04 — Release.** Apply the release checklist below, archive reproducible evidence and document outstanding risks. Close the milestones supported by evidence. M6 remains elective.

## Planning envelope

Planning estimates assume one full-time engineer/researcher, a part-time reviewer and one owner-operated GPU, with no parallel speedup. These estimates cover person-days of active work. Review waits, hardware access, data collection, unattended runs and major redesign add calendar time. Re-estimate at A03, B02, C04 and D01. No compute beyond D1-A is allocated here.

| Sequence | Active work | Proposed PR outputs |
|---|---:|---|
| A01–A02 | 5–8 days | Local outcomes, crash tests, exclusion and pin review |
| A03–A05 | 6–10 days | Integrated qualification, feasibility and protocol decision, closure report if authorized |
| B01–B03 | 10–16 days | Error decomposition, comparator suite, sample training decision |
| C01–C02 | 12–20 days | Adaptive policy and memory studies |
| C03–C04 | 10–18 days | Intervention evidence, external replication and core release |
| D01–D02 | 15–25 days | Paired data and private-path tests, association experiments |
| D03–D04 | 10–18 days | Independent stream, full report, reproducibility release |

Total **43–72 person-days through C04**, **68–115 through D04**, conditional on the evidence gates. For each later study budget `arms × orders × paired draws × measured occupied seconds per trajectory` by arm, plus setup, tuning, failed runs allowed by that protocol, feature extraction, analysis, storage and margin. Require a capped pilot and owner decision before expanding. Track estimated versus actual costs. One failed gate can shorten the scope substantially.

## Risks to review weekly

| Signal | Responsible role | Response |
|---|---|---|
| No independent review available or source pins keep changing | Owner | Consolidate a review bundle, record the pending decision, keep science closed |
| Unexplained state divergence or unidentified GPU release | Engineering | Preserve the first failing trace, isolate the device issue and repeat qualification only in the permitted engineering scope |
| Time or storage pressure | Engineering | Measure full writes, temporary space and cleanup on generated data. Reassess feasibility before the run. No trimming required evidence mid-study. |
| High variance or floor performance across all arms | Research | Check label mapping, old/new confusion, head-only baselines and an offline learnability reference before attributing a structural failure |
| An apparent improvement vanishes under another order, matched head or resource tier | Research | Report conditionality, remove the broad claim and use a new design for any follow-up |
| Missing audio-visual clips, leakage or inconsistent access | Data lead or owner | Record attrition and rights before splitting, substitute prospectively or limit the claim |
| Additional infrastructure has no named acceptance test or decision | Engineering + research | Defer it. Require each new fixture to close an identified failure mode. |

## Release and maintenance checklist

- [ ] Tag a reviewed revision. Provide dependency lock, tested environment, data preparation and split manifests, allowed checksums, exact configurations, run and analysis commands, CI links and an independent clean-environment reproduction. Record tested CPU and GPU coverage separately.
- [ ] Publish paired results where permitted, failures, resource tables, per-stage metrics, confidence limits, deviations, negative findings and a claim-to-evidence table. Keep sensitive local payloads private. Check dataset, code and model redistribution terms before a public bundle.
- [ ] Document supported routing and topology, intended use, limitations, unsupported resume paths, failure recovery and hardware floor. A diagnostic snapshot does not authorize training resume. Qualify optimizer, controller, RNG, stream position, replay and structural event continuity before offering resume in future studies.
- [ ] For optional deployment, separately define a target workload, latency and memory objectives, monitoring for drift and regression, a frozen fallback, rollback rehearsal and owner approval. For M6, select one of the [listed extensions](ROADMAP.md) per new hypothesis with matched controls. No release requires all biological extensions.

**Closeout record to copy into each review**

```text
ID / date / lead / reviewer / PR / executable revision:
Question / prerequisite evidence / approval scope:
Protocol and data IDs / independent unit / budget planned and spent:
Tests passed, skipped, failed / evidence locations / deviations:
Effect, uncertainty, resource trade-off and disconfirming observation:
Decision and reason / bounded claim / next ID or named blocker:
```

### Generated guard checkpoint after #101

- [x] A04 engineering only. Exercise missing owner at dispatch, owner loss after setsid and absolute expiration via D1A_LIVE_CPU=1 pytest tests/unit/test_d1a_live_guard.py on Linux with user systemd and writable cgroup.kill.
- [ ] D4 HOLD. Bind durable study-wide admission and crash recovery, validate release under GPU faults and recheck final pins and margins. Keep science disabled.
- [x] [Generated B01/B02 competition and B03 scheduled checkpoint tests](research/B01_STREAM.md). Adaptive recruitment and GPU equivalence remain open.
- [x] Generated single-claim 720-slot fixture and live generated CUDA supervisor-loss observation. [Resource ledger](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Exact phase-specific fault coverage remains open.
- [x] Generated RTX 3060 boundary hangs after allocation and first optimizer step with disposable owner loss. Both released. Production integration and final budget review remain open.
- [x] Generated guard ABBA and ordered stress replay including separate pre-dispatch closure reservation. [Evidence and changed historical scenario](research/m13b_external_baselines/D1A_RTX3060_ENGINEERING_V1.md). Production D4 remains open.

### A04 finite exit review following #103

- [x] [Acceptance matrix and resource model](research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md). Common claim, dispatch mapping, worker composition and interrupted inventory exercised with generated inputs.
- [ ] D4 HOLD. Resolve physical lease and bounded release assumptions, then bind the final immutable production inputs to the reviewed runner and recheck affected gates only. No scientific draw, launch or retry.

- [x] [B01 synthetic interference control](research/B01_INTERFERENCE.md). Retain disjoint old probes and a within-task diagnostic for future development. No D1-A input or outcome was used.

### 2026-12-29 · Operating model and independent B01 work

- [x] Record [owner decision](research/m13b_external_baselines/D1A_OPERATIONAL_MODEL_V1.md) before qualification. Physical exclusivity superseded by monitored compute ownership with controlled display sharing. Keep D4 HOLD pending evidence.
- [x] [B01 recruitment toy control](research/B01_RECRUITMENT.md) and [primary references](research/B01_RECRUITMENT_PRIOR_ART.md). No D1-A intervention.
- [x] [B01 cached versus live signal](research/B01_CACHED_SIGNAL.md) with equal cumulative active capacity and disjoint audit examples.
- [x] Generated monitored display session at 318d090, updated stress replay, consistent closure reserve and synthetic 720-record CPU closure.
- [x] Reconcile [additional mock identifier](research/m13b_external_baselines/D1A_SEED_SUPPLEMENT_V2.json) prospectively. Recheck at freeze.
- [x] Qualify role-bound generated pair and durable return with active display. Preserve blocked terminal-pair-v1.
- [ ] [Revised D4 gates](research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md). Qualify the final receipt and release path, host and data pins and final changes. Never reuse consumed engineering claims. Scientific claim and draw remain untouched.
- [x] Add explicit detached terminal replay before private paired analysis and include both launcher files plus adapted witness digest in candidate admission.
- [ ] Verify on the final host under the same runtime and review the detached admission provider before any freeze. Keep engineering and real study claims separate.
- [x] Bind private cancellation, interrupted START evidence and post-fsync completion witness. Keep the study disabled pending final handoff qualification.
- [x] [Bounded D4 resource decision](research/m13b_external_baselines/D1A_D4_ACCEPTANCE.md) on integration of the private caller and detached admission verifier. Earlier HOLD entries record prior milestones.
- [ ] Complete A04 pre-draw protocol, trusted release binding, sampler and final pin review. Keep launch closed.
