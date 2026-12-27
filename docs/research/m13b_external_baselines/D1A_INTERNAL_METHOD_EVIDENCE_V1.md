# D1-A · Internal D2 and D3 decision evidence V1

2026-12-27 · [Owner governance](OWNER_AI_ADVISORY_REVIEW_POLICY_V1.md) · Internal AI technical review. **D2 accepted for internal research within the restrictions below. D3 undecided.** No external validation, protocol freeze, scientific draw, outcome or authorization.

## D2 · Limit inference to this architecture comparison and grouping

Retain the [fixed masked residual MLP](D1A_D2_INTERNAL_RESOURCE_REVIEW_V1.md) for an allocated-parameter comparison. The allocation differs by 30 elements. Dense masked operations, initialization, activation, optimization and execution costs differ. [Generated device evidence](D1A_RTX3060_ENGINEERING_V1.md#generated-component-profile--2026-12-26) includes actual training, evaluation, guards, memory and paired exposure. No claim about equal compute, a causal recruitment effect, RigL or NISPA follows.

**Policy proposed for acceptance.** Preserve O0 and the original ordered rows on every evaluation. Use seen classes, no shuffling, dropping or padding, 256 + 256 + 256 + 232 per task, 20 current-task epoch evaluations and the seen-task triangle. Keep the claim restricted to this exact grouping regardless of sensitivity. Any grouping drift invalidates the run. Never choose a different grouping from scores. Lock this interpretation before protected outcomes. The candidate [policy](../../../src/synaploom/research/m13b_d2_eval_guard.py) digest is `e639086968337c07cf71cfdeb347f7b25b17028c25aa2760b7c8deef9e21abf7`. The [admitted original row digest](D1A_A02_PIN_HANDOFF_V1.md) separately binds membership. Recheck both on the final executable.

### Companion intervention

[Generated CPU probe](../../../experiments/scripts/m13b_d1a_companions.py) uses eight fixed anchors, task-local IDs 0–7 in the first generated training task. Rotate each to position zero and keep generator ID 13 for all sets. At B232 and B256 compare same-class, other-class and mixed companions. Every model sees identical members. The 24 within-size comparisons per cell are three pairwise contrasts on each of eight repeated anchors. The within-size extension followed initial singleton comparisons to separate size and membership. Report all conditions. No trained weights, protected features, labels from the study or score-based selection. Compare the full 100-logit head to diagnose routing, without estimating seen-class accuracy.

| Initialized model | Size | Changed selected set / 24 | Changed weights / 24 | Changed argmax / 24 | Max absolute logit change |
|---|---:|---:|---:|---:|---:|
| Fixed | 232 and 256 separately | 0 | 0 | 0 | 0 |
| Progressive, four eligible | 232 | 0 | 24 | 0 | 0.00007433 |
| Progressive, four eligible | 256 | 0 | 24 | 0 | 0.00007476 |
| Separate 13-eligible diagnostic | 232 | 16 | 24 | 10 | 0.132644 |
| Separate 13-eligible diagnostic | 256 | 16 | 24 | 10 | 0.132626 |

Weights are aligned by node ID with L1 change above 1e-6. At four eligible nodes, top four must select all four. The 13-node fixture was initialized at that width, without progressive training. Against singleton evaluation it changed selections 15/24 and 14/24, and predictions 8/24 and 9/24 at 232 and 256 respectively. The other models never changed predictions. Reversing order within each set produced zero prediction flips in every model. The observed sensitivity supports the grouping restriction. It estimates neither the frequency nor direction of an effect in the actual study. An initial within-size implementation treated node IDs as weights and failed the regression. The corrected version uses the original weight dictionary and reproduces the same aggregate file twice.

| Commitment | SHA-256 |
|---|---|
| Ordered group IDs with anchors, sizes and condition | `5601f9d682716697133a0062406d2d69c58df2fb006cf47d98d76465a82ffa41` |
| Fixed state | `51c3ea315cb26b0317f02f2a0d91b22e669eaf0093155dcc2b7c6c5678fab2b2` |
| Progressive initial state | `f129f662302b603f87ae2c393f211c7dff833c9539bb5a818b5ecf7c2ec7ddb8` |
| 13-node diagnostic state | `60527df54719af1cc1520f3c81acd722c3138fd929fa34a446af76e3fc45d1ba` |

## D3 · Retain the approved paired means and both-needed test

Apply the [numerical design](D1A_OWNER_APPROVED_NUMERIC_DESIGN_V1.json) and [arithmetic and power review](D1A_D3_INTERNAL_ARITHMETIC_REVIEW_V1.md). Each of 360 independent uniform draws with replacement from the reviewed population supplies one paired difference per endpoint. Preserve duplicates and indices. Alternate order, reset all state, use the same seed and exposure within pairs, and require a stable seed-to-result mapping. The [history](D1A_SEED_HISTORY_RECONCILIATION_V1.json) proposes 4,293,866,885 admissible bases. A sampler, detached registry commitment and review of the final mapping are still required before launch. The integration fixture only uses ID 13.

Subtract fixed from progressive using integer totals for final stage 9 over 10,000 and all epoch evaluations on T8 and T9 over 40,000. For each endpoint test the nonpositive mean null using the exact product of 360 factors (1 + difference) at threshold 20, including equality. Both must pass for the positive claim at one-sided level 0.05. Report all ordered differences, means, exact decisions and separate marginal lower bounds on the millionth grid. The [generated reporter](D1A_LOCAL_JOURNAL_V1.md#generated-post-closure-analysis) now checks those indexed differences after closure. Rejection of only one endpoint remains inconclusive. The +2 percentage-point planning alternative on each endpoint has an 80% joint target only in specified scenarios. A severe-tail example gives less than 1% marginal power.

[New null checks](../../../tests/unit/test_m13b_d1a_d3_boundary.py) exercise the actual approved sample size. For an IID two-point difference +h or −1, give the positive value probability 1/(1+h) to make the mean exactly zero. Any −1 destroys the product. For h equal to 84/10,000 or 335/40,000, only 360 positives reject. Exact probabilities are (1+h)^−360, about 4.9224% and 4.9666%. These test cases supplement the conditional expectation proof. If every −1 caused timeout, every complete registry would reject. The size guarantee is unconditional. Require well-defined potential outcomes on the population, zero automatic retries, permanent stop and no confirmatory inference on any incomplete, invalid, nonfinite or over-budget session.

## Reproduction and remaining decisions

[Executable evidence revision](https://github.com/ehsanrs2/synaploom/commit/a578defbdc63a9565cf3c402da60a871c0746787), tree `eebc53f68713ae769c49c3ec149760f3b6cbb307`. Python 3.11, Torch 2.14.1+cpu, CUDA hidden and one OMP, MKL and OpenBLAS thread. Run from the checkout using the CI CPU environment with Bash or Zsh. Test timing varies across runs.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-sync python experiments/scripts/m13b_d1a_companions.py
uv run --no-sync pytest -ra --tb=short tests/unit/test_m13b_d1a_{companions,d2_resources,d3_boundary,d3d4_conditional_planning,seed_inventory,runner_control_cpu,supervisor_contract,generated_cuda,timing_replay,local_outcomes,fullwidth_worker,artifact_admission}.py tests/unit/test_m13b_d2_{cpu_evidence,eval_guard}.py tests/unit/test_batch_composition.py tests/unit/test_m13b_stagewise_budget.py
```

242 passed in 52.66 s. Read-only owner-local copies retained. The test log SHA-256 is `e418386dc6161f0588630daca079507e8ad846363dee4c0a9ee0981b6fef956c`. Aggregate JSON SHA-256 is `e0f1a0b7fe31f2311613fc1e73e80189c970de119cb2c18f330b7c27e00f312f`. Git tree binds the test sources. Owner acceptance of a comparison or method leaves the operational gates open. D4 must still address the slower trace scenario, cold conditions, margins, final runner, host pins and review of the 30 h ceiling. No sampling or science until separately authorized.

## Owner disposition · 2026-12-27

The owner reviewed [the decision packet at 05739c9](https://github.com/ehsanrs2/synaploom/blob/05739c9848c84fc5984ae0ecd0b9b649c74bb860/docs/research/m13b_external_baselines/D1A_INTERNAL_METHOD_EVIDENCE_V1.md) and accepted the D2 architecture comparison for internal research only, conditional on O0, exact grouping, unequal time and memory disclosure, and no causal recruitment claim. The owner left D3 undecided. Retain the approved numeric design as a candidate. No D4, freeze, draw or study authorization follows.
