# D1-A internal statistical review of count arithmetic

2026-12-26 · Research base `9026ff9412acfb2b4d2997b96e18b6384ca7ebed` · AI advisory review under the [owner policy](OWNER_AI_ADVISORY_REVIEW_POLICY_V1.md) · [#47](https://github.com/ehsanrs2/synaploom/issues/47)

**Disposition — retain the approved arithmetic. D3 remains open.** This checks the [numerical design](D1A_OWNER_APPROVED_NUMERIC_DESIGN_V1.json) against [the synthetic control implementation](../../../src/synaploom/research/m13b_d1a_runner_control_cpu.py). No sampling, training, protected data, human signoff or authorization. Real execution and inference remain disabled.

## Scope and assumptions

For each of 360 indexed, independent uniform draws with replacement, subtract fixed from progressive. Preserve duplicate seed values. The final numerator sums the ten task counts at stage 9 (denominator 10,000). The late numerator sums all 20 epoch counts on each of tasks 8 and 9 (denominator 40,000). These repeated evaluations do not increase the number of independent units. Keep O0, mask, feature rows, evaluation grouping and runtime fixed.

For either endpoint let `W = product(1 + d_i)`. Under the paired mean null with independent common-mean bounded differences, each nonnegative factor has conditional expectation at most one given past outcomes. Thus `E[W] <= 1` and `P(W >= 20) <= 0.05`. Under the union null at least one component null is true. Rejecting both implies rejecting that one, regardless of dependence between endpoints. Inverting `W / (1 + m)^360` for a candidate mean above −1 gives the marginal lower limit `(W/20)^(1/360) - 1`, floored on a millionth grid. At a true mean of −1 all factors vanish almost surely and the limit is −1. No simultaneous interval or separate endpoint claim follows.

**Completion can select outcomes.** For a fixed, single registered attempt with well-defined potential outcomes, the event of completion and rejection is contained in rejection on the full potential registry. The size guarantee is unconditional. For example, let both endpoints equal +0.01 with probability 100/101 and −1 otherwise. Both means are zero. If precisely the −1 cases time out, all complete studies reject, yet completion and rejection together have probability `(100/101)^360 ≈ 0.02782`. Never infer conditional error control from successful completion, rerun until success or analyze survivors. If valid potential outcomes are undefined for some seeds, the stated estimand itself needs prospective clarification.

## Independent numerical checks

The [regression examples](../../../tests/unit/test_m13b_d1a_d3_boundary.py) use direct integer inequalities and expected grid floors calculated with 55-digit decimal arithmetic. The existing [control tests](../../../tests/unit/test_m13b_d1a_runner_control_cpu.py) cover missing pairs, arm order, closure and joint rejection. Reproduce with `uv run --locked pytest tests/unit/test_m13b_d1a_{d3_boundary,runner_control_cpu}.py` in Bash or Zsh.

| Generated differences | Exact decision or bound |
|---|---|
| Constant 0, +0.005, +0.01 | Fail, fail, pass. Lower floors in millionths are −8287, −3329, 1630. |
| Constant final count differences 83 vs 84, late 334 vs 335 | Fail then pass on each grid. The constant cutoff is 0.00835619828. |
| Four +1, one +0.25, remainder zero | W = 20, passes at equality. One count below fails, one above passes on either grid. Equality and one above both display a zero lower floor. Keep exact evidence. |
| One −1 with 359 maximal gains, or all −1 | W = 0, lower limit −1, fails even in the first case with positive observed mean. |

Independently enumerating high counts `k = 0..360` with integer factors in hundredths and summing binomial masses from the first passing k reproduced [all four planning rows](D1A_D3_D4_CONCRETE_DESIGN_CANDIDATE_V2.md). Thresholds were 77, 143, 168 and 354. At equal −8/+12 pp the joint lower bound is 81.2443%. At 4% −94 pp and 96% +6 pp, marginal power is 0.9986% and the joint lower bound is zero. The +2 pp mean alone cannot establish power.

## Conditions for closure

Require a reviewed population and sampler, a deterministic arm-by-seed mapping across fresh processes and reversed scheduling, and complete independent execution evidence. A fixed alternating order cannot repair order-dependent drift. Verify all 720 slots before releasing any paired differences. The current synthetic summary omits draw-level differences. The separately authorized post-closure reporter must retain these by draw index with both means, exact decisions and marginal bounds. Record failure and stop on any missing or invalid slot. Obtain final protocol and execution approvals separately.
