# B01 · Interference-aware recruitment under a finite reserve

**Exploratory generated control.** The [shared-parameter example](B01_INTERFERENCE.md) motivates the question of when to spend a reserve. Does opposing gradient direction alone identify an impending old-task error when gradient magnitude and parameter overlap vary? This constructed stream tests a mechanism. It provides no evidence about H1a, real data or a trained SynapLoom graph.

## Construction and decision rules

Twenty-four independent contexts have one old and one incoming binary head each. Each context has two scalars initialized at one. Old logits are ±w₀x. Incoming logits use αw₀ + (1−α)w₁ as the coefficient. Recruitment copies w₀ into a fresh slot for the incoming head, redirecting its share of the update and leaving the old head fixed. Four reserves are allocated in advance. The exact local counterfactual suffices because the coordinates never interact or recur. All growth policies use 52 active scalars by the end, compared with 48 active without growth. All allocate 52, with two incoming coefficients used per update. Activity over time differs.

Two balanced incoming batches supply gradients at the same weights. A unit-rate SGD step uses their mean. The eight-context motif is weak, strong, aligned, transient, strong, low-overlap, aligned, strong. Repeat it three times and evaluate all eight cyclic starting positions. Inputs ±1 are label-reversed in the strong conflict, regular for aligned and reversed at ±0.2 for weak. The transient conflict switches from reversed ±1 to regular ±0.3. The first batch defines the incoming audit mapping. Overlap loading α is 0.9 except in low-overlap, which uses 0.1 and strong inputs.

- Fixed scheduling spends at stages 1, 7, 13 and 19. The no-growth control spends nothing.
- Cosine spends on a negative first-batch cosine with the old development gradient at ±0.5.
- Live spends when both negative gradient dot products with the same development gradient strictly exceed 0.2. These scores estimate first-order loss increases, not changes in accuracy.
- Stored uses a snapshot gradient at old fit inputs ±0.75 instead. Its trigger needs no old examples at decision time. The stored gradient is a memory cost. Independent coordinates eliminate staleness here.

Audit only on old ±1.25 and incoming ±2 after the decision. For each old input, include common offsets −0.5 and +0.5 on both incoming logits. For incoming inputs use +3. Measure true-head retention and joint competition within each four-class context. This uses a known context and is easier than global class-incremental routing. The decision never reads audit labels, losses or correctness. A false spend means the shared counterfactual would preserve old within-task accuracy. Such an event can still raise loss or worsen competition.

## Results

Arithmetic means across the eight rotations. The rotations are dependent, with no sampling inference. Accuracy and diversion are fractions. Exhaustion is the one-based stage of the fourth spend. Every policy reached 0.75 incoming joint accuracy. Each stream has nine harmful updates by the within-task definition.

| Policy | Old within | Old joint | Old predicted new | Mean old loss change | False spends | Blocked requests | Exhaustion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Never | .6250 | .3125 | .5000 | .6393 | 0 | 0 | — |
| Scheduled | .6875 | .3958 | .4479 | .5327 | 2.5 | 0 | 19 |
| Cosine | .7083 | .4245 | .4297 | .4945 | 2 | 14 | 5.25 |
| Live | .7917 | .4792 | .4167 | .3738 | 0 | 5 | 9.875 |
| Stored | .7917 | .4792 | .4167 | .3738 | 0 | 5 | 9.875 |

Weak and strong updates share cosine −0.99388. Only strong reverses the old coefficient. Transient changes the sign across batches. Requiring persistence and magnitude avoided false spends on this construction, but the four reserves still left five harmful events uncovered. The two criteria are confounded in this contrast. Sensitivity checks show one false spend for stored at 0.05, identical live and stored decisions at 0.2, zero live versus four stored hits at 0.43 and zero stored hits at 0.45. Gradient scale alone can break agreement. These illustrative thresholds cannot transfer directly to another optimizer, loss or step size.

**Overhead.** In an uncached 24-context online implementation, each policy needs 48 incoming batch gradients. The live rule adds 24 old gradients and 48 two-coordinate dot products. Cosine adds 24 old gradients and 24 normalized comparisons. Stored requires 24 old gradients at fit time, 48 dot products and 192 bytes of persistent float64 values if only the nonzero gradient per known context is stored. The four float64 reserves cost 32 bytes. Counts exclude indexing, examples, temporary buffers and runtime overhead. The script caches five distinct cases for exact enumeration and computes all diagnostics offline, so its wall time is unsuitable for comparing deployment costs.

Next test magnitude and persistence separately under stale gradients and recurring contexts with equal active capacity over time, including overlap-only and equal-spend controls. Keep this development work separate from D1-A.

## Reproduction

Run in a CPU environment with the repository installed. The targeted B01 suite passed 19 tests. No RNG, dataset or GPU was used.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 900 uv run --no-sync python -I experiments/scripts/b01_recruitment.py
timeout 900 uv run --no-sync pytest -q -o addopts= tests/unit/test_b01_*.py
```
