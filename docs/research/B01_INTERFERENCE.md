# B01 · Parameter interference and class competition

This deterministic CPU control asks whether two models can have identical old-to-new confusion and different retention after learning the new classes. The fixture allocates two unit coefficients in each condition. The old head scores classes 0 and 1 with ±w₀x. The new head scores classes 2 and 3 with ±wⱼx plus a common input-dependent offset. Sharing sets j = 0 and leaves the other coefficient unused. Disjoint support sets j = 1. Allocation matches, effective capacity differs.

Apply one unit-rate SGD step using only new-head cross entropy on (+1, class 3) and (−1, class 2). Old-head gradients on ±0.5 are diagnostics only. The new gradient is 2/(1+exp(−2)) and the old gradient is −1/(1+exp(1)) along their respective axes. Measure old retention on ±1.25 under each offset −0.5 and +0.5. New anchors use ±2 with offset +3. Simultaneously score all classes and restrict the same logits to the known old classes for an offline diagnostic.

| State | Gradient cosine before step | Old probe loss change | Old correct, old classes | Old correct, all classes | Old predicted new | New correct, all classes |
|---|---:|---:|---:|---:|---:|---:|
| Before either update | — | — | 4/4 | 2/4 | 2/4 | 0/2 |
| Disjoint | 0 | 0 | 4/4 | 2/4 | 2/4 | 2/2 |
| Shared | −1 | +0.831498 | 0/4 | 0/4 | 2/4 | 2/2 |

Both updates reduce new training loss by 1.929705. With disjoint support, masking competing classes corrects both old errors. Sharing reverses the old coefficient and the mask recovers zero errors, even though the same two old examples still select the new head. This demonstrates why raw diversion counts alone can miss parameter interference. The local training loss and deliberately chosen offsets separate these mechanisms in a toy model. They do not measure forgetting in SynapLoom or support a causal conclusion about recruitment. A prospective diagnostic is to compare within-task accuracy loss against old-probe loss change at matched new learning.

## Reproduction

No dataset, random draws, GPU or D1-A outcomes are used. The B01 unit suite passed 16 tests, including analytic gradient and repeatability checks.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 900 uv run --no-sync python -I experiments/scripts/b01_interference.py
timeout 900 uv run --no-sync pytest -o addopts= -q tests/unit/test_b01_*.py
```
