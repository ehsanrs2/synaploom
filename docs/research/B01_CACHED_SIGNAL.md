# B01 · Cached interference signals in recurring contexts

This generated development control follows [the finite reserve example](B01_RECRUITMENT.md) and [its prior art](B01_RECRUITMENT_PRIOR_ART.md). It asks which context should receive the next split under an identical allocation schedule. It cannot establish the value of changing that schedule or any effect in D1-A.

## Construction

Eight known contexts start with shared and private weights u = v = 1. The old binary head uses u. The incoming binary head uses αu + (1−α)v. Both emit opposite signed logits. Contexts 5 and 7 have α = .1 and all others have α = .9. Every round presents two balanced batches per context at the same weights. A signed magnitude x denotes inputs ±|x| with reversed labels for x < 0. The binary cross entropy derivative at coefficient w is −2x/(1+exp(2xw)). Update both incoming coordinates by unit SGD on the mean gradient, with their respective loadings. This is an analytic float64 simulation.

For contexts 0–5, rotate the six batch pairs below by context index and advance one pair each round for twelve rounds. Their incoming audit target is reversed throughout. The positive second batch deliberately creates a transient contradiction. Contexts 6 and 7 always see (+1,+1) with regular labels.

```
(-.2,-.2)  (-1,+.3)  (-1,-1)  (-.2,-.2)  (-1,-1)  (-.2,-.2)
```

Each of rounds 1–4 splits one previously unsplit context before its update. Freeze the old scalar and copy it into an incoming reserve. This leaves the incoming trajectory unchanged and can permanently freeze an already incorrect old head. All methods allocate 20 scalars. Active counts are 17, 18, 19 and then 20 for nine rounds, totaling 234 scalar-rounds. Each stream takes 96 incoming updates with 192 batch gradients, including eight rounds after reserve exhaustion.

## Decisions and audits

- Scheduled always takes the first eligible context. Overlap ranks α. All ties follow one fixed cyclic priority order. Enumerate all eight rotations.
- Cosine ranks negative cosine between old and incoming gradients on the first batch. Persistent cosine uses the smaller of the two scores. The old derivative is strictly negative throughout, so its magnitude cancels.
- Magnitude rules rank the negative dot product of old and incoming gradients, either on the first batch or by the minimum over both. Both use the same old inputs ±.5. Cached stores their gradients at initialization. Live recomputes them at each decision. The compulsory spend can select a low score.
- Audit only after selection. For old ±1.25, average the common incoming logit offsets −.5 and +.5. Use +3 on incoming ±2. Joint classification compares all four classes in a known context. Measure old loss change from initialization within the old head. A false spend means the shared update would have caused no immediate drop in old within-head accuracy. A miss means a currently eligible context lost that accuracy without protection. Neither measure captures all future harm.

## Results

Means across dependent rotations. Within and joint are final old accuracies. Diversion measures old inputs assigned to the incoming head. Loss is the final old loss change in nats. False and missed count events per stream. No sampling inference.

| Rule | Within | Joint | Diversion | Loss | False | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scheduled | .5156 | .0313 | .8125 | 1.8462 | 3.375 | 3.875 |
| Overlap | .5625 | .0234 | .8750 | 1.4835 | 3.25 | 3.5 |
| Cosine | .6094 | .0625 | .8750 | 1.1749 | 3 | 3.125 |
| Persistent cosine | .6406 | .0625 | .8750 | 1.1283 | 2.5 | 2.875 |
| Cached first | .6719 | .0625 | .8750 | 1.0383 | 2.875 | 2.625 |
| Cached minimum | .7500 | .0625 | .8750 | .9689 | 1 | 2 |
| Live first | .6875 | .0625 | .8750 | 1.0213 | 2.625 | 2.5 |
| Live minimum | .7500 | .0625 | .8750 | .9634 | 1 | 2 |

Incoming within and joint accuracy rose through .5, .75 and .875 to 1 in round four for every policy, remaining there through round twelve. Minimum scoring improved old within-head accuracy relative to first-batch scoring under each gradient rule. The best within-head policies retained only .0625 jointly. The imposed offsets and context boundaries limit interpretation of this competition.

Compare each cached choice with live rescoring of exactly the same eligible set after committing the choice. Disagreements averaged .375 of four decisions for first-batch scoring and one of four for minimum scoring. All initial old gradients are identical, so cached scoring here reduces to ranking the incoming shared gradient. There is no evidence for added information from storing those identical values. Staleness only changes scale in this one-dimensional reference. A higher-dimensional test with rotating gradients would address direction changes.

The live policy requires 8+7+6+5 = 26 old gradient evaluations and access to old examples. Cached uses eight initial evaluations and eight float64 entries (64 bytes) with no old-example replay for selection. Each compares 26 first-batch or 52 two-batch scores. Offline live disagreement checks add work to the simulation. These counts exclude routing metadata, Python overhead and audit cost. They do not predict GPU latency.

## Reproduction

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-sync python -I experiments/scripts/b01_cached_signal.py
uv run --no-sync python -m pytest -q -o addopts= tests/unit/test_b01_cached_signal.py
```
