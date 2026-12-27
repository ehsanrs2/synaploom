# D1-A witnessed full-width worker composition and seed population audit V1

Status: WORKER_CORE_PREPARED / SCIENCE_GPU_NO_GO. Base main 75ddb9bf61088c746bf8ce223fad65ae827333fc (PR #74 merged; exact-head CI #46891453191 SUCCESS). Owner evidence reviewed in PR #74; archive, both record hashes, candidate mask and row pin rechecked against supplied archive. No actual feature tensors were opened in this change. Approved numeric design unchanged.

## 1. Actual worker core

Extract shared _run_witnessed_trajectory from existing actual CPU qualification, rather than add another toy optimizer/runner. Existing reduced-width full-geometry CPU regression invokes the shared core and must pass both real architecture paths. Bind optimizer after model.to(device); recreate progressive engine with same controller, criterion and importance decay; fixed mask guard before witness hook. Check fixed mask after device transfer and every actual step, optimizer hooks and train/eval geometry, source/partition identity and progressive recruitment 4..13. Parameterize independent schedule witness by declared seed, retain all 255 integer evaluation count events in the private worker result rather than infer from floats. Existing CPU fixture drops counts before export and retains its prior evidence shape. CPU fixture is not a GPU qualification.

New m13b_d1a_fullwidth_worker.py composes the frozen H1a2 protocol, restricted snapshot load, reviewed candidate row/mask pins and real worker core. Preserve the admitted original manifest identity separately from the adapter witness digest. Full-width path checks source inventory before I/O, exact row pin before training, model-only full-width mask identity, and uses cuda:0 as the intended single assigned logical device. The public run_science_slot entry always rejects before I/O or CUDA. No launch CLI, authorized registry or actual full-width training is provided; private functions are implementation internals, not a security sandbox. Candidate pins are NOT independent attestation. Do not invoke private worker directly. New tests reject public dispatch and invalid pins and check the row adapter, without opening protected data. The existing actual CPU fixture tests exercise the shared execution core. CI must pass before claiming this refactor validated.

No actual GPU timing, process-tree watchdog, durable sealed observation custody, runtime/determinism qualification or full registry analysis is provided. In-process batch witness checks CPU iterator bytes, not independent GPU execution. Current per-step mask hashing and guards may incur substantial GPU synchronization; measure as part of a separately approved train-only qualification. No scientific outcomes returned to monitor; future supervisor must isolate private count events, raw errors and output artifacts from interim inspection. A full scientific worker cannot be enabled merely by setting a flag.

## 2. Seed exclusion policy candidate

Source review at base:
- H1a historical 0..9, H1a stability 101..103, rerun 201..210, class order 301..310, eval batch 401..410, old proposed 501..510. These are known groups, not exhaustive.
- D4 engineering seed 13, mask 17/18, diagnostic subset seeds 41+class_id (41..140). CPU model-only checks use 13/17 and fixed mask 20261026/20261027; fixed builder also uses reference initialization seed 1. Historical statistical/bootstrap and test fixture seeds must be inventoried as appropriate, including 1337 and 7331; inspect actual definitions and manual runs.
- training/continual.py seeds Python, Torch, NumPy and available CUDA; independently seeds CPU permutations by base + stage*10007 + epoch (zero-indexed stages 0..9 and epochs 0..19).
- prospective range [1000000,4294867295], 200 distinct variable offsets including zero; largest 90082; uint32 maximum derived 4294957377.
- Seed population function accepts explicitly reviewed historical integer values, including derived values from actual historical usage; reserves fixed mask values 20261026 and 20261027 even if omitted; excludes every candidate base b such that b+o equals a reserved value for any declared variable offset o. This is a conservative numerical exclusion rule proposed for review, not a frozen population. Fixed mask values themselves remain intentionally fixed in their own role across all trajectories. No assertion that future independently sampled base seeds have mutually disjoint derived streams, and no deduplication/rejection of IID duplicate draws. Base_at_ordinal implements deterministic rank mapping with range and record validation only; no RNG, draw, registry or authorization. Input completeness cannot be certified by arithmetic. Future source changes require reevaluating offsets and RNG semantics.

Owner-host inventory: first list candidate metadata files, no dataset/score reads. In the actual repo root run:
    
    git grep -l -i -E 'seed|manual_seed|randperm' -- src experiments tests docs || test "$?" -eq 1
    find "$HOME/.local/state/synaploom" -type f \( -iname '*manifest*.json' -o -iname '*seed*.json' -o -iname '*protocol*.json' -o -iname '*config*.json' \) -print

Review these paths locally with the owner, include manual runs, older checkout and other machines, reserve future engineering IDs before population freeze. Export only seed values, namespace/use, source path or evidence digest, and whether a record is actual or planned. Do not upload accuracy, logits, feature data, checkpoints or full result manifests. File-name screening is not exhaustive. Do not run any training or seed-sampling script for this inventory. If prior histories cannot be reconstructed, record unknowns and decide exclusions prospectively instead of silently marking complete.

## 3. Remaining gates

1. Review seed-only inventory and external witness/custody. Reverify final source inventory at actual future worker revision, not old admission commit.
2. Build real isolated supervisor, durable attempt journal, occupied GPU reservation, independently observed device release and sealed count result contract. Complete real registry closure and exact rational endpoint bridge before science.
3. Propose separately authorized train-only engineering qualification using existing engineering IDs and no protected eval. Measure full-width actual worker instrumentation and cleanup under the 30h cap; freeze watchdog margin only after evidence. No GPU execution now.
4. Freeze final protocol, approve seed draw separately, seal registry, obtain explicit science GO. Preserve n=360/720 trajectories, 8000 actual steps each, fixed-stake IUT, 300/120s timeout and zero retries. No interim outcome access. Cognitive Memory CM0 remains separate.

This PR makes no scientific claim and changes no approved experiment parameters.

## 4. Private history reconciliation · 2026-12-26

Keep one consolidated, seed-only JSON declaration outside the checkout. Preserve its sources and any gaps privately. Never supply outcome manifests. This generated example repeats known reservations.

```json
{"source":"generated example","complete":false,"epoch_bases":[13],"other_values":[20261026,20261027]}
```

Use `epoch_bases` for the H1a permutation schedule only. Expansion covers all 200 offsets even when the base lies below the prospective minimum. For other schedules list every raw and derived integer separately in `other_values`. Include reserved IDs. Use `complete: false` for missing records or uncertainty about manual runs and earlier hosts.

```bash
uv run --locked python experiments/scripts/m13b_d1a_history.py --seed-only-json /private/path/history.json
```

The command checks the tracked candidate digest, count and exclusion ranges before computing the union. The example reproduces 411 excluded bases and 4,293,866,885 candidates. A zero change in count can still change the record digest if new historical values fall outside the exclusion window. Compare both. The summary omits source text and raw IDs. Review the declaration separately before updating any proposed inventory. Even a declared complete history leaves the freeze, sampling and execution gates closed.

## 5. Deterministic ordinal rehearsal · 2026-12-27

The [supervisor contract](../../../src/synaploom/research/m13b_d1a_supervisor_contract.py) now maps an ordered list of exactly 360 supplied integer ranks through `registry_from_ordinals`. It reconstructs the population, checks the detached population digest and uses the existing rank function. Equality includes canonical bytes to reject numeric type drift. The 720 slots preserve draw indices, repeated values and 180 pairs in each execution order. Reversing rank order changes the detached registry digest for the boundary fixture.

The [tests](../../../tests/unit/test_m13b_d1a_seed_inventory.py) cycle through deterministic endpoints of every admissible interval. This is a mapping test. No entropy source, draw log or scientific registry was created. For a future separately approved transaction, freeze the executable, exclusions and population record first. Use one independent unbiased bounded draw per index with replacement, retain the original ordered ranks, recompute the full registry against the recorded digest, and commit all required non-outcome evidence before training. Never draw again on failure. The OS randomness transaction and scientific dispatch are still disabled.
