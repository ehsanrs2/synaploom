# D1-A · RTX 3060 generated engineering qualification

**Scope.** The 2026-12-26 owner authorization covers up to two cumulative GPU-hours of local generated engineering. No scientific draws, protected input, score analysis or protocol freeze. This probe runs one fixed service per invocation. An operator must account for cumulative usage across processes and failed attempts. Do not run it as a science supervisor.

## Reproduction

Use the [workstation inventory](../../../PROJECT_STATE.md) and a separate project environment. The public torch version is lock-matched. Its CUDA 12.6 binaries and transitive dependencies differ from the default CUDA 13 stack. These commands describe that selection. The tested setup used verified local NVIDIA wheels for installation. Keep any runtime identity record outside the executable revision.

```bash
uv lock --check
export UV_PROJECT_ENVIRONMENT="$PWD/.git/cu126"
uv venv --python 3.11 "$UV_PROJECT_ENVIRONMENT"
uv export --locked --only-group dev --no-hashes --output-file .git/dev.txt
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --torch-backend cu126 'torch==2.14.1' -r .git/dev.txt
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps -e .
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
```

Only with separate engineering permission and sufficient remaining time, use `uv run --no-sync python -I experiments/scripts/m13b_d1a_generated_cuda.py --confirm-generated-gpu allocate`. Inspect the release result before each next case. Supported cases are `allocate`, `stop`, `crash`, `progressive_reserve` and `fixed_sparse_mlp`. Do not retry an interrupted session. Use a new engineering ID for a revised check. The operator must stop on uncertainty about a previous release.

## Controls and limits

The observer runs outside each transient user service. A fresh private directory holds durable records under the owner's state root. Start precedes launch. Match the ready process identities, service cgroup and live NVIDIA compute PIDs before acknowledging ownership. At exit require disappearance of the original PID/start-tick pairs, empty or removed cgroup and no remaining GPU compute process. This measures a local engineering path on one device. It does not attest the host or prove absence of all driver allocations.

- Allocation exercises a deterministic 128-square matrix product and synchronization. Stop and crash start a second CUDA process in a separate session with SIGTERM ignored. The observer waits for its marker. Manual stop must report a timed-out child cleanup with parent SIGTERM. Crash must report the induced parent exit 73. A missing or unexpected manager status fails the probe.
- Each training service uses the generated **CPU probe's synthetic data**, engineering seed 13, full H1a2 geometry and witness, deterministic PyTorch algorithms, CUBLAS workspace `:4096:8`, four CPU threads, no restart and null service streams. Both arms run in fresh processes. Worker timings include fixture creation, training, checks and evaluation. Occupied time runs from just before durable start through durable close. It excludes interpreter setup of the observer and its preflight. Record command wall time separately. Never substitute these measurements for complete science timing.
- Generated count events stay in a private file. The worker validates its full envelope. The control side checks file integrity and reports time, memory and status only. A successful probe does not grant any access to a partially complete scientific study. The isolated probe uses no scientific registry. Live integration with the one-clock multi-slot journal, frozen snapshot, full final closure and adverse timing replay remains separate.

## 2026-12-26 observed engineering evidence

Executable content in [#86](https://github.com/ehsanrs2/synaploom/pull/86) at `cbfe8de75ef27d8a14e97caff4138238092c7446`. The initial allocation and failed stop preceded the exit-status fix. The training source was unchanged through both repeats. The first pair ran in progressive/fixed order and the second in fixed/progressive order. All four processes started fresh. The host and caches were already warm from the allocation checks. There is no reboot-cold estimate.

| Case | Service through close, ms | Command wall, whole s | Disposition |
|---|---:|---:|---|
| Allocate | 6,379 | 8 | Matrix arithmetic and release passed |
| Stop, initial classifier | blocked at 5,418 | 7 | Nonzero launcher exit rejected, both processes released |
| Stop, revised classifier | 5,305 | 6 | Manager timeout, parent SIGTERM and full release verified |
| Crash | 5,357 | 7 | Exit 73 and full release verified |
| Progressive 1 | 121,394 | 123 | Complete |
| Fixed 1 | 57,494 | 58 | Complete |
| Fixed 2 | 56,931 | 59 | Complete |
| Progressive 2 | 124,550 | 126 | Complete |

| Case | Core ms | Worker end ms from start | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|---:|
| Progressive 1 | 118,654 | 121,359 | 79,560,192 | 81,788,928 |
| Fixed 1 | 54,776 | 57,459 | 91,853,824 | 115,343,360 |
| Fixed 2 | 54,257 | 56,898 | 91,853,824 | 115,343,360 |
| Progressive 2 | 121,725 | 124,508 | 79,560,192 | 81,788,928 |

Peaks are from the torch allocator. Across 83 samples about five seconds apart during the trajectories and following tests, device-wide usage was 581–1,078 MiB, GPU temperature 38–60 °C, sampled GPU utilization 0–47%, highest sampled thermal zone 86 °C, minimum available RAM 53.3 GiB and minimum free checkout space 18.9 GiB. Desktop graphics and a background system update were active. These sampled values can miss peaks.

The private file digest matched its worker commitment for all four complete sessions. The two private payloads for each arm hashed identically, including all counts, initial/final states and batch chains. This is one repeat per arm on engineering ID 13. It cannot establish seed-wide determinism. No raw results or private hashes are published.

All 55 tests in the five previously CUDA-skipping modules passed under cu126, including the 26 skipped in CPU validation. A preliminary name filter selected 25 cases. These two commands took 7 and 10 whole seconds. All ten GPU command windows together measured 411 whole seconds. Charge **421 seconds** including one extra second per command for timestamp quantization. Remaining engineering authorization is at most **6,779 seconds**. No scientific budget used.

## Conditional timing replay

Use the [replay helper](../../../experiments/scripts/m13b_d1a_timing_replay.py) on CPU. Select the slower observed service per arm. The 10 s initialization, 10 s final closure and 10 s per-attempt cleanup reservation are engineering scenarios. Actual release tails, storage, setup and checkpoints for a full study remain unknown.

```python
from experiments.scripts.m13b_d1a_timing_replay import stress_table
print(stress_table({"progressive_reserve": (124508, 124550),
                    "fixed_sparse_mlp": (57459, 57494)}))
```

| Uniform dilation | Forced timeout index, zero-based | Occupied hours | Attempts | Result |
|---|---|---:|---:|---|
| 1.00 | none | 18.2100 | 720 | fits replay |
| 1.25 | none | 22.7612 | 720 | fits replay |
| 1.50 | none | 27.3123 | 720 | fits replay |
| 1.70 | none | 29.9217 | 696 | reservation blocks next slot |
| 1.50 | 718, fixed | 27.2725 | 719 | timeout, no inference |
| 1.50 | 719, progressive | 27.3465 | 720 | timeout, no inference |

The schedule rechecks each full worker deadline plus margin before launch, charges actual elapsed intervals on success, and charges the entire reservation on an induced timeout. The 1.70 scenario is a counterexample to unconditional feasibility. These are deterministic sensitivity cases, without a probability model or upper confidence guarantee. D4 remains open. No changes to sample size, precision, geometry, deadlines or scientific budget are justified.
