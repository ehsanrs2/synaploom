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
