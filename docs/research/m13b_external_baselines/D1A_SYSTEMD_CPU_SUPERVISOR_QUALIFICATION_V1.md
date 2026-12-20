# D1-A systemd-backed CPU process-tree supervisor qualification V1

Status: **CPU_SYSTEMD_FIXTURE_EVIDENCE_REVIEW_PASS / SCIENCE_GPU_NO_GO**.

Base: merged PR #76, main commit `a943ca25632dc533c1814dd72f4186f91839fb54`.

## Purpose

Advance from the owner-host ad hoc watchdog probe to a repository-owned, repeatable, synthetic-only systemd service qualification. This is deliberately one slot and one fixed CPU process tree. It does not dispatch the 720-slot registry or the full-width worker.

## Exact fixture

- The supervisor creates a new evidence directory and holds an exclusive lock.
- It fsyncs a canonical manifest and START record **before** calling `systemd-run --user`. The unit name is already committed in START.
- systemd starts a fixed Python parent and one fixed child. Both ignore SIGTERM. The child calls `setsid()` through `start_new_session=True`, but remains in the service cgroup.
- The transient service is configured with `Type=exec`, `Restart=no`, `KillMode=control-group`, `KillSignal=SIGTERM`, `SendSIGKILL=yes`, `FinalKillSignal=SIGKILL`, `RuntimeMaxSec=4000ms`, `TimeoutStopSec=300ms`, `TimeoutStopFailureMode=terminate` (send `SIGTERM` first, then `FinalKillSignal=SIGKILL` after `TimeoutStopSec=300ms`), `Delegate=no`, `NotifyAccess=none`, and null standard streams.
- The supervisor records the systemd invocation ID, cgroup path and both PID/start-tick/session identities while the processes are alive.
- After timeout it requires `Result=timeout`, `ExecMainCode=2`, `ExecMainStatus=9`, an empty/removed cgroup subtree, and both exact process identities absent before recording terminal and close.
- If the supervisor is SIGKILLed after the durable running record, systemd should still terminate the live service at RuntimeMaxSec. The journal remains unclosed and inspection returns `UNCLOSED_BLOCKED`; no auto-repair or retry is allowed.

The 4000ms runtime and 300ms stop interval are **fixture-only settings**, not scientific timeout or cleanup-margin choices.

## Files

- `src/synaploom/research/m13b_d1a_systemd_cpu_supervisor.py`: fixed service command, read-only preflight, durable local fixture journal, cgroup and process-identity checks, read-only fail-closed inspection.
- `tests/unit/test_m13b_d1a_systemd_cpu_supervisor.py`: pure contract tests plus two opt-in owner-host tests (normal timeout and supervisor SIGKILL with a live process tree).
- `experiments/scripts/m13b_d1a_systemd_cpu_qualification.py`: explicit owner-host command for the normal timeout/tree-release fixture.

CI must not start transient services. The two live systemd tests require the explicit environment variable `SYNAPLOOM_RUN_SYSTEMD_CPU_QUALIFICATION=1`; otherwise they are skipped.

## Owner-host procedure

After this PR is merged and its exact-head CI passes, run on the admitted Ubuntu host:

```bash
mkdir -p "$HOME/.local/state/synaploom/systemd-cpu-qualification"
uv run --locked python experiments/scripts/m13b_d1a_systemd_cpu_qualification.py \\
  --confirm-cpu-only \\
  --output-root "$HOME/.local/state/synaploom/systemd-cpu-qualification/normal-$(date -u +%Y%m%dT%H%M%SZ)"
```

Then run both the normal and crash-recovery tests, preserving pytest's temporary evidence directory:

```bash
SYNAPLOOM_RUN_SYSTEMD_CPU_QUALIFICATION=1 \\
uv run --locked pytest -q tests/unit/test_m13b_d1a_systemd_cpu_supervisor.py \\
  --basetemp "$HOME/.local/state/synaploom/systemd-cpu-qualification/pytest-$(date -u +%Y%m%dT%H%M%SZ)"
```

Use a fresh output path each time. A failed/unclosed journal is evidence, not a retry token. Do not reuse its directory.

## Qualification boundary

A PASS would establish that this repository-owned fixed CPU fixture is terminated by the owner host's user-systemd cgroup policy, including a separately-sessioned child, and that the fixture supervisor does not resume after a live-worker supervisor crash.

It would **not** establish:

- GPU context/device release, CUDA teardown, or GPU lease correctness;
- a secure boundary against hostile same-UID workers or cgroup escape;
- full 720-slot orchestration or 30-hour occupied-budget enforcement;
- actual full-width worker dispatch, protected-data access, seed draw, training or score custody;
- independent witness authentication, encrypted outcome custody, anti-rollback, or power-loss guarantees;
- a qualified real-worker cleanup/commit margin.

Local hash chaining is only a consistency check. The owner-host process observations are not an independent custodian's attestation. No cleanup margin is inferred from the 4s/300ms fixture. Science dispatch remains disabled.

## Next gates

1. Completed: owner-host run of the repository-owned CPU fixture and live-worker supervisor-SIGKILL test; owner-supplied evidence reviewed below.
2. Owner approved trusted local outcome custody (see [decision V1](D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md)); qualify private local output and closure-gated analysis without claiming independent custody.
3. Compose real durable START/terminal/local custody interfaces and review/commit source, seed-population, mask, data-membership and optimizer/evaluator evidence.
4. Separately qualify GPU process/context release and the global occupied-time reservation on the owner host.
5. Independent D2/D3 review, D4 budget closure, final protocol freeze and a separate explicit manual science GO.

No GPU, training, protected data, scientific seed draw or score access is performed by this PR.

## Owner-host evidence review — 2026-12-20

**Disposition: CPU_SYSTEMD_FIXTURE_EVIDENCE_REVIEW_PASS / SCIENCE_GPU_NO_GO.** PR #78 merged at `f1ef06e71d2067443daf60b23ac24725542f2a07`; exact PR-head CI #48048043323 and merged-main CI #50586246017 both succeeded. The owner reported a clean checkout pinned to this commit, Python 3.11.15, pytest 9.1.1 and unchanged uv.lock SHA-256 `edab5e935905569a33390d13a0b2535a2976cf3ab5a1b6e2f4b331bb0d87525a`. The first invocation stopped before dispatch because uv 0.13.13 did not meet the project's >=0.12.0,<0.13 requirement. Successful CPU-only execution used the existing .venv interpreter directly with CUDA_VISIBLE_DEVICES empty, PYTHONPATH set to src, no dependency synchronization and no lockfile modification; this was not a fresh uv --locked environment verification.

Owner-supplied archive `synaploom-systemd-cpu-evidence-20261220T053722Z.tar.gz`: 2,630 bytes, SHA-256 `ff606f1fb8b9501ade905c6595d2d3295c8e44f71fdc4377079022592109348e`. Read all 31 regular, uniquely named members without executing archive contents or extracting paths. Recomputed canonical JSON bytes and each previous_sha256 link in both complete journals and the partial crash journal. Verified distinct service/invocation identities, monotonic journal observations, parent/child separate sessions and exact matching child/ready process markers; matched crash supervisor-ready marker byte-for-byte to the RUNNING record. The original archive remains with the owner; do not commit its raw contents.

| Evidence | Owner-host result / reviewed record | SHA-256 of last durable record | Observed time |
|---|---|---|---:|
| Explicit normal command | TIMEOUT_TREE_RELEASE_PASS | `ead0f2c772c7f46e20da57fe67ee7817216ea6750541c81143fc1a497471c639` | 4385 ms close |
| pytest normal timeout | TIMEOUT_TREE_RELEASE_PASS | `e514c580893559328e52be458f9f153e0950637042eee1bc7916c81e0143ef14` | 4365 ms close |
| pytest live-supervisor SIGKILL | valid START/RUNNING prefix, deliberately no terminal or close | `6d9a74876a980211926ba356074b3a224c3a8150d0354028c0ccb35e17b441a4` | 67 ms running observation only |

Both normal terminal records report Result=timeout, ExecMainCode=2, ExecMainStatus=9, ActiveState=failed, tree release verified, cgroup empty or removed, and both observed identities absent. The manual report's close digest, unit and invocation match the files. Preflight READY. The archived pytest log reports **7 passed in 10.12s, no skips**; the exact merged test source requires systemd timeout/SIGKILL, tree release, UNCLOSED_BLOCKED and retry_allowed=False after supervisor crash, so acceptance of that test is supported by the owner log. The crash journal intentionally contains no terminal observation, and neither its partial chain nor a successful local pytest log independently proves the live systemd state. The archived deliberately malformed START and minimal unclosed START fixtures also match their intended test shapes.

The evidence review checks consistency of owner-supplied bytes and comparison to the exact merged contract; it is not an authenticated host/runtime attestation, independent custodian receipt, power-loss/reboot qualification, or a new live execution. Fixture timing is not a scientific cleanup/commit margin. No GPU execution, training, protected data access or scientific seed draw is reported. The approved D1/D3/D4 design and science permission remain unchanged.
