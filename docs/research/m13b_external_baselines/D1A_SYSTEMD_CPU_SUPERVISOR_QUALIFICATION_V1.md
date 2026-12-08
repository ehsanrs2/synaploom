# D1-A systemd-backed CPU process-tree supervisor qualification V1

Status: **ENGINEERING_FIXTURE_PREPARED / OWNER_HOST_RUN_PENDING / SCIENCE_GPU_NO_GO**.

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

1. Owner-host run of the repository-owned CPU fixture and live-worker supervisor-SIGKILL test.
2. Select and qualify a genuinely independent result custodian and public-key encryption/transport; no plaintext scores to the supervisor/operator.
3. Compose real durable START/terminal/custody interfaces only after source, seed-population, mask, data-membership and optimizer/evaluator evidence are independently admitted.
4. Separately qualify GPU process/context release and the global occupied-time reservation on the owner host.
5. Independent D2/D3 review, D4 budget closure, final protocol freeze and a separate explicit manual science GO.

No GPU, training, protected data, scientific seed draw or score access is performed by this PR.
