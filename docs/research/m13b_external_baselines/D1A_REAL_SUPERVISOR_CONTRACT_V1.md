# D1-A real supervisor contract V1

Status: REAL_SUPERVISOR_CONTRACT_PREPARED / SCIENCE_GPU_NO_GO. Base e1add1056d6a75939612bf01695b22807f71fab3 (PR #75 merged; exact-head CI #47522565078 SUCCESS; merged-main CI #47523834961 initially in progress).

## Scope

Replace the artificial slot identity/control-plane assumptions with the contract for actual M1.3b slots. No launcher, seed draw, protected feature read, GPU run, or scientific score read. The full-width worker and supervisor public dispatch remain unconditionally disabled. The new module checks externally supplied declarations, not physical process termination.

- Bind 360 supplied base values to the prospective population digest, retaining duplicates, with 720 distinct indexed slots and alternating arm order. Require detached registry digest. No RNG. Population and actual draw transaction not frozen/authenticated.
- Reserve 300000 ms for progressive and 120000 ms for fixed plus an explicit qualified cleanup-and-durable-commit margin. Use one occupied-session origin, proposed Linux CLOCK_BOOTTIME to count suspend as occupied time. No default scientific margin. Reject late success, missing opaque sealed outcome digest, missing external release evidence commitment, overlap, order drift, retry, and execution after failure. Record observer commit time AFTER terminal durability, not before fsync. Verify closure against detached digest; even a complete declared prefix returns analysis_authorized=false and gpu_release_verified=false. No actual durable I/O in this validator; the existing journal primitives must be adapted to real START/terminal records (including dangling START and closure after fsync) before dispatch.
- Proposed external manager: dedicated transient systemd service per slot, Type=exec, bounded startup + runtime, Restart=no, KillMode=control-group, explicit final SIGKILL, bounded stop, Delegate=no, NotifyAccess=none, no raw stdout/stderr. These are configuration properties, not execution commands. RuntimeMaxSec is a backup watchdog, not the global occupied-time deadline; start/manager RPC delays, termination, filesystem sync, OS suspend and GPU release need external accounting. The trusted external supervisor must enforce absolute BOOTTIME deadlines, exclusive GPU lease/reservation and fail closed on manager/observer failure. Do not equate unit exit or PID death with GPU release. A separate observer must check cgroup subtree empty (or independently established removal), reaping, assigned physical GPU UUID and actual process/context release; bind evidence to unit invocation, host boot, slot and timestamps. Unknown release blocks all subsequent slots; no reset or retry. A user manager is not a security sandbox against same-UID modification/cgroup escape; qualify manager ownership, worker account permissions, no escape, and external lease. Shared display contexts require predeclared handling; never infer GPU release from zero memory or one PID alone.
- Outcome custody: public journal accepts ciphertext digest only, with no count or loss fields. Actual encryption/key custody is NOT implemented. Before dispatch, worker must write bounded encrypted count/evidence envelope directly to independent custodian (public-key recipient, private key unavailable to monitor/worker operator), no plaintext output/log/core dumps; independently retain detached journal/registry commitments. Post-closure validate all 720 observations, actual counts, source, arm, slot and pair batch identity before exact rational IUT. A hash of plaintext is not encryption. No analysis from this revision.

References: https://www.freedesktop.org/software/systemd/man/256/systemd.service.html ; https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html ; https://docs.kernel.org/admin-guide/cgroup-v2.html . Host compatibility and release latency have not been tested.

## Host readiness (read-only)

Run without starting units, changing system configuration, or querying/initializing GPU:

    uname -r
    systemd --version | head -n 1
    stat -fc %T /sys/fs/cgroup
    cat /proc/self/cgroup
    test -r /sys/fs/cgroup/cgroup.controllers && cat /sys/fs/cgroup/cgroup.controllers
    systemctl --user show --property=Version --property=SystemState
    loginctl show-user "$(id -un)" -p Linger -p State
    command -v systemd-run
    command -v age || true
    command -v openssl || true
    python3 -c 'import time; print("CLOCK_BOOTTIME",hasattr(time,"CLOCK_BOOTTIME"))'

No sudo, no start/kill commands, no GPU execution. This does not qualify manager-side timeout semantics or key custody; it identifies prerequisites. Subsequent isolated engineering qualification requires separate authorization for any GPU activity; actual cleanup margin remains unfixed. No hardware reset.

## Seed history and next dependency

Owner supplied a seed-only excerpt (Issue #29 comment 7438445435). All 60 reported numeric values <=7331, includes counters, not all true seed IDs. Known derived historical values under current offset formula below 1m. Two fixed mask reservations remove 210 distinct bases; candidate population 4,293,867,086. Owner has not yet declared absence of other high-range manual/other-host uses; merging PR #75 is not such a declaration. Preserve candidate status until reviewed completeness and future engineering reservations are agreed. No draw.

Next: host capability evidence, choose/qualify manager and independent custodian, actual durable real supervisor/worker transport with no score exposure, separate train-only GPU cost/cleanup qualification and final protocol approval. Approved n=360, fixed-stake IUT, 30h cap, 300/120s timeouts, no retry unchanged. Cognitive Memory stays separate.

## Prospective owner-local custody amendment — 2026-12-20

The historical proposed independent human/key-custody and external encrypted outcome transport in this document are superseded for future design by [D1A_OWNER_LOCAL_CUSTODY_DECISION_V1](D1A_OWNER_LOCAL_CUSTODY_DECISION_V1.md). The owner trusts the existing host and agrees to no interim outcome inspection or design adjustment. A real-local implementation must retain outcome-artifact digests and complete ordered durable accounting without claiming independent authentication or cryptographic blinding. V1 code and its denial flags are unchanged; this amendment does not qualify or enable any dispatch, analysis, seed draw or GPU use. GPU-release observation, occupied-budget limits, fail-closed behavior and final separate GO remain required.
