# D1-A owner-host CPU process-tree watchdog qualification V1

Date: 2026-12-08. Result: PASS for the exact CPU-only process-tree termination scenario; NOT a GPU-release qualification.

## Host capability evidence supplied by owner

- Kernel 6.11.0-29-generic
- systemd 255 (255.4-1ubuntu8.18)
- cgroup2fs; controllers: cpuset cpu io memory hugetlb pids rdma misc
- user manager running; Linger=yes; session active
- /usr/bin/systemd-run available
- CLOCK_BOOTTIME available
- OpenSSL available; `age` not found in PATH (not a blocker for this process test)

## Owner-host test record

Evidence directory on owner host:
`/home/ai/.local/state/synaploom/watchdog-qualification/130551-11934308559145`

Unit: `synaploom-watchdog-probe-130551-11934308559145.service`

Two process identities were observed inside the same service cgroup:
- Parent PID 130553, start_ticks 1193432
- Child PID 130554, start_ticks 1193435

The child was started in a new session, but remained inside the service cgroup. Both deliberately ignored SIGTERM. systemd reported:
- Result=timeout
- ExecMainCode=2 (terminated by signal)
- ExecMainStatus=9 (SIGKILL)
- ActiveState=failed, SubState=failed (expected terminal state for deliberate timeout)
- ControlGroup property empty after unit teardown; owner-side check reported cgroup empty or removed.
- Both observed process identities were absent after termination.
- systemd-run launcher exit code 1 (expected because the transient unit deliberately timed out).
- End-to-end elapsed time 6.486 seconds.

The test was explicitly marked science_executable=false, gpu_executed=false, training_executed=false.

## What this establishes

On this owner host, for this probe's transient user service, KillMode=control-group and timeout escalation successfully terminated the main process and a child process even though both ignored SIGTERM and the child used a separate session. The observed cgroup was empty or removed afterward.

This is stronger than a direct-child-only fixture. It supports choosing cgroup-scoped termination for a future worker service.

## What this does not establish

- GPU context/device release or CUDA process teardown
- escape-resistant isolation against a hostile/same-UID worker
- supervisor crash/restart recovery or host reboot recovery
- durable START/terminal journal integration with real worker
- encrypted independent result custody or no interim score visibility
- full 720-slot schedule, 30-hour occupied budget, 300/120s timeouts
- measured real-worker cleanup/commit margin

The 6.486s end-to-end probe includes launch, 5s runtime timeout, escalation, process disappearance and observation. It is not a qualified cleanup margin. Do not reuse 1.486s or any other derived remainder as the scientific cleanup reservation.

## Contract hardening made after review

- Every terminal record, including failed/timed-out slots, must commit within the declared cleanup/commit reservation. A failed worker may stop after its worker deadline, but the terminal commit must still meet the slot's terminal-commit deadline.
- Successful COMPLETE requires worker_end within the worker deadline.
- A session closed after the 30-hour cap must be labelled BUDGET_EXHAUSTED, never relabelled as an ordinary worker failure or successful completion.
- Added tests for timeout cleanup window, late terminal commit and explicit global budget overrun.

No GPU run, training, scientific seed draw, feature access, or scientific result access was performed. PR #76 remains a contract-only change. Science dispatch remains disabled.
