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

## Integrated generated journal session · 2026-12-26

[Executable](https://github.com/ehsanrs2/synaploom/commit/27f26d7234261c8cbc80a4b380aac219d6c8ba9e) · launcher SHA-256 `8ba7d241b1a757f3b94162c851c727ab9ae22e9927b39869097ff910956de686` · package source inventory digest `6123d802c70d783a9056584d7f4cad3f816aa050dc286666dda95136e0ce0f4f`. Local audit matched both against the retained manifest. Same workstation and cu126 environment as above. This is generated engineering evidence only.

The command in the selected environment is `uv run --no-sync python -I experiments/scripts/m13b_d1a_generated_cuda.py --confirm-generated-session cuda:0`. Use only under separate engineering authorization after checking available budget, prior release and device occupancy. It launches four fresh systemd services in sequence. The CPU option `cpu` runs one pair with CUDA hidden. The supervisor uses one CLOCK_BOOTTIME origin through plan binding, services and closure. An engineering manifest fixes seed 13 outside the proposed science population. It cannot satisfy the 720-slot analysis contract.

The supervisor writes START before dispatch. Model execution waits for the supervisor to record the live PID and start ticks, matching cgroup and GPU compute ownership. After exit, verify process absence, group release and no GPU compute process before committing. After durable closure, replay controls, check the receipt and service links, then verify private payloads, common batch chain and both complete repeated payloads. The operator retains the local plaintext evidence. This verifies consistency within a trusted host.

| Arm | Ready | Generated core | Exit | Release observed | Through durable commit | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Progressive | 3,152 | 115,589 | 119,184 | 119,234 | 119,266 | 79,560,192 | 81,788,928 |
| Fixed | 2,383 | 53,311 | 56,085 | 56,123 | 56,152 | 91,853,824 | 115,343,360 |
| Fixed | 2,358 | 53,057 | 55,856 | 55,915 | 55,987 | 91,853,824 | 115,343,360 |
| Progressive | 2,391 | 113,860 | 116,692 | 116,743 | 116,792 | 79,560,192 | 81,788,928 |

Times are ms. Core is a duration including fixture creation, training, evaluation and validation. Other times are cumulative from each slot START. Session starts were at 262, 119,561, 175,745 and 231,766 ms. Durable close at 348,560 ms, verified report at 348,580 ms. All four released. The repeated payloads matched within each arm across the reversed schedule. Separate control-only verification checked timestamps, process identities, release file hashes and the code inventory. The command took 349.88 s including interpreter setup. Charge 350 s, bringing the engineering total to **771 / 7,200 s**, with **6,429 s** remaining. Zero scientific budget used. During the run 15-second samples reached 62 °C and 905 MiB total device use. These samples can miss peaks. No compute PID remained afterwards.

A prior generated CPU development pair closed at 168,740 ms and finished verification at 168,758 ms. That development build sampled the terminal worker clock after cleanup. The measured GPU revision samples exit separately, replays durable controls after closure and continues release checks even on manager errors. The earlier CPU times do not qualify the corrected build.

### Integrated timing sensitivity

Use the existing 10 s setup, closure and cleanup-margin scenarios. The four through-commit intervals sum to 348,197 ms. The envelope charges the full unassigned 383 ms plus 4 ms of rounding allowance on **every slot**. It combines each arm's largest exit and largest cleanup separately with another 1 ms allowance on cleanup. This intentionally overcounts the observed gaps. Prospective tails remain unknown.

```python
from experiments.scripts.m13b_d1a_timing_replay import ARMS, integrated_envelope, stress_table
p, f = ARMS
pair = integrated_envelope([(p, 119184, 119266), (f, 56085, 56152),
                            (f, 55856, 55987), (p, 116692, 116792)], occupied_ms=348580)
print(stress_table(pair))
print(stress_table({p: (124508, 124996), f: (57459, 57978)}))
```

| Uniform dilation | Integrated hours / attempts | Earlier slower exits with integrated overhead, hours / attempts |
|---|---|---|
| 1.00 | 17.6332 / 720 | 18.3030 / 720 |
| 1.25 | 22.0402 / 720 | 22.8774 / 720 |
| 1.50 | 26.4471 / 720 | 27.4518 / 720 |
| 1.70 | 29.9727 / 720 | 29.9881 / 694, reservation blocked |
| 1.71 | 29.9246 / 715, reservation blocked | 29.9906 / 690, reservation blocked |

At 1.50 with a forced timeout on fixed slot 718 or progressive slot 719 the integrated replay stops at 26.4097 or 26.4833 hours respectively. Neither permits inference. At 1.70 the integrated trace has only 98.44 s remaining. The slower historical exits reverse that feasibility decision. The second column of scenarios is a sensitivity calculation combining measurements from different builds. It is not a measured session. For 1.71 use `replay` with `stress_percent=171` and the same setup, margin and closure.

**D4 remains open.** Two repeated pairs from one warm session cannot establish a 720-service failure rate, reboot-cold behavior or a worst-case latency bound. The core measurement does not isolate individual training, evaluation and checking costs. No original data were used. Full registry custody, final executable and runtime identity, qualified margins, formal reviews and explicit scientific authorization remain necessary.

## Generated component profile · 2026-12-26

[Profiled executable](https://github.com/ehsanrs2/synaploom/commit/16ea867c1de586d842c9ab6ff05c1f6ea5aaffc3), launcher SHA-256 `742ea6280c946fa6ebb598cef548ab010c453b3562715cfac01e81369a721d25`, package inventory digest `26c565d023f24a08ac6474764417b6a71db6efceaa08470a2099295bbdf96a0f`. Same integrated generated session command and schedule as above. This second session measures the cost of the observer itself and final SGD momentum storage. No training policy, precision or mask guard changed.

| Arm | Train window | Eval window | Batch checks | Post-step checks | Count checks | Other core | Total core | Exit | Through commit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Progressive | 64.8609 | 0.9693 | 2.0768 | 0.0095 | 0.0051 | 46.3255 | 114.247 | 117.172 | 117.280 |
| Fixed | 27.4716 | 0.7587 | 2.0169 | 15.6013 | 0.0049 | 7.3645 | 53.218 | 56.144 | 56.227 |
| Fixed | 27.3323 | 0.7462 | 2.0263 | 15.5160 | 0.0049 | 7.2262 | 52.852 | 55.548 | 55.636 |
| Progressive | 64.8664 | 0.9597 | 2.0514 | 0.0089 | 0.0052 | 46.8744 | 114.766 | 117.431 | 117.508 |

Seconds of host wall time. Train runs from the validated batch until entry to the optimizer witness and includes the fixed mask guard. Eval runs between evaluation batch callbacks through entry to the exact count observer. The checks are separately timed callbacks. Other core is the residual including setup, work after optimizer callbacks, diagnostics, inter-batch and final checks. It is substantial, particularly on the progressive arm. Asynchronous operations can shift apparent costs between windows. These intervals cannot identify kernel time or net speedups from removing checks.

The extra post-step witness accounted for 29.32–29.36% of fixed core time and includes checks of mask identity, disabled weights and momentum. Keep these checks. Measured final momentum storage was 3,829,136 bytes for progressive and 4,688,904 for fixed in both runs, consistent with the [D2 ledger](D1A_D2_INTERNAL_RESOURCE_REVIEW_V1.md). Peak allocated and reserved bytes matched the previous table. GPU samples reached 62 °C and 889 MiB. Process release, durable replay and within-session repeat equality passed. Independent control-file inspection reproduced the launcher and inventory hashes and verified exit, release and terminal ordering. No comparison of private counts across builds.

Close took the occupied clock to 346.990 s and report verification to 347.013 s. The command took 348.32 s. Charge 349 s, bringing cumulative engineering usage to **1,120 / 7,200 s** with 6,080 s left. Keep the earlier timing sensitivity including slower observations. No scientific budget consumed. The fixed service exit of 56.144 s exceeds the previous integrated maximum of 56.085 s by 59 ms, so the earlier integrated table alone is not an envelope of all builds.

## D4 resource decision evidence · 2026-12-27

**Internal recommendation — keep the approved design and ceiling, hold scientific execution.** The most conservative measured-input scenario below fits at 1.50×, but this is not a guarantee or a qualified margin. No evidence yet warrants a smaller study.

After over six hours without a project GPU session, the fixed service ran first on [revision 788697b](https://github.com/ehsanrs2/synaploom/commit/788697b9f4a7db91e95de7e2309cac3a28c53200). The host had been up for nearly 11 hours, with no compute PID before launch. The display was active. This measures a fresh process after a gap in project use. The machine was not rebooted, caches were not cleared, and other usage during the gap was not observed. Use the existing isolated `--confirm-generated-gpu fixed_sparse_mlp` path. It lacks the integrated session's second durable writer, so retain the integrated overhead separately.

Observed ready 2,455 ms, core 55,977 ms, exit 58,848 ms, confirmed release 58,906 ms, occupied through close 58,926 ms. Post-step checks took 16.080 s. The command took 60.27 s. Charge 61 seconds. **Cumulative engineering charge 1,181 of 7,200 s, remaining 6,019 s.** No scientific draw, actual study outcome or protected input. Sampled temperature peaked at 59 °C.

### Combined stress scenario

Use the slowest observed exit across builds for each arm. Add its largest integrated post-exit tail plus 1 ms for rounding, then the worst unassigned integrated session residual of 387 ms to every slot. Thus progressive receives 124,508 + 109 + 387 = 125,004 ms and fixed receives 58,848 + 132 + 387 = 59,367 ms. This combines measurements from different services and charges some intervals repeatedly. It does not bound unobserved stalls or prove that protected inputs take the same time.

```python
from experiments.scripts.m13b_d1a_timing_replay import ARMS, stress_table
print(stress_table(dict(zip(ARMS, [(124508, 125004), (58848, 59367)]))))
```

[Independent ordered reservation test](../../../tests/unit/test_m13b_d1a_timing_replay.py) includes the alternating order and both late timeouts. As before, charge 10 s setup and 10 s final closure and reserve 10 s of cleanup beyond each worker cap. Each admission requires its entire reservation. An unstarted suffix invalidates the study.

| Dilation | Occupied hours | Started | Disposition |
|---|---:|---:|---|
| 1.00 | 18.4427 | 720 | fits replay |
| 1.25 | 23.0520 | 720 | fits replay |
| 1.50 | 27.6613 | 720 | fits replay |
| 1.62 | 29.8738 | 720 | fits replay |
| 1.63 | 29.9748 | 718 | blocked |
| 1.70 | 29.9558 | 688 | blocked |
| 1.50 with fixed timeout at index 718 | 27.6205 | 719 | stop, no inference |
| 1.50 with progressive timeout at index 719 | 27.6953 | 720 | stop, no inference |

Shorter time at 1.70 reflects earlier denial. The 1.62/1.63 transition is specific to this scenario. For a live study qualify the exact release and cleanup paths under failure, including supervisor loss and transient manager unavailability. Multiple waits in the error path can cumulatively exceed the illustrative 10 s. Keep explicit owner resource approval, final protocol and separate manual authorizations outstanding.

### Cleanup wait correction and fault observations

[Engineering revision](https://github.com/ehsanrs2/synaploom/commit/181264574c1e8287cc05dae806057926faf3be0c) shares one absolute BOOTTIME cutoff across manager, launcher, cgroup and GPU cleanup waits. Reserve the last 2 s of the illustrative 10 s for writing. At or beyond the wait cutoff mark release uncertain. A CPU simulation exhausted the 8 s as 3 + 2 + 2 + 1 and rejected release. Neither system calls, process scheduling nor storage are guaranteed to complete within these times.

Two generated, isolated services exercised the revised observation path with a separate-session child ignoring SIGTERM. Stop observed exit at 5,128 ms, release at 5,285 ms and durable close at 5,300 ms. Crash observed exit at 5,290 ms, release at 5,412 ms and close at 5,422 ms. Both observed two live GPU processes, verified termination and empty cgroups, and returned the expected manager status. No compute PID remained afterwards. Wall times were 6.63 and 6.84 s. Charge 14 s. **Cumulative 1,195 of 7,200 s, 6,005 s remaining.**

These tests intentionally trigger service stop and crash. They do not measure manager outage, host failure, power loss or a worst-case storage stall. The 2 s write allowance and 10 s overall margin are engineering choices only. Retain the final execution block.

### Supervisor loss on generated GPU work, 2026-12-27

At 4056868 an external harness launched the generated fixed_sparse_mlp probe on CUDA 12.6, driver 575.64.03, RTX 3060. It verified that the launch PID matched the durable owner, waited six seconds after observation, checked the sole GPU PID against the service identity and confirmed the worker completion record was absent. It sent SIGKILL only to its own launcher. BOOTTIME from prelaunch was 10.440 s at injection and 10.602 s when both cgroup removal and an empty compute PID list were observed. Service result signal 9. Generated directory a2d4819b42e24d20bb58ba93ac5edf3e retains start, guard, ready and observed only. Treat as interrupted and never resume. Wall 10.67 s rounded up to 11 s. **Engineering 1,206 of 7,200 s, 5,994 s remaining. Scientific 0 of 108,000 s.**

The worker's precise instruction at interruption was unobserved. Neither allocation-specific nor optimizer-specific fault coverage follows. The guard checks pidfd and BOOTTIME every 20 ms while runnable. It depends on a working user manager, unified writable service cgroup, scheduler, kernel and driver. Suspension, blocked tasks, simultaneous guard loss or delayed teardown can exceed measured latency. Relative systemd lifetime is a backup. The provisional 10 s margin remains unapproved.

### Explicit boundary faults on d57486c plus the opt-in test

Run tests/unit/test_d1a_live_cuda_loss.py one phase at a time with D1A_CUDA_LOSS set to allocated or optimizer in the local cu126 environment. A private copy of the guard launches a test shim. The launcher remains alive to witness release while a disposable process supplies the supervised pidfd identity. The shim hangs immediately after the allocation arithmetic check or on the first optimizer post-hook in generated fixed_sparse_mlp. The host checks both cgroup identities and exclusive compute PID before terminating the disposable owner. Times include observation of process disappearance, empty or removed cgroup and empty GPU PID list.

| Local evidence directory | Phase | Release latency | Command wall | Charge |
|---|---|---:|---:|---:|
| be7be099937a444dad050154159e5afc | allocated | 129.709377 ms | 4.18 s | 5 s |
| a0ab81bb77044ee38125f3a443178355 | optimizer | 143.109571 ms | 4.44 s | 5 s |

Both passed and retained blocked records. The test shortens the guard reservation to 30 s. It does not simulate a blocked kernel call or driver hang. **Engineering 1,216 / 7,200 s, 5,984 s remaining. Scientific 0 / 108,000 s.** No result supports expanding the resource ceiling.

Review identified a marker publication race. After switching to a hard link following the durable pending write and arranging owner termination before service wait on error, optimizer boundary 8004ce2ab9fa4396b07b1583480dc4f1 passed in 4.33 s wall, release observed at 186.095715 ms. Additional charge 5 s. **Engineering 1,221 / 7,200 s, 5,979 s remaining. Scientific 0 / 108,000 s.** The new launcher also binds the full reservation hash through observation and release. A separate CPU regression shifts origin and deadline together after closure and requires rejection.

### Guarded integrated session at 210264e, 2026-12-27

Generated ABBA session 5dac2dfe83de4549b7df1766d2d72a70 used the guarded user services and local journal. The CPU test suite ran concurrently. No protected data or draw. All four exits and releases verified and the post-closure repeat and exposure checks passed. Command wall 354.70 s. Charge 355 s including startup. **Engineering 1,576 / 7,200 s, 5,624 s remaining. Scientific 0 / 108,000 s.** No compute PID remained. Three-second device samples peaked at 60 °C, 45% utilization and 589 MiB in use across the device. These samples do not bound instantaneous peaks.

| Arm | Exit ms | Through durable commit ms |
|---|---:|---:|
| Progressive | 120063 | 120095 |
| Fixed | 56261 | 56291 |
| Fixed | 56655 | 56689 |
| Progressive | 120065 | 120094 |

Closure 353448 ms, through verification 353461 ms. Both exit and overhead components fall within the earlier combined stress inputs. The [ordered replay](../../../tests/unit/test_m13b_d1a_timing_replay.py) therefore retains the larger historical inputs. With a separate prospective 10 s closure reserve, baseline, 125% and 150% consume 66393.560, 82987.040 and 99580.520 s for 720 trajectories. At 170%, 688 start and 32 are withheld. Timeout injections at indices 718 and 719 at 150% stop without retry or inference.

**Admission correction.** Earlier replay charged closure at the end but did not reserve it before dispatch. In the first integrated session's 170% scenario, before the final slot 311883 ms remain (108000000 minus 107688117). This covers 310000 ms for the worker and cleanup but falls short of 320000 ms including closure. Revised replay stops at 719. Historical observations remain unchanged. The new generated transaction and integrated session reserve closure before START. Legacy standalone fixtures retain their V1 behavior. These provisional 10 s reserves cover distinct intervals. No OS bound on scheduling, driver release or durable storage has been established. D4 remains HOLD.

### 2026-12-30 Tehran · operational monitor qualification

[Operating assumptions](D1A_OPERATIONAL_MODEL_V1.md) recorded at dc86d20 before qualification. Read-only display and inhibitor test display-ouxn1un8 (4.46 s wall, five samples with six initial graphics identities) charged 5 s conservatively. Single generated guarded-cuda-v1 ABBA session at 318d090, launched on Dec 29 UTC, consumed 379654 ms internally and 384.36 s command wall including interpreter and setup. Charge 385 s. **Engineering 1966 / 7200 seconds, 5234 remaining. Scientific 0 / 108000 seconds.** No outstanding compute PID. Never reopen the consumed claim.

| Arm | Observed exit ms | Through commit ms |
|---|---:|---:|
| Progressive | 132003 | 132190 |
| Fixed | 58812 | 58993 |
| Fixed | 58677 | 58876 |
| Progressive | 127920 | 128105 |

486 private samples across four service identities. Maximum interval 0.954 s, device peak 61 C, minimum free 10854 MiB and sampled peak utilization 53%. No detected fault. Rechecked telemetry and accounting file commitments and per-service release flags. Closure at 379336 ms. A short run cannot establish performance under sustained heat or rule out activity between samples.

Reproduction with integrated_envelope on the four tuples and occupied_ms=379654 yields 1494 ms unassigned including rounding. Charge this on every slot. Take maxima of observed and prior worker exits and post-exit tails separately. Inputs for stress_table are (132003, 133685) and (58848, 60542). The extra 4.706 s process-level residual fits inside the single 10 s setup allowance. The replay includes separate 10 s cleanup and closure reserves. Neither is guaranteed.

| Stress | Started | Occupied seconds | Disposition |
|---|---:|---:|---|
| 100% | 720 | 69941.720 | fits replay |
| 125% | 720 | 87422.600 | fits replay |
| 150% | 720 | 104902.760 | fits replay |
| 170% | 653 | 107888.554 | reservation block |
| 150% timeout at index 718 | 719 | 104741.419 | invalid |
| 150% timeout at index 719 | 720 | 105012.232 | invalid |

These traces predate monitor transition locking, setup origin adjustment, terminal receipt and optimizer audit changes. They qualify monitored synthetic operation on the measured build only. No scientific inference.

## 2026-12-31 · Failed generated terminal qualification at f1e9627

The one-use terminal-pair-v1 stopped during the first START before READY or GO.
No scientific slots were dispatched. The guard exited 1. The contemporaneous
release flag was false. Eight samples showed the worker twice and an empty
final compute list, maximum gap 0.851 s, peak 46 C, minimum free 11228 MiB.
Later checks found no compute client or remaining unit cgroup. These observations
cannot certify the missing release. Preserve the blocked claim and deviation.

Two CUDA-hidden CPU probes agreed. With the same interpreter and four threads,
changing visibility from empty to 0 changed only torch_build_config among
the hashed fields. A monitored transient synthetic allocation independently
reproduced the worker digest before and after arithmetic. This mismatch suffices
to reject V1. Worker stderr was suppressed, so the exact exception is unknown.
No precise build-line difference was verified. The follow-up inspection stopped
at admission when display_active became Disabled. Preserve the display rule.

Charge 10 s for 9.12 s outer wall (5656 ms internal), 5 s for the 4.29 s
allocation diagnostic, 3 s conservatively for both visibility checks together
(2.9 s, no explicit tensor allocation), and 2 s for 1.41 s failed admission.
The standalone configuration comparison lacked continuous GPU telemetry.
It is diagnostic only. Total engineering 1986 of 7200 s. Science 0 of 108000 s.

The revised candidate binds both full inventory digests in the manifest and
rejects an unknown role or configuration. The separate role-bound-pair-v1
is reserved for checking these changes and durable return verification with
generated inputs. Require active display, normal host admission and an unused
namespace before starting. Never resume V1 or infer scientific acceptance.

## 2026-12-31 · Role-bound generated pair at aa79d4c

After display reactivation five baseline utilization observations ranged from
15 to 33 percent. The corrected service on the same RTX 3060 used a distinct
single-use role-bound-pair-v1 claim. No prior claim was reopened. Both
generated services returned with process_tree_released true. Final compute
inventory was empty. 243 samples, two identities, maximum gap 1.165 s, peak
61 C, minimum free 11122 MiB, peak utilization 52 percent, no monitor fault.

| Arm | READY ms | Worker end ms | Release ms | Through commit ms |
|---|---:|---:|---:|---:|
| Progressive | 2875 | 130440 | 130627 | 130652 |
| Fixed | 2611 | 58750 | 58913 | 58942 |

Detached observation 190664 ms. Terminal SHA-256
`50d3b18279ca19ae1c5754210ea7a37eaa6922973bd4f5909c8a138ab96889aa`.
Return verification succeeded with analysis disabled. Outer wall 192.01 s.
Charge 193 s. Engineering cumulative 2179/7200 s. Science 0/108000 s.

Residual 1070 ms stays below the earlier 1494 ms. Retain the earlier maximum
worker ends and fixed tail. Raise the progressive tail to 212 ms. Replaying
stress_table with (132003,133709) and (58848,60542) gives 69950.360,
87433.400 and 104915.720 s at 100, 125 and 150 percent. At 170 percent
admission stops after 653 starts. Forced timeouts at 718 and 719 at 150
percent both invalidate the run. These scenarios cannot bound sustained
slowdown, establish 720-service closure or validate scientific outcomes.

### Synthetic terminal scale check

With D1A_FULL_DISPATCH_CPU=1 the opt-in test_study_scale_terminal_replay
used 720 generated service windows, 143281 telemetry rows and a simulated
107460750 ms span. The verified index through detached replay took 0.648 s
on the owner CPU. The 11.96 s pytest invocation includes constructing the
fixture. This complements the earlier 1.363 s journal check. Neither measures
a combined worst case, service shutdown or sustained device occupancy.

## 2026-12-31 · Incremental production cost review

On c4b34a5 the restricted CPU collector confirmed both row layouts, the
feature and mask pins and a four-thread cu126 installation matching the
role-bound session. No protected score was accessed. The subsequent admission
adapter uses the same installation. In six CUDA-hidden CPU measurements,
verify_admission followed by _bind_study took 146.3–174.8 ms. This includes
checking the proposed V2 population and reconstructing the 720-slot registry
from a repeated fixed endpoint rank in disposable storage, source, device UUID,
launcher, guard and full runtime comparison. The observed worker-visible
inventory differs as documented above. CPU timings cannot bound driver latency.

Three fresh four-thread interpreter measurements from restricted snapshot
read through _bind_fullwidth_bundle, adapted digest and fullwidth_model_candidate
took 648.0, 558.8 and 564.3 ms. No optimizer, prediction or score. Each worker
already incurs process startup and one role check in the generated trace.
Allow an additional 250 ms per full admission at supervisor dispatch, worker
before allocation and worker after GO, plus 750 ms for snapshot and identity.
This 1500 ms allowance per slot is a sensitivity assumption. One-off setup
and final verification still use their separate reserves.

Add 1500 ms to both components of each prior stress_table input. For
(133503,135209) and (60348,62042) the 100/125/150 percent scenarios consume
71030.360/88783.400/106535.720 s across 720 starts. At 150 percent the slack
is 1464.280 s. At 170 percent admission blocks after 643 starts. Timeouts
in slots 718 and 719 at 150 percent yield invalid studies at 106369.843 and
106642.906 s. No additional GPU time charged. The 150 percent scenario
does not guarantee completion or estimate a probability.
