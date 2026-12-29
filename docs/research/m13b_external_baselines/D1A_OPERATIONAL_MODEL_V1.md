# Prospective D4 operating model V1

On 2026-12-29 after ddbc1f1 and before freeze, selection or protected outcome access, the owner authorized monitored desktop sharing and accepted unintended overruns caused by exceptional system failures. Internal research only. This supersedes physical exclusivity and unconditional release guarantees in the earlier resource review. It grants neither D4 acceptance nor extra time. All design, custody, inference, population and no-retry requirements stand.

## A. Software rules

Hold the single local writer lock and a temporary logind sleep and idle block. Use one BOOTTIME origin before setup. Require the pinned RTX 3060 UUID, active display, no compute clients at baseline, and only baseline graphics identities (PID and start ticks) thereafter. Departures are allowed. A new graphics identity, graphics memory above baseline plus 512 MiB, unknown context, foreign compute client, identity drift, failed query, lost inhibitor, sample gap above 3 s or BOOTTIME minus monotonic change above 100 ms invalidates the run. Poll at nominal 1 s or faster during execution. Check again at admission and after release. Only the dedicated service worker may hold compute. Require empty compute inventory, reaping and empty or removed cgroup before proceeding. No unrelated process control or persistent settings.

Operational exclusions are conservative engineering choices, not hardware safety ratings. Require at least 8192 MiB free and utilization at most 40% at baseline, at least 2048 MiB free thereafter, temperature below 80 C throughout. During training record total utilization, do not infer interference from the worker's own busy time. Sustained idle load above 40% for three consecutive idle samples also stops admission. A display client can change activity between samples. Record private inventories, temperature, memory, utilization, times, first fault, release and terminal evidence. Report deviations without outcome fields.

Keep 300/120 s arm limits plus 10 s for shutdown and commit and separately reserve 10 s once for closure. Admit only if all fit the remaining 108000 s. Include setup, monitoring, release, closure and evidence writes. Stop at first fault, terminate only the owned service, prohibit retry and inference, preserve actual uncapped elapsed time and withhold all unresolved remaining budget pending reconciliation. Never treat withholding as measured consumption. Engineering ceiling 7200 s, 1576 s charged at adoption.

## B. Operating assumptions

The [earlier measurements](D1A_RTX3060_ENGINEERING_V1.md) include ordinary scheduling and driver costs. Observed release after owner loss was under 0.2 s, guarded service commit tails under 0.04 s. The cleanup allocation allows 8 s for termination and observation and 2 s for writes. The separate closure allocation must cover final publication. Neither is a maximum latency guarantee. Validate monitor overhead and full-size closure before acceptance. Apply identical rules to both arms.

## C. Exceptional failures

Forced suspension, driver or kernel stalls, power loss, hardware faults and blocked storage can prevent detection, timely release or writing evidence. Preserve uncertainty across restart. Any overrun or unverifiable completion invalidates confirmatory inference. This decision does not certify external independence or guarantee real-time behavior.
