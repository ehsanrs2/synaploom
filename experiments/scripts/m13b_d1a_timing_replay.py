"""Generated service trace sensitivity only. No registry sampling."""
from synaploom.research.m13b_d1a_runner_control_cpu import (
    ARMS, LIMIT_MS, TIMEOUT_MS, synthetic_registry,
)
from synaploom.research.m13b_d1a_supervisor_contract import slot_deadlines


def replay(traces, *, setup_ms, margin_ms, close_ms, stress_percent=100, timeout_at=None):
    """Each input pair is (worker end, occupied through cleanup) in integer ms."""
    slots = synthetic_registry()
    if (type(traces) is not list or len(traces) != len(slots)
            or any(type(t) is not int or t < 0 for t in (setup_ms, close_ms))
            or type(stress_percent) is not int or stress_percent < 100
            or (timeout_at is not None and
                (type(timeout_at) is not int or not 0 <= timeout_at < len(slots)))):
        raise ValueError("invalid timing scenario")
    slot_deadlines(ARMS[0], start_ms=0, cleanup_commit_margin_ms=margin_ms)
    for end, occupied in traces:
        if type(end) is not int or type(occupied) is not int or not 0 < end <= occupied:
            raise ValueError("invalid trace")
    elapsed, attempts = setup_ms, 0
    reason = "REPLAY_FITS"
    for i, (slot, (end, occupied)) in enumerate(zip(slots, traces)):
        arm = slot["arm"]
        if elapsed + TIMEOUT_MS[arm] + margin_ms > LIMIT_MS:
            reason = "RESERVATION_BLOCK"
            break
        deadlines = slot_deadlines(arm, start_ms=elapsed, cleanup_commit_margin_ms=margin_ms)
        attempts += 1
        work = (end * stress_percent + 99) // 100
        cleanup = ((occupied - end) * stress_percent + 99) // 100
        if timeout_at == i or elapsed + work > deadlines["worker_deadline_ms"]:
            elapsed = deadlines["worker_deadline_ms"] + margin_ms
            reason = "TIMEOUT"
            break
        elapsed += work + cleanup
        if elapsed > deadlines["terminal_commit_deadline_ms"]:
            reason = "LATE_COMMIT"
            break
    elapsed += close_ms
    return dict(status="BUDGET_EXHAUSTED" if elapsed > LIMIT_MS else reason,
                occupied_ms=elapsed, attempts=attempts, not_started=len(slots) - attempts,
                science_executable=False)


def stress_table(pair):
    """Illustrative 10 s setup, stop reservation and final close. No approved margin."""
    traces = [pair[slot["arm"]] for slot in synthetic_registry()]
    return [dict(stress_percent=pct, timeout_at=timeout, **replay(
        traces, setup_ms=10000, margin_ms=10000, close_ms=10000,
        stress_percent=pct, timeout_at=timeout))
        for pct, timeout in ((100, None), (125, None), (150, None),
                             (170, None), (150, 718), (150, 719))]
