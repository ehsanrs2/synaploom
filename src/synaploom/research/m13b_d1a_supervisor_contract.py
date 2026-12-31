"""Real-slot supervisor contract, not an execution authorization or launcher.

Bind a future externally committed IID registry, verify occupied-time accounting
and accept only opaque outcome/custody commitments. No RNG, device access,
subprocess execution, feature reads or score reads. Records are declarations;
a trusted supervisor and independent release/custody witness must produce them.
"""
from __future__ import annotations

from synaploom.research.m13b_d1a_runner_control_cpu import (
    ARMS, LIMIT_MS, N, TIMEOUT_MS, digest,
)
from synaploom.research.m13b_d1a_seed_population import checked_population, _map_ordinal

KIND = "M13B_D1A_REAL_SUPERVISOR_CONTRACT_V1"
FAILURES = ("FAILED", "TIMEOUT", "INTERRUPTED", "INVALID", "UNKNOWN_RELEASE")


def _sha(value):
    return (type(value) is str and len(value)==64
            and all(c in "0123456789abcdef" for c in value))


def _int(value, minimum=0):
    return type(value) is int and minimum<=value<=2**63-1


def registry_from_ordinals(ordinals, *, population, expected_population_sha256):
    """Deterministic audit of 360 supplied ranks. No entropy source or draw."""
    reviewed = checked_population(population)
    if (not _sha(expected_population_sha256)
            or reviewed["record_sha256"] != expected_population_sha256):
        raise ValueError("detached population mismatch")
    if type(ordinals) is not list or len(ordinals) != N:
        raise ValueError("expected exactly 360 supplied ordinals")
    return _registry([_map_ordinal(reviewed, rank) for rank in ordinals], reviewed)


def registry_candidate(draws: list[int], population: dict) -> dict:
    """Bind already-supplied values, never sample. Duplicates are retained.

    Population is still prospective; this does NOT freeze it or authenticate
    the RNG transaction. Only the future custodian supplies actual draws.
    """
    return _registry(draws, checked_population(population))


def _registry(draws, population):
    if type(draws) is not list or len(draws)!=N:
        raise ValueError("expected exactly 360 supplied draw values")
    excluded=set(population["excluded_base_values"])
    if any(type(s) is not int or not population["minimum"]<=s<=population["maximum"]
           or s in excluded for s in draws):
        raise ValueError("draw outside candidate population")
    slots=[{"slot_id":f"draw-{i:03d}-{arm}","draw_index":i,"seed":s,
            "arm":arm,"order":"O0"}
           for i,s in enumerate(draws)
           for arm in (ARMS if i%2==0 else ARMS[::-1])]
    return {"kind":KIND,"population_sha256":population["record_sha256"],
            "slots":slots,"science_executable":False}


def bind_registry(registry, *, population, expected_registry_sha256):
    """Check all identities and ordered pairs against a detached commitment."""
    if type(registry) is not dict or type(registry.get("slots")) is not list:
        raise ValueError("missing registry")
    slots=registry["slots"]
    if len(slots)!=2*N or any(type(s) is not dict for s in slots):
        raise ValueError("wrong registry geometry")
    draws=[s.get("seed") for s in slots[::2]]
    expected=registry_candidate(draws,population)
    if (digest(registry)!=digest(expected) or not _sha(expected_registry_sha256)
            or digest(expected)!=expected_registry_sha256):
        raise ValueError("registry order or detached digest mismatch")
    return expected["slots"]


def _margin(value):
    # No default. Actual margin must come from separately qualified evidence.
    if not _int(value,1) or value>=LIMIT_MS-max(TIMEOUT_MS.values()):
        raise ValueError("explicit bounded cleanup/commit margin required")
    return value


def _close_reserve(value):
    # Zero preserves legacy declarations that predate a separate closing reserve.
    if not _int(value) or value >= LIMIT_MS:
        raise ValueError("invalid closure reserve")
    return value


def _reserve_fields(value):
    """Leave V1 declarations byte-identical when no reserve was specified."""
    return {"close_reserve_ms": value} if _close_reserve(value) else {}


def slot_deadlines(arm, *, start_ms, cleanup_commit_margin_ms, close_reserve_ms=0):
    """Elapsed milliseconds from the single occupied-session CLOCK_BOOTTIME origin."""
    margin=_margin(cleanup_commit_margin_ms)
    if arm not in ARMS or not _int(start_ms):
        raise ValueError("invalid arm or occupied timestamp")
    deadline=start_ms+TIMEOUT_MS[arm]
    if deadline+margin+_close_reserve(close_reserve_ms)>LIMIT_MS:
        raise ValueError("insufficient remaining occupied budget")
    return {"worker_deadline_ms":deadline,"terminal_commit_deadline_ms":deadline+margin}


def systemd_service_properties(arm, *, startup_ms, stop_ms,
                               cleanup_commit_margin_ms):
    """Candidate manager-side backup deadline and full-cgroup termination.

    Type=exec: startup bound + runtime bound <= slot timeout. Parent/external
    observer must enforce absolute BOOTTIME deadlines too; these properties
    alone are NOT a hard GPU-release or global budget guarantee.
    """
    margin=_margin(cleanup_commit_margin_ms)
    if (arm not in ARMS or not _int(startup_ms,1) or not _int(stop_ms,1)
            or startup_ms>=TIMEOUT_MS[arm] or stop_ms>=margin):
        raise ValueError("startup/stop outside qualified reservation")
    return {
        "Type":"exec","Restart":"no","KillMode":"control-group",
        "KillSignal":"SIGTERM","SendSIGKILL":"yes","FinalKillSignal":"SIGKILL",
        "TimeoutStartSec":f"{startup_ms}ms",
        "RuntimeMaxSec":f"{TIMEOUT_MS[arm]-startup_ms}ms",
        "TimeoutStopSec":f"{stop_ms}ms",
        "TimeoutStopFailureMode":"terminate",
        "NotifyAccess":"none","Delegate":"no",
        "StandardInput":"null","StandardOutput":"null","StandardError":"null",
    }


def verify_prefix(registry, *, population, expected_registry_sha256,
                  records, cleanup_commit_margin_ms, close_reserve_ms=0):
    """Verify exact ordered terminal prefix, never open any outcome payload.

    release_evidence_sha256 is an external witness commitment, not verification
    of GPU release by this function. commit_ms is the observer timestamp after
    durable terminal fsync, not the timestamp taken before a write. No retry.
    Missing terminal / ambiguous release must stop the enclosing supervisor.
    """
    slots=bind_registry(registry,population=population,
                        expected_registry_sha256=expected_registry_sha256)
    margin=_margin(cleanup_commit_margin_ms)
    reserve=_close_reserve(close_reserve_ms)
    if type(records) is not list or len(records)>len(slots):
        raise ValueError("invalid terminal prefix")
    keys={"slot_id","start_ms","worker_end_ms","release_ms","commit_ms","state",
          "release_evidence_sha256","sealed_outcome_sha256"}
    last=0
    stopped=False
    completed=0
    for slot,rec in zip(slots,records):
        if (stopped or type(rec) is not dict or set(rec)!=keys
                or rec["slot_id"]!=slot["slot_id"]):
            raise ValueError("invalid order, retry, or execution after failure")
        start,end,release,commit=(rec[k] for k in
                                 ("start_ms","worker_end_ms","release_ms","commit_ms"))
        if (not all(_int(x) for x in (start,end,commit))
                or not last<=start<=end<=commit):
            raise ValueError("invalid occupied clock sequence")
        deadlines=slot_deadlines(slot["arm"],start_ms=start,
                                 cleanup_commit_margin_ms=margin,close_reserve_ms=reserve)
        state=rec["state"]
        evidence,outcome=rec["release_evidence_sha256"],rec["sealed_outcome_sha256"]
        if state not in ("COMPLETE",*FAILURES):
            raise ValueError("invalid terminal state")
        if state=="UNKNOWN_RELEASE":
            if release is not None or evidence is not None:
                raise ValueError("unknown release cannot claim release evidence")
        elif not _int(release) or not end<=release<=commit or not _sha(evidence):
            raise ValueError("missing external release commitment")
        # Every terminal, including a failed/timed-out slot, must be durably
        # committed inside its reserved cleanup window. A failed worker may
        # stop after its worker deadline, but it must still be released and
        # journaled before the terminal-commit deadline.
        if commit>deadlines["terminal_commit_deadline_ms"]:
            raise ValueError("terminal commit exceeded cleanup/commit reservation")
        if state=="COMPLETE":
            if end>deadlines["worker_deadline_ms"] or not _sha(outcome):
                raise ValueError("late or unsealed successful terminal")
            completed+=1
        elif outcome is not None:
            raise ValueError("failed slot cannot claim a successful outcome")
        stopped=state!="COMPLETE"
        last=commit
    return {"completed":completed,"started_terminal_count":len(records),
            "last_commit_ms":last,"stopped":stopped,
            "next_slot":None if stopped or len(records)==len(slots) else slots[len(records)],
            "release_evidence_authenticated":False,"science_executable":False}


def verify_closed(registry, *, population, expected_registry_sha256,
                  records, cleanup_commit_margin_ms, close_ms, close_reason,
                  expected_closure_sha256, close_reserve_ms=0):
    """Verify terminal closure structurally; no analysis or decryption.

    Unclosed sessions, missing START/terminal, or unknown external release
    remain blocked at the durable supervisor boundary. A detached hash alone
    does not authenticate any declaration or grant scientific eligibility.
    """
    prefix=verify_prefix(registry,population=population,
                        expected_registry_sha256=expected_registry_sha256,
                        records=records,cleanup_commit_margin_ms=cleanup_commit_margin_ms,
                        close_reserve_ms=close_reserve_ms)
    if not _int(close_ms) or close_ms<prefix["last_commit_ms"]:
        raise ValueError("closure before terminal durability")
    if close_ms>LIMIT_MS:
        # Record an actual overrun explicitly; never relabel it as an ordinary
        # worker failure or a within-budget completion.
        allowed={"BUDGET_EXHAUSTED"}
    elif prefix["stopped"]:
        allowed={records[-1]["state"]}
    elif prefix["completed"]==2*N:
        allowed={"COMPLETE"}
    else:
        next_slot=prefix["next_slot"]
        if close_ms+TIMEOUT_MS[next_slot["arm"]]+cleanup_commit_margin_ms+close_reserve_ms>LIMIT_MS:
            allowed={"BUDGET_EXHAUSTED"}
        else:
            allowed={"INTERRUPTED"}
    if close_reason not in allowed:
        raise ValueError("invalid closure reason")
    envelope={"kind":KIND,"registry_sha256":expected_registry_sha256,
              "cleanup_commit_margin_ms":cleanup_commit_margin_ms,
              "records":records,"close_ms":close_ms,"close_reason":close_reason}
    envelope.update(_reserve_fields(close_reserve_ms))
    if not _sha(expected_closure_sha256) or digest(envelope)!=expected_closure_sha256:
        raise ValueError("detached closure mismatch")
    return {"kind":KIND,"status":close_reason,"completed":prefix["completed"],
            "not_started":2*N-len(records),"occupied_ms_declared":close_ms,
            "closure_sha256":expected_closure_sha256,
            "complete_within_declared_budget":close_reason=="COMPLETE",
            "retry_allowed":False,"external_custody_verified":False,
            "gpu_release_verified":False,"analysis_authorized":False,
            "science_executable":False}


def _external_commitments():
    """Closed until a separately authenticated post-draw release exists."""
    raise RuntimeError("SCIENCE_GPU_NO_GO: supervisor dispatch disabled")


def run_supervised_science():
    """Reconstruct and verify admission on each call. No caller-provided pins."""
    commitments = _external_commitments()
    import os
    import pwd
    from pathlib import Path
    from .m13b_d1a_draw_transaction import verify_admission

    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    return verify_admission(home / ".local/state/synaploom/m13b-d1a/admitted", commitments)
