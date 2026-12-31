"""Single-writer generated D1-A sessions. No launcher or live release witness."""
from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction
import os
from pathlib import Path
import stat
import time

from synaploom.research import m13b_d1a_cpu_supervisor_journal as io
from synaploom.research import m13b_d1a_runner_control_cpu as control
from synaploom.research import m13b_d1a_supervisor_contract as contract
from synaploom.research.m13b_d1a_local_outcomes import KIND, validate_payload, validate_pins
from synaploom.research.m13b_d1a_runner_control_cpu import LIMIT_MS, TIMEOUT_MS, digest


# Provisional engineering reserve, separate from per-service cleanup.
GENERATED_CLOSE_MS = 10_000


def _require(condition):
    if not condition:
        raise ValueError("local session blocked")


def _private(root):
    info = root.lstat()
    _require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
             and info.st_uid == os.getuid())
    checkout = Path(__file__).resolve().parents[3]
    _require(not root.resolve().is_relative_to(checkout))


def _plan(registry, population, expected_registry_sha256, pins, cleanup_commit_margin_ms):
    slots = contract.bind_registry(registry, population=population,
                                   expected_registry_sha256=expected_registry_sha256)
    validate_pins(pins)
    return slots, {"kind": KIND, "pins": pins, "registry_sha256": expected_registry_sha256,
                   "draws": [s["seed"] for s in slots[::2]],
                   "cleanup_commit_margin_ms": contract._margin(cleanup_commit_margin_ms)}


def _identity(pid, start_ticks):
    _require(contract._int(pid, 1) and contract._int(start_ticks, 1))
    return {"pid": pid, "start_ticks": start_ticks}


def _reason(slots, records, margin, elapsed, close_reserve_ms=0):
    if elapsed > LIMIT_MS:
        return "BUDGET_EXHAUSTED"
    if records and records[-1]["state"] != "COMPLETE":
        return records[-1]["state"]
    if len(records) == len(slots):
        return "COMPLETE"
    if elapsed + TIMEOUT_MS[slots[len(records)]["arm"]] + margin + close_reserve_ms > LIMIT_MS:
        return "BUDGET_EXHAUSTED"
    return "INTERRUPTED"


def _closure(manifest, records, elapsed, reason, close_reserve_ms=0):
    return digest(dict(kind=contract.KIND, registry_sha256=manifest["registry_sha256"],
                       cleanup_commit_margin_ms=manifest["cleanup_commit_margin_ms"],
                       records=records, close_ms=elapsed, close_reason=reason,
                       **contract._reserve_fields(close_reserve_ms)))


def _now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


@contextmanager
def generated_session(root: Path, **plan):
    """Exclusive creation only. Use a fresh private directory outside Git."""
    origin = _now()
    slots, manifest = _plan(**deepcopy(plan))
    with _new_writer(root, origin, slots, manifest) as writer:
        yield writer


@contextmanager
def _new_writer(root, origin, slots, manifest):
    """Shared storage only. Schedule binding and analysis eligibility stay separate."""
    _require(not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]))
    root.mkdir(mode=0o700)
    _private(root)
    io._sync_dir(root.parent)
    with io._lock(root):
        writer = _Writer(root, origin, slots, manifest)
        try:
            yield writer
        finally:
            writer.phase = "BLOCKED"


class _Writer:
    def __init__(self, root, origin, slots, manifest):
        self.root, self.origin, self.slots = root, origin, slots
        self.manifest = manifest
        self.close_reserve_ms = contract._close_reserve(manifest.get("close_reserve_ms", 0))
        self.margin = manifest["cleanup_commit_margin_ms"]
        self.last = self.index = 0
        self.records = []
        self.seen = set()
        self.head = io._write_new(root, "manifest", manifest)
        self.phase = "READY"

    def _enter(self, *allowed):
        phase, self.phase = self.phase, "BLOCKED"
        _require(phase in allowed)

    def _time(self):
        elapsed = _now() - self.origin
        _require(elapsed >= self.last)
        self.last = elapsed
        return (elapsed + 999_999) // 1_000_000

    def _append(self, event, **fields):
        self.head = io._write_new(self.root, f"{self.index:03}.{event}",
                                  {"prior": self.head, **fields})

    def start(self):
        self._enter("READY")
        _require(self.index < len(self.slots))
        slot = self.slots[self.index]
        self.start_ms = self._time()
        self.start_ns = self.last
        self.timeout_ns = TIMEOUT_MS[slot["arm"]] * 1_000_000
        if (self.start_ms + TIMEOUT_MS[slot["arm"]] + self.margin
                + self.close_reserve_ms > LIMIT_MS):
            self.phase = "STOPPED"
            raise ValueError("insufficient remaining occupied budget")
        self.deadlines = contract.slot_deadlines(
            slot["arm"], start_ms=self.start_ms, cleanup_commit_margin_ms=self.margin,
            close_reserve_ms=self.close_reserve_ms)
        self._append("start", slot=slot, start_ms=self.start_ms)
        _require(self._time() < self.deadlines["worker_deadline_ms"])
        self.phase = "STARTED"
        return slot.copy()

    def running(self, pid, start_ticks):
        self._enter("STARTED")
        self.process = _identity(pid, start_ticks)
        _require((pid, start_ticks) not in self.seen)
        self.seen.add((pid, start_ticks))
        self._append("running", process=self.process, running_ms=self._time())
        self.exit_time = None
        self.phase = "RUNNING"

    def observe_exit(self):
        """Sample supervisor-observed exit before checking resource release."""
        self._enter("RUNNING")
        ms = self._time()
        self.exit_time = (ms, self.last)
        self.phase = "EXITED"
        return self.origin + self.last

    def finish(self, state, *, payload=None, release=None):
        """Generated observer declaration. No inference of real device release."""
        # Keep payloads out of exception contexts and journal traceback locals.
        try:
            return self._finish(state, payload, release)
        except Exception:
            self.phase = "BLOCKED"
        del payload
        raise ValueError("local session blocked")

    def _finish(self, state, payload, release):
        self._enter("RUNNING", "EXITED")
        now = self._time()
        end, exit_ns = self.exit_time or (now, self.last)
        _require(state in ("COMPLETE", *contract.FAILURES))
        slot = self.slots[self.index]
        outcome = None
        if state == "COMPLETE":
            _require(exit_ns - self.start_ns <= self.timeout_ns)
            validate_payload(slot, self.manifest["pins"], payload)
            outcome = io._write_new(self.root, f"{self.index:03}.private",
                                    {"prior": self.head, "slot": slot, "payload": payload})
        else:
            _require(payload is None)
        if state == "UNKNOWN_RELEASE":
            _require(release is None)
            observed = evidence = None
        else:
            _require(contract._sha(release))
            observed = self._time()
            self._append("release", process=self.process, observation_sha256=release,
                         release_ms=observed)
            evidence = self.head
        record = dict(slot_id=slot["slot_id"], state=state, start_ms=self.start_ms,
                      worker_end_ms=end, release_ms=observed,
                      release_evidence_sha256=evidence, sealed_outcome_sha256=outcome)
        self._append("terminal", record=record)
        record["commit_ms"] = self._time()
        self._append("commit", commit_ms=record["commit_ms"])
        self._time()  # charge the durable commit, including directory fsync
        _require(self.last - self.start_ns <= self.timeout_ns + self.margin * 1_000_000)
        self.records.append(record)
        self.index += 1
        self.phase = "READY" if state == "COMPLETE" else "STOPPED"

    def close(self):
        """Retain the returned detached receipt separately. Lost receipt blocks release."""
        self._enter("READY", "STOPPED")
        head = io._write_new(self.root, "close", {"prior": self.head, "started": self.index})
        elapsed = self._time()
        status = _reason(self.slots, self.records, self.margin, elapsed, self.close_reserve_ms)
        return {"head": head, "close_ms": elapsed, "status": status,
                "not_started": len(self.slots) - self.index,
                **contract._reserve_fields(self.close_reserve_ms),
                "closure_sha256": _closure(self.manifest, self.records, elapsed, status,
                                           self.close_reserve_ms)}


def _read(root, name):
    info = (root / name).lstat()
    _require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
             and info.st_uid == os.getuid() and info.st_nlink == 1)
    return io._read(root, name)


def _verify(root, receipt, plan):
    slots, manifest = _plan(**plan)
    records, private = _read_control(root, receipt, slots, manifest)
    report = contract.verify_closed(
        **{k: v for k, v in plan.items() if k != "pins"}, records=records,
        close_ms=receipt["close_ms"], close_reason=receipt["status"],
        expected_closure_sha256=receipt["closure_sha256"],
        close_reserve_ms=receipt.get("close_reserve_ms", 0))
    return report, private


def _read_control(root, receipt, slots, manifest):
    actual, head = _read(root, "manifest")
    _require(digest(actual) == digest(manifest))
    close, close_head = _read(root, "close")
    started = close["started"]
    _require(contract._int(started) and started <= len(slots))
    records, private, seen = [], [], set()
    names = {"manifest", "session.lock", "close"}

    def take(event):
        nonlocal head
        name = f"{i:03}.{event}"
        names.add(name)
        value, new_head = _read(root, name)
        _require(value.pop("prior") == head)
        head = new_head
        return value

    for i, slot in enumerate(slots[:started]):
        start = take("start")
        _require(set(start) == {"slot", "start_ms"} and digest(start["slot"]) == digest(slot))
        running = take("running")
        process = _identity(**running["process"])
        identity = (process["pid"], process["start_ticks"])
        _require(identity not in seen)
        seen.add(identity)
        _require(set(running) == {"process", "running_ms"} and contract._int(running["running_ms"]))
        prior = head
        release = None
        if (root / f"{i:03}.release").exists():
            release = take("release")
            _require(set(release) == {"process", "observation_sha256", "release_ms"}
                     and digest(release["process"]) == digest(process)
                     and contract._sha(release["observation_sha256"]))
        evidence = head if release else None
        terminal = take("terminal")
        commit = take("commit")
        rec = terminal["record"]
        _require(set(terminal) == {"record"} and set(commit) == {"commit_ms"}
                 and "commit_ms" not in rec and rec["start_ms"] == start["start_ms"]
                 and contract._int(start["start_ms"])
                 and rec["start_ms"] <= running["running_ms"] <= rec["worker_end_ms"]
                 and rec["release_evidence_sha256"] == evidence
                 and rec["release_ms"] == (release and release["release_ms"]))
        records.append({**rec, **commit})
        if rec["state"] == "COMPLETE":
            name = f"{i:03}.private"
            names.add(name)
            private.append((name, prior, slot, rec["sealed_outcome_sha256"]))

    _require(names == set(os.listdir(root)) and close == {"prior": head, "started": started})
    elapsed, reason = receipt["close_ms"], receipt["status"]
    reserve = contract._close_reserve(receipt.get("close_reserve_ms", 0))
    if "close_reserve_ms" in manifest:
        # Legacy guarded manifests committed a reserve before receipts included it.
        if reserve:
            _require(reserve == manifest["close_reserve_ms"])
        for slot, rec in zip(slots, records):
            contract.slot_deadlines(slot["arm"], start_ms=rec["start_ms"],
                                    cleanup_commit_margin_ms=manifest["cleanup_commit_margin_ms"],
                                    close_reserve_ms=manifest["close_reserve_ms"])
    _require(receipt == {"head": close_head, "close_ms": elapsed, "status": reason,
                         "not_started": len(slots) - started,
                         **contract._reserve_fields(reserve),
                         "closure_sha256": receipt["closure_sha256"]})
    return records, private


@contextmanager
def _existing(root):
    _private(root)
    info = (root / "session.lock").lstat()
    _require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
             and info.st_uid == os.getuid() and info.st_nlink == 1 and info.st_size == 0)
    with io._lock(root, create=False):
        yield


def inspect_closed(root, receipt, **plan):
    """Control records only, even after success."""
    with _existing(root):
        return _verify(root, receipt, plan)[0]


def _check_pair(previous, payload):
    # Slots are bound to alternating pairs before any private file is read.
    if len(previous) % 2:
        _require(previous[-1]["batch_evidence_chain_sha256"]
                 == payload["batch_evidence_chain_sha256"])


def release_generated(root, receipt, **plan):
    """Explicit post-close action. Never stream a partial result."""
    try:
        return _release_generated(root, receipt, plan)
    except Exception:
        pass
    raise ValueError("local session blocked")


def _release_generated(root, receipt, plan):
    with _existing(root):
        report, private = _verify(root, receipt, plan)
        _require(report["complete_within_declared_budget"])
        results = []
        for name, prior, slot, expected in private:
            value, actual = _read(root, name)
            _require(expected == actual and set(value) == {"prior", "slot", "payload"}
                     and prior == value["prior"] and digest(value["slot"]) == digest(slot))
            validate_payload(slot, plan["pins"], value["payload"])
            payload = value["payload"]
            _check_pair(results, payload)
            results.append(payload)
        return results


def analyze_generated(root, receipt, **plan):
    """Private generated report only. Revalidate the full session on every call."""
    try:
        return _analyze_generated(root, deepcopy(receipt), deepcopy(plan))
    except Exception:
        pass
    raise ValueError("local session blocked")


def _analyze_generated(root, receipt, plan):
    # No endpoint computation until the last private payload and pair pass.
    payloads = _release_generated(root, receipt, plan)
    report = _paired_report(plan["registry"]["slots"], payloads)
    return {"kind": KIND, "status": "GENERATED_IUT_ONLY",
            "registry_sha256": plan["expected_registry_sha256"],
            "closure_sha256": receipt["closure_sha256"], **report,
            "analysis_authorized": False, "science_executable": False, "scientific_claim": "NONE"}


def _paired_report(slots, payloads):
    """Only call after validating all indexed pairs and their private evidence."""
    _require(len(slots) == len(payloads) == 2 * control.N)
    pairs = [{} for _ in range(control.N)]
    for slot, payload in zip(slots, payloads, strict=True):
        counts = control.validated_counts(payload["count_events"])
        pairs[slot["draw_index"]][slot["arm"]] = control.count_endpoints(**counts)

    progressive, fixed = control.ARMS
    endpoints = {}
    for j, metric in enumerate(control.METRICS):
        differences = [pair[progressive][j] - pair[fixed][j] for pair in pairs]
        endpoints[metric] = {
            **control.fixed_stake(differences),
            "arm_means": {arm: str(sum((pair[arm][j] for pair in pairs), Fraction()) / control.N)
                          for arm in control.ARMS},
            "differences_by_draw_index": [str(d) for d in differences],
        }
    return {"endpoints": endpoints,
            "both_reject": all(e["reject_positive_null"] for e in endpoints.values())}


def inspect_interruption(root, **plan):
    """Conservative inventory only. An existing START consumes the attempt.

    Check attribution, without reading private outcomes or certifying release.
    Gaps, orphan records and ambiguous START contents block attribution.
    """
    with _existing(root):
        slots, manifest = _plan(**plan)
        actual, prior = _read(root, "manifest")
        _require(digest(actual) == digest(manifest))
        names = set(os.listdir(root))
        starts = sorted(name for name in names if name.endswith(".start"))
        _require(len(starts) <= len(slots))
        allowed = {"manifest", "session.lock", "close"}
        last = 0
        for i, name in enumerate(starts):
            _require(name == f"{i:03}.start")
            allowed.update(f"{i:03}.{event}" for event in
                           ("start", "running", "private", "release", "terminal", "commit"))
            if i:
                commit, prior = _read(root, f"{i-1:03}.commit")
                _require(contract._int(commit.get("commit_ms")) and last <= commit["commit_ms"])
                last = commit["commit_ms"]
            record, _ = _read(root, name)
            _require(set(record) == {"prior", "slot", "start_ms"} and record["prior"] == prior
                     and digest(record["slot"]) == digest(slots[i])
                     and contract._int(record["start_ms"], last))
            last = record["start_ms"]
            contract.slot_deadlines(slots[i]["arm"], start_ms=last,
                                    cleanup_commit_margin_ms=manifest["cleanup_commit_margin_ms"])
        _require(names <= allowed)
        if "close" in names:
            close, _ = _read(root, "close")
            _require(contract._int(close.get("started")) and close["started"] == len(starts))
        return {"status": "BLOCKED", "started": len(starts),
                "not_started": len(slots) - len(starts), "retry_allowed": False,
                "analysis_authorized": False, "science_executable": False}

# One namespace for all generated registries under the designated custody root.
# Do not derive the name from mutable configuration, time or the draw.
_CLAIM = "generated-d1a-o0-v1"


def _claim_once(custody, name, origin, manifest):
    """Persist the consumed namespace before any service or worker can start."""
    if name == "d1a-o0-study-v1":
        # A caller cannot consume the real namespace with a generated plan.
        approved = contract.run_supervised_science()
        _require(manifest["kind"] == name and manifest["admission_sha256"] == digest(approved))
        import pwd
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        _require(custody == home / ".local/state/synaploom/m13b-d1a/engineering"
                 and custody.resolve() == custody)
    else:
        _require(name in (_CLAIM, "guarded-cpu-v1", "guarded-cuda-v1", "terminal-pair-v1", "role-bound-pair-v1"))
    _private(custody)
    root = custody / name
    root.mkdir(mode=0o700)
    io._sync_dir(custody)
    commitment = io._write_new(root, "claim", {
        "manifest_sha256": digest(manifest), "origin_ns": origin,
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "limit_ms": LIMIT_MS, "close_reserve_ms": GENERATED_CLOSE_MS, "science_executable": False,
    })
    return root, commitment


@contextmanager
def generated_transaction(custody: Path, **plan):
    """Claim once before any dispatch. Never reopen an interrupted writer."""
    origin = _now()
    slots, manifest = _plan(**deepcopy(plan))
    root, commitment = _claim_once(custody, _CLAIM, origin, manifest)
    with _new_writer(root / "session", origin, slots, manifest) as writer:
        writer.close_reserve_ms = GENERATED_CLOSE_MS
        yield writer
        receipt = writer.close()
        receipt_hash = io._write_new(root, "receipt", {"claim_sha256": commitment, "receipt": receipt})
        elapsed = writer._time()
        _require(elapsed <= LIMIT_MS)
        io._write_new(root, "publication", {"receipt_sha256": receipt_hash, "elapsed_ms": elapsed})
        _require(writer._time() <= LIMIT_MS)


def inspect_generated_transaction(custody: Path, **plan):
    """Never infer unused budget or resource release after interrupted closure."""
    _private(custody)
    root = custody / _CLAIM
    _private(root)
    blocked = dict(status="BLOCKED", withheld_ms=LIMIT_MS, retry_allowed=False,
                   science_executable=False, analysis_authorized=False)
    try:
        claim, commitment = _read(root, "claim")
        _, manifest = _plan(**plan)
        _require(claim["manifest_sha256"] == digest(manifest)
                 and claim["close_reserve_ms"] == GENERATED_CLOSE_MS
                 and claim["limit_ms"] == LIMIT_MS and claim["science_executable"] is False)
        envelope, receipt_hash = _read(root, "receipt")
        publication, _ = _read(root, "publication")
        _require(publication["receipt_sha256"] == receipt_hash
                 and contract._int(publication["elapsed_ms"], envelope["receipt"]["close_ms"])
                 and publication["elapsed_ms"] <= LIMIT_MS)
        _require(envelope["claim_sha256"] == commitment)
        receipt = envelope["receipt"]
        # A legacy generated closure can still be inventoried as control-only.
        _require(receipt.get("close_reserve_ms", claim["close_reserve_ms"]) == claim["close_reserve_ms"])
        if receipt["status"] == "COMPLETE":
            report = inspect_closed(root / "session", receipt, **plan)
            # Structural inventory only. Explicit release separately validates outcomes.
            report["status"] = "CONTROL_CLOSED"
            return {**report, "withheld_ms": LIMIT_MS}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return blocked
