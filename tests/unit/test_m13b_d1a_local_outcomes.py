"""Only deterministic generated declarations, no real draws or model calls."""
import errno
from hashlib import sha256
import json
import multiprocessing
import os
import signal
from pathlib import Path

import pytest

from synaploom.research import m13b_d1a_local_journal as journal
from synaploom.research import m13b_d1a_local_outcomes as local
from synaploom.research import m13b_d1a_supervisor_contract as contract
from synaploom.research.m13b_d1a_seed_population import prospective_population

RELEASE = "e" * 64


@pytest.fixture
def plan():
    population = prospective_population([13])
    registry = contract.registry_candidate([1_000_000] * 360, population)
    return dict(registry=registry, population=population,
                expected_registry_sha256=contract.digest(registry),
                pins={k: contract.digest(k) for k in local.PINS},
                cleanup_commit_margin_ms=5000)


def worker(slot, pins, *, final_gain=0, late_gain=0):
    events = []
    for s in range(10):
        for e in range(1, 21):
            events.append(dict(phase="epoch", stage=s, task_index=s, task_id=s,
                               epoch=e, global_step=800*s + 40*e))
        for t in range(s + 1):
            events.append(dict(phase="stage", stage=s, task_index=t, task_id=t,
                               epoch=0, global_step=800*(s + 1)))
    head = sha256(b"synaploom/m13b/d1a/live-counts/v1\0").hexdigest()
    for i, event in enumerate(events):
        correct = i
        if event["phase"] == "stage" and event["stage"] == 9:
            correct += final_gain
        if event["phase"] == "epoch" and event["stage"] >= 8:
            correct += late_gain
        event.update(batch_size=256, examples=1000, correct=correct)
        head = contract.digest({"prior": head, "event": event})
    fixed = slot["arm"] == contract.ARMS[1]
    return dict(pins, arm=slot["arm"], seed=slot["seed"], science_executable=False,
                fixed_mask_checks=8000 if fixed else 0,
                fixed_mask_sha256=pins["fixed_mask_sha256"] if fixed else None,
                actual_optimizer_post_hooks=8000, actual_train_batches=8000,
                actual_eval_batches=1020, actual_eval_calls=255,
                initial_state_sha256="a"*64, final_state_sha256="b"*64,
                batch_evidence_chain_sha256="c"*64, eval_count_chain_sha256=head,
                count_events=events)


@pytest.mark.parametrize("key,bad", [
    ("source_inventory_sha256", "f"*64), ("fixed_mask_sha256", None),
    ("original_row_manifest_sha256", "d"*64), ("actual_optimizer_post_hooks", 7999),
    ("actual_eval_batches", 1020.0), ("seed", True), ("arm", contract.ARMS[0]),
    ("loss", "private-marker"), ("eval_count_chain_sha256", "a"*64),
    ("count_events", []),
])
def test_worker_rejects_wrong_evidence(plan, key, bad):
    slot = plan["registry"]["slots"][1]
    payload = worker(slot, plan["pins"])
    payload[key] = bad
    with pytest.raises(ValueError) as exc:
        local.validate_payload(slot, plan["pins"], payload)
    assert "private-marker" not in str(exc.value)


def test_all_slots_round_trip_and_corruption(tmp_path, plan, capsys, monkeypatch):
    root = tmp_path / journal._CLAIM / "session"
    slots = plan["registry"]["slots"]
    progressive = worker(slots[0], plan["pins"], final_gain=10, late_gain=5)
    fixed = worker(slots[1], plan["pins"])
    expected_payloads = [progressive if slot["arm"] == contract.ARMS[0] else fixed
                         for slot in slots]
    # Distinguishable arithmetic fixtures even with duplicate registry IDs.
    # Indices 3 and 4 are consecutive progressive slots in opposite pair orders.
    expected_payloads[3] = worker(slots[3], plan["pins"], final_gain=-10, late_gain=15)
    expected_payloads[4] = worker(slots[4], plan["pins"], final_gain=30, late_gain=-5)
    with journal.generated_transaction(tmp_path, **plan) as writer:
        for i, expected in enumerate(slots):
            slot = writer.start()
            assert slot == expected
            writer.running(1000+i, 2000+i)
            writer.finish("COMPLETE", payload=expected_payloads[i], release=RELEASE)
        with pytest.raises(ValueError):
            journal.release_generated(root, {}, **plan)
        with pytest.raises(ValueError):
            journal.analyze_generated(root, {}, **plan)
    envelope, _ = journal._read(root.parent, "receipt")
    receipt = envelope["receipt"]
    report = journal.inspect_generated_transaction(tmp_path, **plan)
    assert report["withheld_ms"] == journal.LIMIT_MS
    with pytest.raises(FileExistsError), journal.generated_transaction(tmp_path, **plan):
        pytest.fail("duplicate dispatch")
    assert report["completed"] == 720 and report["not_started"] == 0
    for flag in ("retry_allowed", "analysis_authorized", "gpu_release_verified",
                 "external_custody_verified", "science_executable"):
        assert report[flag] is False
    assert root.stat().st_mode & 0o777 == 0o700
    for path in root.iterdir():
        assert path.stat().st_mode & 0o777 == 0o600
        if path.suffix != ".private":
            assert b"correct" not in path.read_bytes()
    assert journal.release_generated(root, receipt, **plan) == expected_payloads
    analysis = journal.analyze_generated(root, receipt, **plan)
    assert analysis["status"] == "GENERATED_IUT_ONLY"
    assert analysis["closure_sha256"] == receipt["closure_sha256"]
    assert analysis["registry_sha256"] == plan["expected_registry_sha256"]
    assert not analysis["science_executable"] and not analysis["analysis_authorized"]
    assert analysis["scientific_claim"] == "NONE"
    final, late = (analysis["endpoints"][key] for key in journal.control.METRICS)
    # Opposite deviations cancel in each arm mean, but change the indexed sequence.
    assert final["arm_means"] == dict(zip(contract.ARMS, ("519/2000", "499/2000")))
    assert late["arm_means"] == dict(zip(contract.ARMS, ("9/40", "11/50")))
    for metric, gain, exceptions in ((final, "1/100", ["-1/100", "3/100"]),
                                     (late, "1/200", ["3/200", "-1/200"])):
        assert metric["differences_by_draw_index"] == [gain, *exceptions] + [gain] * 357
        assert metric["mean_difference"] == gain
    assert final["reject_positive_null"] and not late["reject_positive_null"]
    assert not analysis["both_reject"]

    def forbidden(**kwargs):
        pytest.fail("computed an endpoint before complete evidence validation")

    monkeypatch.setattr(journal.control, "count_endpoints", forbidden)
    with pytest.raises(ValueError):
        journal.release_generated(root, dict(receipt, close_ms=journal.LIMIT_MS + 1), **plan)
    for name, other in [("000.start", "001.start"), ("000.terminal", "001.terminal"),
                        ("000.private", "003.private"), ("719.private", None)]:
        path = root / name
        original = path.read_bytes()
        path.write_bytes((root / other).read_bytes() if other else b'{"private-marker":')
        with pytest.raises(ValueError, match="session blocked") as exc:
            if other:
                journal.release_generated(root, receipt, **plan)
            else:
                journal.analyze_generated(root, receipt, **plan)
        assert_private_error(exc.value)
        path.write_bytes(original)  # isolated test mutation only
    assert capsys.readouterr() == ("", "")


def assert_private_error(error):
    assert error.__context__ is None
    trace = error.__traceback__
    while trace:
        frame = trace.tb_frame
        if frame.f_globals["__name__"] == journal.__name__:
            assert {"payload", "payloads", "pairs", "value", "results"}.isdisjoint(frame.f_locals)
        trace = trace.tb_next


def test_invalid_private_write_cannot_escape_in_traceback(tmp_path, plan):
    with journal.generated_session(tmp_path / "session", **plan) as writer:
        writer.start()
        writer.running(1, 1)
        with pytest.raises(ValueError, match="session blocked") as exc:
            writer.finish("COMPLETE", payload={"loss": "marker"}, release=RELEASE)
        assert_private_error(exc.value)
        with pytest.raises(ValueError):
            writer.close()


@pytest.mark.parametrize("damage", ["lost", "orphan", "unknown", "prior", "missing", "bool", "late"])
def test_interrupted_inventory_rejects_ambiguous_starts(tmp_path, plan, damage):
    root = tmp_path / "case"
    with journal.generated_session(root, **plan) as writer:
        slot = writer.start()
        writer.running(1, 1)
        writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
        writer.start()
        writer.running(2, 1)
    assert journal.inspect_interruption(root, **plan)["started"] == 2
    path = root / "001.start"
    if damage == "lost":
        path.unlink()
    elif damage in ("orphan", "unknown"):
        (root / ("002.private" if damage == "orphan" else "unexpected")).touch()
    else:
        record = json.loads(path.read_bytes())
        if damage == "missing":
            del record["prior"]
        elif damage == "prior":
            record["prior"] = "0"*64
        else:
            record["start_ms"] = True if damage == "bool" else journal.LIMIT_MS
        path.write_bytes(journal.io._canonical(record))
    with pytest.raises(ValueError):
        journal.inspect_interruption(root, **plan)


@pytest.mark.parametrize("boundary", ["worker", "commit"])
@pytest.mark.parametrize("extra_ns", [0, 1])
def test_exact_slot_duration_includes_commit_sync(tmp_path, plan, monkeypatch, boundary, extra_ns):
    now = 0
    monkeypatch.setattr(journal, "_now", lambda: now)
    original = journal.io._write_new

    def delayed(root, name, obj):
        nonlocal now
        head = original(root, name, obj)
        if name == "000.commit" and boundary == "commit":
            now += plan["cleanup_commit_margin_ms"] * 1_000_000 + extra_ns
        return head

    monkeypatch.setattr(journal.io, "_write_new", delayed)
    with journal.generated_session(tmp_path / "case", **plan) as writer:
        now = 1  # fractional ms start, so rounded absolute timestamps hide +1 ns
        slot = writer.start()
        writer.running(1, 1)
        now += journal.TIMEOUT_MS[slot["arm"]] * 1_000_000
        if boundary == "worker":
            now += extra_ns
        if extra_ns:
            with pytest.raises(ValueError):
                writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
            with pytest.raises(ValueError):
                writer.close()
        else:
            writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
            assert writer.close()["not_started"] == 719


def test_interrupted_inventory_checks_close_without_private_reads(tmp_path, plan, monkeypatch):
    root = tmp_path / "session"
    with journal.generated_session(root, **plan) as writer:
        slot = writer.start()
        writer.running(1, 1)
        writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
        writer.close()

    read = journal.io._read

    def control_only(path, name):
        assert not name.endswith(".private")
        return read(path, name)

    monkeypatch.setattr(journal.io, "_read", control_only)
    assert journal.inspect_interruption(root, **plan)["started"] == 1
    close = root / "close"
    record = json.loads(close.read_bytes())
    close.write_bytes(journal.io._canonical(dict(record, started=0)))
    with pytest.raises(ValueError):
        journal.inspect_interruption(root, **plan)


@pytest.mark.parametrize("state", contract.FAILURES)
def test_failure_retained_no_retry(tmp_path, plan, state):
    root = tmp_path / "case"
    with journal.generated_session(root, **plan) as writer:
        writer.start()
        writer.running(20, 50)
        writer.finish(state, release=None if state == "UNKNOWN_RELEASE" else RELEASE)
        receipt = writer.close()
    report = journal.inspect_closed(root, receipt, **plan)
    assert report["not_started"] == 719 and report["status"] == state
    with pytest.raises(ValueError):
        journal.release_generated(root, receipt, **plan)
    with pytest.raises(ValueError):
        journal.analyze_generated(root, receipt, **plan)
    with pytest.raises(FileExistsError), journal.generated_session(root, **plan):
        pass


def _kill_writer_after_sync(root, plan, boundary):
    original = journal.io._write_new

    def crash(directory, name, obj):
        result = original(directory, name, obj)
        if name == boundary:
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    journal.io._write_new = crash
    with journal.generated_session(root, **plan) as writer:
        slot = writer.start()
        writer.running(20, 50)
        writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
        writer.close()


@pytest.mark.parametrize("boundary", [
    "manifest", "000.start", "000.running", "000.private", "000.release",
    "000.terminal", "000.commit", "close",
])
def test_loss_at_each_durable_boundary(tmp_path, plan, boundary):
    root = tmp_path / "case"
    process = multiprocessing.get_context("spawn").Process(
        target=_kill_writer_after_sync, args=(root, plan, boundary))
    process.start()
    try:
        process.join(timeout=30)
        assert process.exitcode == -signal.SIGKILL
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
    assert (root / boundary).exists()
    audit = journal.inspect_interruption(root, **plan)
    assert audit["started"] == int(boundary != "manifest")
    assert audit["not_started"] == 720 - audit["started"]
    assert not audit["retry_allowed"] and not audit["analysis_authorized"]
    with pytest.raises(ValueError):
        journal.release_generated(root, {}, **plan)
    with pytest.raises(FileExistsError), journal.generated_session(root, **plan):
        pass


def test_competing_writer_disk_full_and_permanent_stop(tmp_path, plan, monkeypatch):
    root = tmp_path / "case"
    with journal.generated_session(root, **plan) as writer:
        with pytest.raises(FileExistsError), journal.generated_session(root, **plan):
            pass
        with pytest.raises(BlockingIOError), journal.io._lock(root):
            pass
        writer.start()

        def full(*args):
            raise OSError(errno.ENOSPC, "disk full")

        monkeypatch.setattr(journal.io.os, "fsync", full)
        with pytest.raises(OSError, match="disk full"):
            writer.running(20, 50)
        with pytest.raises(ValueError):
            writer.start()
    assert (root / "000.start").exists() and not (root / "close").exists()


def test_post_fsync_time_and_reversal(tmp_path, plan, monkeypatch):
    now = 0
    monkeypatch.setattr(journal, "_now", lambda: now)
    with journal.generated_session(tmp_path / "clock", **plan) as writer:
        now = 10
        writer.start()
        now = 9
        with pytest.raises(ValueError):
            writer.running(1, 1)
    root = tmp_path / "late"
    original = journal.io._write_new

    def delayed(directory, name, obj):
        nonlocal now
        head = original(directory, name, obj)
        if name == "000.terminal":
            now += 2_000_000
        if name == "close":
            now += journal.LIMIT_MS * 1_000_000
        return head

    monkeypatch.setattr(journal.io, "_write_new", delayed)
    with journal.generated_session(root, **plan) as writer:
        writer.start()
        writer.running(1, 1)
        writer.finish("FAILED", release=RELEASE)
        receipt = writer.close()
    assert json.loads((root / "000.commit").read_bytes())["commit_ms"] == 2
    assert journal.inspect_closed(root, receipt, **plan)["status"] == "BUDGET_EXHAUSTED"


def test_checkout_rejected(plan):
    with pytest.raises(ValueError):
        journal._private(Path(__file__).parent)


def test_budget_denial_before_start_and_receipt_integrity(tmp_path, plan, monkeypatch):
    root = tmp_path / "session"
    now = 0
    monkeypatch.setattr(journal, "_now", lambda: now)
    with journal.generated_session(root, **plan) as writer:
        now = (journal.LIMIT_MS - 1000) * 1_000_000
        with pytest.raises(ValueError, match="budget"):
            writer.start()
        receipt = writer.close()
    assert journal.inspect_closed(root, receipt, **plan)["not_started"] == 720
    assert not (root / "000.start").exists()
    with pytest.raises(ValueError, match="detached closure"):
        journal.inspect_closed(root, dict(receipt, close_ms=1, status="INTERRUPTED"), **plan)
    lock = root / "session.lock"
    lock.unlink()
    with pytest.raises(FileNotFoundError):
        journal.inspect_closed(root, receipt, **plan)
    assert not lock.exists()


def test_reused_process_and_missing_release_block(tmp_path, plan):
    with journal.generated_session(tmp_path / "reuse", **plan) as writer:
        slot = writer.start()
        writer.running(10, 1)
        writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
        writer.start()
        with pytest.raises(ValueError):
            writer.running(10, 1)
    with journal.generated_session(tmp_path / "missing", **plan) as writer:
        slot = writer.start()
        writer.running(10, 1)
        with pytest.raises(ValueError):
            writer.finish("COMPLETE", payload=worker(slot, plan["pins"]))
        with pytest.raises(ValueError):
            writer.close()


def test_paired_exposure_must_agree_within_each_draw_only():
    a = {"batch_evidence_chain_sha256": "a"*64}
    b = {"batch_evidence_chain_sha256": "b"*64}
    journal._check_pair([a], a)
    journal._check_pair([a, a], b)
    journal._check_pair([a, a, b], b)
    with pytest.raises(ValueError, match="session blocked"):
        journal._check_pair([a, a, b], a)


def test_checkout_path_rejected_before_directory_creation(plan, monkeypatch):
    def no_create(*args, **kwargs):
        pytest.fail("attempted checkout write")

    monkeypatch.setattr(Path, "mkdir", no_create)
    with pytest.raises(ValueError), journal.generated_session(Path(__file__).parent / "journal", **plan):
        pass


def test_exit_before_deadline_uses_reserved_release_time(tmp_path, plan, monkeypatch):
    now = 0
    monkeypatch.setattr(journal, "_now", lambda: now)
    root = tmp_path / "session"
    with journal.generated_session(root, **plan) as writer:
        slot = writer.start()
        writer.running(1, 1)
        timeout = journal.TIMEOUT_MS[slot["arm"]]
        now = timeout * 1_000_000
        assert writer.observe_exit() == now
        now += 2_000_000_000
        writer.finish("COMPLETE", payload=worker(slot, plan["pins"]), release=RELEASE)
        receipt = writer.close()
    terminal = journal.io._read(root, "000.terminal")[0]["record"]
    assert terminal["worker_end_ms"] == timeout
    assert terminal["release_ms"] == timeout + 2000
    assert journal.inspect_closed(root, receipt, **plan)["not_started"] == 719


@pytest.mark.parametrize("damage", ["claim", "session", "receipt"])
def test_one_shot_withholds_on_interruption(tmp_path, plan, damage):
    with pytest.raises(InterruptedError), journal.generated_transaction(tmp_path, **plan) as writer:
        writer.start()
        raise InterruptedError()
    root = tmp_path / journal._CLAIM
    if damage != "session":
        (root / damage).write_bytes(b"{")
    audit = journal.inspect_generated_transaction(tmp_path, **plan)
    assert audit["status"] == "BLOCKED" and audit["withheld_ms"] == journal.LIMIT_MS
    assert not audit["retry_allowed"] and not audit["analysis_authorized"]
    plan["cleanup_commit_margin_ms"] += 1
    with pytest.raises(FileExistsError), journal.generated_transaction(tmp_path, **plan):
        pytest.fail("changed configuration must not bypass the claim")


def test_transaction_reserves_close_before_start(tmp_path, plan, monkeypatch):
    with journal.generated_transaction(tmp_path, **plan) as writer:
        cap = journal.TIMEOUT_MS[writer.slots[0]["arm"]]
        elapsed = journal.LIMIT_MS - cap - writer.margin - journal.GENERATED_CLOSE_MS + 1
        monkeypatch.setattr(journal, "_now", lambda: writer.origin + elapsed * 1_000_000)
        with pytest.raises(ValueError, match="insufficient remaining"):
            writer.start()
        assert not (writer.root / "000.start").exists()
    assert journal.inspect_generated_transaction(tmp_path, **plan)["status"] == "BLOCKED"


def test_transaction_receipt_replays_separate_close_reserve(tmp_path, plan, monkeypatch):
    with journal.generated_transaction(tmp_path, **plan) as writer:
        elapsed = journal.LIMIT_MS - journal.TIMEOUT_MS[writer.slots[0]["arm"]]
        elapsed -= writer.margin + journal.GENERATED_CLOSE_MS - 1
        monkeypatch.setattr(journal, "_now", lambda: writer.origin + elapsed * 1_000_000)
        with pytest.raises(ValueError, match="insufficient remaining"):
            writer.start()
    root = tmp_path / journal._CLAIM
    receipt = journal._read(root, "receipt")[0]["receipt"]
    assert receipt["close_reserve_ms"] == journal.GENERATED_CLOSE_MS
    report = journal.inspect_closed(root / "session", receipt, **plan)
    assert report["status"] == "BUDGET_EXHAUSTED" and report["not_started"] == 720
    with pytest.raises(ValueError, match="detached closure"):
        journal.inspect_closed(root / "session", dict(receipt, close_reserve_ms=10001), **plan)
