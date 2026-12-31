"""Pure control tests. No service, training or device access."""
import importlib.util
from pathlib import Path

import pytest

from synaploom.research import m13b_d1a_generated_probe as generated


@pytest.fixture(scope="module")
def probe():
    script = Path(__file__).resolve().parents[2] / "experiments/scripts/m13b_d1a_generated_cuda.py"
    spec = importlib.util.spec_from_file_location("device_probe", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_arm_limits_and_no_scientific_case(probe):
    for arm, runtime in zip(probe.ARMS, ("295000ms", "115000ms")):
        props = probe._properties(arm)
        assert props["RuntimeMaxSec"] == runtime and props["TimeoutStartSec"] == "5000ms"
        assert props["Restart"] == "no" and props["KillMode"] == "control-group"
        assert props["StandardOutput"] == props["StandardError"] == "null"
    with pytest.raises(ValueError):
        probe._properties("science")
    with pytest.raises(ValueError):
        generated._generated_payload("other", device="cuda:0")


def profile():
    return dict(momentum_bytes=12, train_window_ns=1, eval_window_ns=1, batch_check_ns=1,
                post_step_check_ns=1, count_check_ns=1)


def test_control_never_forwards_private_extras(probe):
    public = dict(core_ms=10, peak_allocated=1, peak_reserved=2, **profile())
    worker = dict(public, private_sha256="a"*64)
    assert probe._public_metrics(worker, "a"*64) == public
    for change in (dict(private_sha256="b"*64), dict(loss=1), dict(peak_reserved=True),
                   dict(core_ms=-1), dict(science_executable=True), dict(momentum_bytes=0),
                   dict(train_window_ns=10_000_000), dict(count_check_ns=True)):
        with pytest.raises(RuntimeError, match="evidence mismatch"):
            probe._public_metrics(dict(worker, **change), "a"*64)


def test_forced_exit_requires_exact_manager_evidence(probe):
    stop = dict(Result="timeout", ExecMainCode="2", ExecMainStatus="15")
    crash = dict(Result="exit-code", ExecMainCode="1", ExecMainStatus="73")
    for case, code, state in (("stop", 1, stop), ("crash", 73, crash)):
        assert probe._exit_matches(case, code, state)
        assert not probe._exit_matches(case, 0, state)
        assert not probe._exit_matches(case, code, {})
        assert not probe._exit_matches(case, code, dict(state, ExecMainStatus="9"))
        assert not probe._exit_matches(probe.ARMS[0], code, state)


def test_separate_child_must_be_ready_before_stop(probe, tmp_path):
    probe.io._write_new(tmp_path, "ready", {"pid": 10})
    assert probe._markers(tmp_path, 2) == set()
    probe.io._write_new(tmp_path, "child", {"pid": 11})
    assert probe._markers(tmp_path, 2) == {10, 11}


def test_other_compute_user_blocks_before_launch(probe, monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "ROOT", tmp_path / "absent")
    monkeypatch.setattr(probe.host, "preflight", lambda: {"status": "READY"})
    monkeypatch.setattr(probe, "_gpu_pids", lambda: {1})
    with pytest.raises(RuntimeError, match="unavailable"):
        probe.probe("allocate")
    assert not probe.ROOT.exists()


def test_engineering_schedule_is_separate_and_fixed(probe, monkeypatch):
    monkeypatch.setattr(probe, "_device_uuid", lambda device: None)
    monkeypatch.setattr(probe.path, "_stream", lambda **kw: (None, {"partitions": {}}, None))
    for device, order in (("cpu", probe.ARMS), ("cuda:0", probe.ARMS + probe.ARMS[::-1])):
        slots, manifest = probe._session_plan(device)
        assert tuple(s["arm"] for s in slots) == order
        assert {s["seed"] for s in slots} == {13}
        assert manifest["registry_sha256"] == probe.digest(slots)
        assert manifest["kind"] == "D1A_ENGINEERING_SESSION_V1"
        assert not manifest["science_executable"]
    with pytest.raises(ValueError):
        probe._session_plan("science")


@pytest.fixture
def simulated(probe, tmp_path, monkeypatch):
    """Replace service and tensor production only. Exercise the real durable writer."""
    root = tmp_path / "engineering"
    monkeypatch.setattr(probe, "ROOT", root)
    monkeypatch.setattr(probe.host, "preflight", lambda: {"status": "READY"})
    monkeypatch.setattr(probe.path, "_stream", lambda **kw: (None, {"partitions": {}}, None))
    monkeypatch.setattr(probe.host, "_valid_cgroup_path", lambda group: True)
    monkeypatch.setattr(probe.host, "_show", lambda cmd, unit: {"ControlGroup": "/mock/" + unit, "InvocationID": "a"*32})
    monkeypatch.setattr(probe.host, "_wait_release", lambda *args: (True, True, True))
    monkeypatch.setattr(probe.host, "_proc_start_ticks", lambda pid: pid + 20)
    monkeypatch.setattr(probe.journal, "validate_payload", lambda *args: None)
    monkeypatch.setattr(probe.subprocess, "run", lambda *args, **kwargs: None)
    events = []
    original = probe.io._write_new

    def record(directory, name, data):
        result = original(directory, name, data)
        events.append(name)
        return result

    monkeypatch.setattr(probe.io, "_write_new", record)
    pid = 100
    read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda p, *a, **k: f"99 {pid}" if p.name == "cgroup.procs"
                        else read(p, *a, **k))

    class Service:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            self.returncode = 0
            return 0

    def launch(directory, arm, unit, device):
        nonlocal pid
        pid += 1
        assert events[-3:] == [f"{pid-101:03}.start", f"{pid-101:03}.dispatch", "start"]
        (directory / "guard").write_text("99")
        probe.io._write_new(directory, "ready", {"pid": pid})
        commitment = probe.io._write_new(directory, "private", {"batch_evidence_chain_sha256": "b"*64,
                                                    "arm": arm, "private_marker": True})
        probe.io._write_new(directory, "worker", dict(private_sha256=commitment, core_ms=1, **profile(),
                                          peak_allocated=0, peak_reserved=0))
        return Service()

    monkeypatch.setattr(probe, "_launch", launch)
    monkeypatch.setattr(probe, "_gpu_pids", lambda: pytest.fail("unexpected GPU access"))
    return root, events


def test_supervised_cpu_pair_orders_durable_records(probe, simulated):
    root, events = simulated
    report = probe.session("cpu")
    assert report["occupied_ms"] >= report["closure_ms"]
    assert not report["science_executable"] and "private_marker" not in repr(report)
    assert [s["case"] for s in report["services"]] == list(probe.ARMS)
    assert events.index("000.running") < events.index("pending-go") < events.index("release")
    assert events.index("release") < events.index("000.private") < events.index("000.commit")
    assert events.index("000.commit") < events.index("001.start")
    assert events[-4:] == ["close", "receipt", "verified", "accounted"]
    assert (root / report["session"] / "journal" / "001.private").exists()


def test_unknown_release_blocks_second_service(probe, simulated, monkeypatch):
    root, events = simulated
    monkeypatch.setattr(probe.host, "_wait_release", lambda *args: (False, False, False))
    with pytest.raises(RuntimeError, match="blocked") as exc:
        probe.session("cpu")
    assert exc.value.__context__ is None
    assert "001.start" not in events and "verified" not in events
    session = next(p for p in root.iterdir() if (p / "journal").is_dir())
    receipt, _ = probe.io._read(session, "receipt")
    assert receipt["status"] == "UNKNOWN_RELEASE" and receipt["not_started"] == 1
    assert not (session / "journal" / "000.private").exists()


def test_abort_timeout_still_checks_process_release(probe, simulated, monkeypatch):
    root, events = simulated
    checks = []

    def timeout(*args, **kwargs):
        raise probe.subprocess.TimeoutExpired("stop", 8)

    def verify(*args):
        checks.append("checked")
        return (False, False, False) if len(checks) == 1 else (True, True, True)

    monkeypatch.setattr(probe, "_request_abort", timeout)
    monkeypatch.setattr(probe.host, "_wait_release", verify)
    with pytest.raises(RuntimeError, match="blocked"):
        probe.session("cpu")
    assert checks == ["checked", "checked"]
    assert "001.start" not in events and "verified" not in events
    session = next(p for p in root.iterdir() if (p / "journal").is_dir())
    assert probe.io._read(session, "receipt")[0]["status"] == "UNKNOWN_RELEASE"


@pytest.mark.parametrize("damage", ["000.release", "observed", "receipt", "shift"])
def test_damage_after_closure_blocks_verification(probe, simulated, monkeypatch, damage):
    root, events = simulated
    check = probe._check_session

    def corrupt(directory, writer, receipt, metrics):
        if damage == "shift":
            service = root / metrics[0]["service"]
            start, _ = probe.io._read(service, "start")
            start["origin"] += 1
            start["deadline"] += 1
            (service / "start").write_bytes(probe.io._canonical(start))
            return check(directory, writer, receipt, metrics)
        victim = {"000.release": directory / damage, "receipt": directory.parent / damage,
                  "observed": root / metrics[0]["service"] / damage}[damage]
        victim.write_bytes(b"{}\n")
        return check(directory, writer, receipt, metrics)

    monkeypatch.setattr(probe, "_check_session", corrupt)
    with pytest.raises(RuntimeError, match="blocked") as exc:
        probe.session("cpu")
    assert exc.value.__context__ is None
    assert "receipt" in events and "blocked" in events and "verified" not in events


def test_profile_disjoint_windows_and_error_propagation(probe, monkeypatch):
    from types import SimpleNamespace
    times = iter((1, 3, 10, 14, 30, 32, 35, 38, 42, 43, 45))
    monkeypatch.setattr(probe.path.time, "clock_gettime_ns", lambda clock: next(times))
    seen = []

    def step(opt, args, kwargs):
        seen.append((opt, args, kwargs))

    def observe(phase):
        if phase == "invalid":
            raise ValueError("invalid batch")
        witness.pending_train = phase == "train"

    witness = SimpleNamespace(batch=observe, post_step=step, count=seen.append)
    measured = {}
    batch, post, count = probe.path._profile_callbacks(witness, measured)
    batch("train")
    post("optimizer", (), {})
    batch("eval")
    batch("eval")
    count("count")
    assert seen == [("optimizer", (), {}), "count"]
    assert measured == dict(train_window_ns=7, eval_window_ns=7, batch_check_ns=7,
                            post_step_check_ns=4, count_check_ns=1)
    with pytest.raises(ValueError, match="invalid batch"):
        batch("invalid")


def test_cleanup_waits_share_boottime_cutoff(probe, monkeypatch, tmp_path):
    from types import SimpleNamespace
    now = probe._worker_limit(0, probe.ARMS[1])
    limit = probe._cleanup_limit(0, probe.ARMS[1])
    assert limit - now == 8_000_000_000
    monkeypatch.setattr(probe.host, "_boottime_ns", lambda: now)
    waits = []

    def advance(timeout):
        nonlocal now
        waits.append(timeout)
        now += round(timeout * 1e9)

    def manager(directory, unit, deadline):
        advance(probe._remaining(deadline, 3))
        return True

    def release(*args):
        advance(2)
        return True, True, True

    def device(timeout):
        advance(timeout)
        return set()

    monkeypatch.setattr(probe, "_request_abort", manager)
    monkeypatch.setattr(probe.host, "_wait_release", release)
    monkeypatch.setattr(probe, "_gpu_pids", device)
    probe.io._write_new(tmp_path, "observed", {"group": "test", "identities": []})
    proc = SimpleNamespace(wait=advance)
    assert not probe._stop_and_check(tmp_path, "test", proc, "cuda:0", limit)
    assert waits == [3, 2, 2, 1] and now == limit
    assert not probe._stop_and_check(tmp_path, "test", proc, "cuda:0", limit)
    assert waits == [3, 2, 2, 1]


@pytest.mark.parametrize("now", [9, 120_000_000_010])
def test_stale_worker_rejected_before_cuda(probe, tmp_path, monkeypatch, now):
    case = probe.ARMS[1]
    probe.io._write_new(tmp_path, "start", {"case": case, "origin": 10})
    monkeypatch.setattr(probe.host, "_boottime_ns", lambda: now)
    monkeypatch.setattr(probe, "_allocate", lambda: pytest.fail("late allocation"))
    with pytest.raises(TimeoutError):
        probe._worker(tmp_path, case)


def test_late_go_blocks_training(probe, tmp_path, monkeypatch):
    monkeypatch.setattr(probe.guard, "admit", lambda start: None)
    case = probe.ARMS[1]
    probe.io._write_new(tmp_path, "start", {"case": case, "origin": 10, "device": "cuda:0"})
    probe.io._write_new(tmp_path, "go", {})
    monkeypatch.setattr(probe, "_check_dispatch", lambda *a: None)
    ticks = iter([10, 10, 120_000_000_010])
    monkeypatch.setattr(probe.host, "_boottime_ns", lambda: next(ticks))
    monkeypatch.setenv("INVOCATION_ID", "generated")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(probe, "_allocate", lambda: None)
    monkeypatch.setattr(probe, "_generated_payload", lambda *a, **k: pytest.fail("late training"))
    with pytest.raises(TimeoutError):
        probe._worker(tmp_path, case)


@pytest.mark.parametrize("field", ["ticks", "boot", "deadline", "origin"])
def test_guard_rejects_stale_identity_or_clock(probe, field, monkeypatch):
    guard = probe.guard
    monkeypatch.setattr(guard, "now", lambda: 10)
    monkeypatch.setattr(guard, "ticks", lambda pid: 5)
    monkeypatch.setattr(guard, "boot", lambda: "current")
    record = guard.reservation(10, 2000)
    guard.admit(record)
    record[field] = 11 if field == "origin" else 10
    with pytest.raises(RuntimeError, match="stale"):
        guard.admit(record)


@pytest.mark.parametrize("cut", [
    "claim", "manifest", "000.start", "000.dispatch", "start", "ready", "pending-go",
    "private", "worker", "release", "000.private", "000.terminal", "000.commit",
    "close", "receipt", "verified", "accounted",
])
def test_interrupt_never_reopens_session(probe, simulated, monkeypatch, cut):
    root, events = simulated
    original = probe.io._write_new

    def interrupt(directory, name, obj):
        head = original(directory, name, obj)
        if name == cut:
            raise KeyboardInterrupt
        return head

    monkeypatch.setattr(probe.io, "_write_new", interrupt)
    with pytest.raises(KeyboardInterrupt):
        probe.session("cpu")
    monkeypatch.setattr(probe.io, "_write_new", original)
    audit = probe.interruption_inventory("cpu")
    assert audit["status"] == "BLOCKED" and audit["withheld_ms"] == probe.journal.LIMIT_MS
    assert not audit["retry_allowed"] and not audit["release_verified"]
    if cut != "claim":
        assert audit["started"] == events.count("000.start") + events.count("001.start")
    before = events.copy()
    with pytest.raises(RuntimeError, match="blocked"):
        probe.session("cpu")
    assert events == before


@pytest.mark.parametrize("damage", ["empty", "wrong_hash", "wrong_pid", "wrong_invocation"])
def test_worker_rejects_bad_go(probe, tmp_path, monkeypatch, damage):
    monkeypatch.setenv("INVOCATION_ID", "a" * 32)
    start = {"unit": "abc.service"}
    reservation = probe.io._write_new(tmp_path, "start", start)
    pid = probe.os.getpid()
    observed = dict(group="/mock/abc.service", reservation_sha256=reservation,
                    invocation=("b" if damage == "wrong_invocation" else "a") * 32,
                    identities=[dict(pid=pid + int(damage == "wrong_pid"),
                                     start_ticks=probe.guard.ticks(pid))])
    head = probe.io._write_new(tmp_path, "observed", observed)
    if damage == "empty":
        (tmp_path / "go").touch()
    else:
        probe._publish_go(tmp_path, "0"*64 if damage == "wrong_hash" else head)
    with pytest.raises(ValueError):
        probe._check_go(tmp_path, start)


def test_orphan_dispatch_cannot_be_reclassified_as_unstarted(probe, simulated):
    root, _ = simulated
    report = probe.session("cpu")
    assert probe.interruption_inventory("cpu")["started"] == 2
    (root / report["session"] / "journal" / "001.start").unlink()
    audit = probe.interruption_inventory("cpu")
    assert "not_started" not in audit and "started" not in audit
    assert audit["status"] == "BLOCKED" and not audit["retry_allowed"]


def test_missing_device_cannot_downgrade_to_probe(probe, tmp_path, monkeypatch):
    arm = probe.ARMS[1]
    record = probe.guard.reservation(probe.guard.now(), 120000)
    probe.io._write_new(tmp_path, "start", dict(record, case=arm, index=0))
    monkeypatch.setenv("INVOCATION_ID", "a" * 32)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(probe, "_allocate", lambda: pytest.fail("unbound allocation"))
    with pytest.raises(ValueError, match="missing bound device"):
        probe._worker(tmp_path, arm)


def test_full_slot_index_fits_durable_reader(probe, tmp_path, monkeypatch):
    monkeypatch.setattr(probe.path, "_stream", lambda **kw: (None, {"partitions": {}}, None))
    _, manifest = probe._session_plan("cpu")
    manifest["slot_hashes"] = [probe.digest({"index": i}) for i in range(720)]
    probe.io._write_new(tmp_path, "manifest", manifest)
    assert probe.journal._read(tmp_path, "manifest")[0] == manifest


def test_late_publication_cannot_return_success(probe, simulated, monkeypatch):
    root, events = simulated
    original = probe.host._elapsed_ms
    monkeypatch.setattr(probe.host, "_elapsed_ms",
                        lambda origin: probe.journal.LIMIT_MS + 1 if "accounted" in events
                        else original(origin))
    with pytest.raises(RuntimeError, match="blocked"):
        probe.session("cpu")
    assert "accounted" in events
    assert not probe.interruption_inventory("cpu")["retry_allowed"]


def test_full_generated_dispatch_index(probe, simulated, monkeypatch):
    """Optional disk rehearsal. No tensor, GPU, actual draw or private outcome."""
    if probe.os.getenv("D1A_FULL_DISPATCH_CPU") != "1":
        pytest.skip("explicit 720-slot disk rehearsal only")
    plan = probe._session_plan

    def full(device):
        _, manifest = plan(device)
        slots = [dict(slot_id=f"engineering-{i}", arm=arm, seed=13)
                 for i, arm in enumerate((probe.ARMS + probe.ARMS[::-1]) * 180)]
        manifest.update(slot_hashes=[probe.digest(s) for s in slots],
                        registry_sha256=probe.digest(slots))
        return slots, manifest

    monkeypatch.setattr(probe, "_session_plan", full)
    report = probe.session("cpu")
    assert len(report["services"]) == 720
    assert probe.interruption_inventory("cpu")["started"] == 720


def test_deviation_records_untruncated_overrun(probe, simulated, monkeypatch):
    root, events = simulated
    elapsed = probe.host._elapsed_ms
    monkeypatch.setattr(probe.host, "_elapsed_ms",
                        lambda origin: 108000123 if "accounted" in events else elapsed(origin))
    with pytest.raises(RuntimeError, match="blocked"):
        probe.session("cpu")
    record, _ = probe.journal._read(root / probe._namespace("cpu"), "deviation")
    assert record["observed_ms"] == 108000123 and record["overrun"]
    assert not record["retry_allowed"] and not record["analysis_authorized"]


def test_study_hold_cannot_consume_claim(probe, tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ROOT", tmp_path / "engineering")
    monkeypatch.setattr(probe.host, "preflight", lambda: pytest.fail("premature preflight"))
    with pytest.raises(RuntimeError, match="SCIENCE_GPU_NO_GO"):
        probe._session("cuda:0", study=True)
    with pytest.raises(RuntimeError, match="SCIENCE_GPU_NO_GO"):
        probe.journal._claim_once(tmp_path, probe.STUDY, 1, {})
    assert not list(tmp_path.iterdir())


def test_study_registry_adapter_uses_detached_pins_without_dispatch(probe, monkeypatch):
    from synaploom.research import m13b_d1a_fullwidth_worker as worker
    from synaploom.research.m13b_d1a_seed_population import prospective_population
    population = prospective_population([13])
    registry = probe.journal.contract.registry_candidate([1000000, 1000001]*180, population)
    monkeypatch.setattr(probe, "_device_uuid", lambda device: "mock")
    monkeypatch.setattr(probe, "_role_pins", lambda: {"driver":"mock"})
    frozen = dict(runtime=probe._role_pins(), registry=registry, population=population, registry_sha256=probe.digest(registry),
                  device_uuid="mock", guard_sha256=probe.host._sha(probe.GUARD.read_bytes()),
                  launcher_sha256=probe.host._sha(probe.SCRIPT.read_bytes()),
                  cleanup_commit_margin_ms=10000, close_reserve_ms=10000,
                  pins=dict(source_inventory_sha256=probe.path._digest(probe.path.source_inventory()),
                            original_row_manifest_sha256=probe.REVIEWED_WITNESS,
                            feature_sha256=worker.H1A2_FEATURE_SHA256,
                            fixed_mask_sha256=worker.REVIEWED_MASK_CANDIDATE,
                            admitted_row_manifest_sha256=worker.REVIEWED_ROW_CANDIDATE))
    slots, manifest = probe._bind_study(frozen)
    assert slots == registry["slots"] and len(slots) == 720
    assert len(probe.io._canonical(manifest)) < 65536
    assert manifest["registry_sha256"] == frozen["registry_sha256"]
    assert manifest["slots_sha256"] == probe.digest(slots)
    with pytest.raises(ValueError, match="identity mismatch"):
        probe._bind_study(dict(frozen, pins=dict(frozen["pins"], original_row_manifest_sha256="b"*64)))
    for field in ("guard_sha256", "launcher_sha256", "device_uuid", "registry_sha256"):
        with pytest.raises(ValueError):
            probe._bind_study(dict(frozen, **{field: "c"*64}))


def test_study_analysis_hold_before_io(probe, tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ROOT", tmp_path / "absent")
    with pytest.raises(RuntimeError, match="SCIENCE_GPU_NO_GO"):
        probe._analyze_closed_study({})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("damage", ["none", "missing_return", "changed_return", "truncate", "missing", "deviation", "late",
                                    "foreign", "gap", "bad_hash", "wrong_uuid", "no_worker", "late_release"])
def test_detached_control_replay(probe, tmp_path, damage):
    import json
    from hashlib import sha256
    write = probe.io._write_new
    root = tmp_path / "test"
    root.mkdir()
    token = "b" * 32
    service = tmp_path / token
    service.mkdir()
    write(service, "start", {"origin": 0})
    write(service, "observed", {"elapsed_ms": 2, "identities": [{"pid": 42, "start_ticks": 1}]})
    unit = "synaploom-generated-" + token + ".service"
    manifest = dict(device_uuid="device", slot_hashes=["slot"])
    claim = write(root, "claim", dict(origin_ns=0, manifest_sha256=probe.digest(manifest)))
    metrics = [dict(service=token, worker_end_ms=2, release_ms=3)]
    receipt = dict(close_ms=3, status="COMPLETE", not_started=0)
    verified = write(root, "verified", dict(receipt_sha256=probe.digest(receipt),
                     claim_sha256=claim, metrics_sha256=probe.digest(metrics), service_count=1))
    accounted = write(root, "accounted", dict(verified_sha256=verified, claim_sha256=claim,
                                             through_verification_ms=4))
    rows = [dict(unit=u, graphics={"1/2":100}, uuid="device", util=12, temp=50, free=9000,
                 boottime_ns=i*1000000, offset_ns=2, gap_ns=1000000, fault=None,
                 compute=[42] if u else []) for i, u in enumerate((None, unit, None), 1)]
    if damage == "late_release":
        rows[2].update(boottime_ns=4000000, gap_ns=2000000)
    if damage == "foreign":
        rows[1]["compute"] = [55]
    if damage == "gap":
        rows[2]["gap_ns"] += 1
    if damage == "no_worker":
        rows[1]["compute"] = []
    if damage == "wrong_uuid":
        rows[2]["uuid"] = "other"
    data = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
    (root / "telemetry").write_bytes(data[:-1] if damage == "truncate" else data)
    end = write(root, "monitor-end", dict(samples=3, accounted_sha256=accounted,
                telemetry_sha256=sha256(data).hexdigest(), through_shutdown_ms=5))
    terminal = write(tmp_path, "test.terminal", dict(claim_sha256=claim,
                     monitor_end_sha256=end, through_publication_ms=6))
    detached = dict(terminal_sha256=terminal, session="test", occupied_ms=7, analysis_authorized=False)
    if damage == "late":
        detached["occupied_ms"] = probe.journal.LIMIT_MS + 1
    if damage == "bad_hash":
        detached["terminal_sha256"] = "0"*64
    if damage != "missing_return":
        write(tmp_path, "test.return", detached)
    if damage == "changed_return":
        detached["occupied_ms"] += 1
    if damage == "missing":
        (root / "accounted").unlink()
    if damage == "deviation":
        (root / "deviation").touch()
    if damage == "none":
        assert probe._verify_terminal(root, detached, manifest, metrics, receipt) == claim
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            probe._verify_terminal(root, detached, manifest, metrics, receipt)


def test_role_specific_runtime_identity(probe, monkeypatch):
    for visibility, expected in (("", probe.SUPERVISOR_RUNTIME), ("0", probe.WORKER_RUNTIME)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)
        actual = dict(runtime_sha256=expected, driver="test")
        monkeypatch.setattr(probe, "_runtime_pins", lambda: actual)
        assert probe._role_pins() == dict(runtime_sha256=probe.SUPERVISOR_RUNTIME,
                                          worker_sha256=probe.WORKER_RUNTIME, driver="test")
        for bad in ("f"*64, probe.WORKER_RUNTIME if not visibility else probe.SUPERVISOR_RUNTIME):
            actual["runtime_sha256"] = bad
            with pytest.raises(ValueError, match="unqualified"):
                probe._role_pins()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(ValueError, match="unqualified"):
        probe._role_pins()


def test_pair_requires_hidden_supervisor_before_claim(probe, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="hidden CUDA"):
        probe._session("cuda:0", terminal_pair=True)


def test_study_scale_terminal_replay(probe, tmp_path):
    """Generated near-ceiling telemetry with alternating arm durations."""
    import hashlib
    import json
    import os
    import time
    if os.getenv("D1A_FULL_DISPATCH_CPU") != "1":
        pytest.skip("opt-in disk and timing rehearsal")
    root = tmp_path / "replay"
    root.mkdir()
    write = probe.io._write_new
    metrics = []
    manifest = dict(device_uuid="fixture", slot_hashes=["slot"]*720)
    claim = write(root, "claim", dict(origin_ns=0, manifest_sha256=probe.digest(manifest)))
    stamp = count = 0
    with (root / "telemetry").open("wb") as log:
        def sample(unit=None):
            nonlocal stamp, count
            stamp += 750
            count += 1
            row = dict(boottime_ns=stamp*10**6, gap_ns=750000000, offset_ns=5,
                       uuid="fixture", graphics={f"{j}/1": 50 for j in range(12)},
                       compute=[42] if unit else [], unit=unit, util=15, fault=None,
                       free=10000, temp=60)
            log.write(json.dumps(row).encode()+b"\n")

        sample()
        for i in range(720):
            token = f"{i:032x}"
            service = tmp_path / token
            service.mkdir()
            write(service, "start", dict(origin=stamp*10**6))
            write(service, "observed", dict(elapsed_ms=750, identities=[dict(pid=42, start_ticks=i+1)]))
            samples = 278 if i % 4 in (0, 3) else 118
            for _ in range(samples):
                sample(f"synaploom-generated-{token}.service")
            sample()
            metrics.append(dict(service=token, worker_end_ms=samples*750, release_ms=(samples+1)*750))
    receipt = dict(close_ms=stamp, status="COMPLETE", not_started=0)
    start = time.monotonic()
    verified = write(root, "verified", dict(receipt_sha256=probe.digest(receipt), service_count=720,
                     claim_sha256=claim, metrics_sha256=probe.digest(metrics)))
    accounted = write(root, "accounted", dict(verified_sha256=verified, claim_sha256=claim,
                                             through_verification_ms=stamp))
    with (root / "telemetry").open("rb") as log:
        checksum = hashlib.file_digest(log, "sha256").hexdigest()
    end = write(root, "monitor-end", dict(samples=count, accounted_sha256=accounted,
                telemetry_sha256=checksum, through_shutdown_ms=stamp))
    terminal = write(tmp_path, "replay.terminal", dict(claim_sha256=claim,
                     monitor_end_sha256=end, through_publication_ms=stamp))
    detached = dict(terminal_sha256=terminal, session="replay", occupied_ms=stamp, analysis_authorized=False)
    write(tmp_path, "replay.return", detached)
    assert probe._verify_terminal(root, detached, manifest, metrics, receipt) == claim
    print(count, stamp, time.monotonic()-start)


@pytest.mark.parametrize("fail_at", ["000.dispatch", "start", "launch"])
def test_before_running_failure_preserves_attempt(probe, simulated, monkeypatch, fail_at):
    root, events = simulated
    original = probe.io._write_new

    def inject(directory, name, value):
        if name == fail_at:
            raise OSError("interruption")
        return original(directory, name, value)

    def launch(*args):
        assert fail_at == "launch"
        raise OSError("launch outcome unknown")

    monkeypatch.setattr(probe.io, "_write_new", inject)
    monkeypatch.setattr(probe, "_launch", launch)
    monkeypatch.setattr(probe, "_request_abort", lambda *a: pytest.fail("unowned stop"))
    with pytest.raises(RuntimeError, match="blocked"):
        probe.session("cpu")
    session = root / probe._namespace("cpu")
    result, _ = probe.journal._read(session, "000.interrupted")
    assert result["status"] == ("UNKNOWN_RELEASE" if fail_at == "launch" else "NOT_LAUNCHED")
    assert result["journal_start"] == probe.journal._read(session / "journal", "000.start")[1]
    assert result["failure_sha256"] == probe.journal._read(root / result["service"], "blocked")[1]
    assert "001.start" not in events and "verified" not in events


    assert probe.interruption_inventory("cpu")["started"] == 1
    (session / "journal/000.start").unlink()
    assert "started" not in probe.interruption_inventory("cpu")


def test_cleanup_never_stops_a_unit_by_name(probe, tmp_path, monkeypatch):
    root = tmp_path / ("1"*32)
    root.mkdir()
    unit = "synaploom-generated-" + root.name + ".service"
    head = probe.io._write_new(root, "start", dict(unit=unit, case=probe.ARMS[0]))
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: pytest.fail("manager stop"))
    limit = probe.host._boottime_ns()+10**9
    assert not probe._request_abort(root, "other", limit)
    assert not (root / "abort").exists()
    assert probe._request_abort(root, unit, limit)
    assert probe.journal._read(root, "abort")[0] == {"reservation_sha256": head}


@pytest.mark.parametrize("elapsed", [8, 108000001])
def test_final_sync_accounting(probe, tmp_path, monkeypatch, elapsed):
    root = tmp_path / "fixture"
    root.mkdir()
    before = dict(session=root.name, occupied_ms=7, analysis_authorized=False)
    order = []

    def verify(*args):
        assert (tmp_path / "fixture.return").exists()
        order.append("verified")

    def clock(origin):
        assert order == ["verified"]
        return elapsed

    monkeypatch.setattr(probe, "_verify_terminal", verify)
    monkeypatch.setattr(probe.host, "_elapsed_ms", clock)
    if elapsed > probe.journal.LIMIT_MS:
        with pytest.raises(TimeoutError, match="late return"):
            probe._publish_return(root, before, {}, [], {}, 0)
    else:
        observation = probe._publish_return(root, before, {}, [], {}, 0)
        assert probe._observed_return(root, observation)["occupied_ms"] == 7
        with pytest.raises(ValueError):
            probe._observed_return(root, dict(observation, witness="0"*64))
        assert observation["occupied_ms"] == elapsed
    with pytest.raises(ValueError, match="post-sync"):
        probe._observed_return(root, before)


def test_private_handoff_does_not_publish_or_retry(probe, monkeypatch, capsys):
    with pytest.raises(RuntimeError, match="SCIENCE_GPU_NO_GO"):
        probe._private_study_and_analysis()
    calls = []
    observation = object()

    def session(device, *, study):
        calls.append((device, study))
        return observation

    def analyze(value):
        assert value is observation
        raise ValueError("private payload")

    monkeypatch.setattr(probe, "_session", session)
    monkeypatch.setattr(probe, "_analyze_closed_study", analyze)
    with pytest.raises(RuntimeError, match="blocked") as caught:
        probe._private_study_and_analysis()
    assert caught.value.__context__ is None
    assert calls == [("cuda:0", True)]
    assert capsys.readouterr() == ("", "")
