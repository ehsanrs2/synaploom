"""Tests for the systemd CPU fixture. Host execution is explicit opt-in only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from synaploom.research import m13b_d1a_systemd_cpu_supervisor as supervisor

RUN_HOST_TESTS = os.environ.get("SYNAPLOOM_RUN_SYSTEMD_CPU_QUALIFICATION") == "1"


def _record_minimal_unclosed(root: Path) -> None:
    root.mkdir(mode=0o700)
    (root / "markers").mkdir(mode=0o700)
    lock = os.open(root / "session.lock", os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(lock)
    manifest = {
        "kind": supervisor.KIND, "slot_id": supervisor.SLOT_ID,
        "runtime_ms": supervisor.RUNTIME_MS, "startup_ms": supervisor.STARTUP_MS,
        "stop_ms": supervisor.STOP_MS,
        "purpose": "fixed_cpu_process_tree_timeout_only",
        "science_executable": False, "gpu_executed": False,
        "training_executed": False, "protected_data_opened": False,
    }
    manifest_sha = supervisor._write_new(root, "manifest.json", manifest)
    supervisor._write_new(root, "0.start.json", {
        "slot_id": supervisor.SLOT_ID,
        "unit": supervisor.UNIT_PREFIX + "a" * 32 + ".service",
        "start_ms": 1, "previous_sha256": manifest_sha,
    })


def test_preflight_is_read_only_and_science_disabled():
    report = supervisor.preflight()
    assert report["science_executable"] is False
    assert report["gpu_authorized"] is False
    assert isinstance(report["problems"], list)


def test_systemd_argv_is_fixed_shell_free_and_cgroup_scoped(tmp_path):
    unit = supervisor.UNIT_PREFIX + "a" * 32 + ".service"
    argv = supervisor._systemd_argv(
        unit, tmp_path / "child.json", tmp_path / "ready.json",
        systemd_run="/usr/bin/systemd-run",
    )
    assert argv[0] == "/usr/bin/systemd-run"
    assert "--user" in argv and "--no-block" in argv
    assert "--property=KillMode=control-group" in argv
    assert "--property=KillSignal=SIGTERM" in argv
    assert "--property=TimeoutStopFailureMode=terminate" in argv
    assert "--property=Restart=no" in argv
    assert f"--property=RuntimeMaxSec={supervisor.RUNTIME_MS}ms" in argv
    assert f"--property=TimeoutStopSec={supervisor.STOP_MS}ms" in argv
    assert "--setenv=CUDA_VISIBLE_DEVICES=" in argv
    assert "-c" in argv
    assert "shell=True" not in argv
    assert not any("bash" in item or "sh -c" in item for item in argv)
    with pytest.raises(ValueError):
        supervisor._systemd_argv(
            "not-a-synaploom-unit", tmp_path / "a", tmp_path / "b",
            systemd_run="/usr/bin/systemd-run",
        )


def test_cgroup_empty_or_removed_checks_population_and_processes(tmp_path):
    uid = os.getuid()
    cgroup = (
        f"/user.slice/user-{uid}.slice/user@{uid}.service/"
        "app.slice/synaploom-d1a-cpu-test.service"
    )
    target = tmp_path.joinpath(*Path(cgroup.lstrip("/")).parts)
    target.mkdir(parents=True)
    (target / "cgroup.procs").write_text("", encoding="ascii")
    (target / "cgroup.events").write_text("populated 0\n", encoding="ascii")
    assert supervisor._cgroup_empty_or_removed(cgroup, tmp_path)
    (target / "cgroup.procs").write_text("123\n", encoding="ascii")
    assert not supervisor._cgroup_empty_or_removed(cgroup, tmp_path)
    (target / "cgroup.procs").write_text("", encoding="ascii")
    (target / "cgroup.events").write_text("populated 1\n", encoding="ascii")
    assert not supervisor._cgroup_empty_or_removed(cgroup, tmp_path)
    import shutil
    shutil.rmtree(target)
    assert supervisor._cgroup_empty_or_removed(cgroup, tmp_path)


def test_unclosed_durable_start_is_blocked_without_repair(tmp_path):
    root = tmp_path / "session"
    _record_minimal_unclosed(root)
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    report = supervisor.inspect_fixture(root)
    after = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    assert report["status"] == "UNCLOSED_BLOCKED"
    assert report["retry_allowed"] is False
    assert report["science_executable"] is False
    assert before == after


def test_corrupt_start_fails_closed(tmp_path):
    root = tmp_path / "session"
    _record_minimal_unclosed(root)
    path = root / "0.start.json"
    row = json.loads(path.read_text(encoding="ascii"))
    row["unit"] = "attacker.service"
    path.write_bytes(supervisor._canonical(row))
    assert supervisor.inspect_fixture(root)["status"] == "CORRUPT_BLOCKED"


@pytest.mark.skipif(not RUN_HOST_TESTS, reason="owner-host systemd qualification is explicit opt-in")
def test_owner_host_systemd_timeout_kills_complete_process_tree(tmp_path):
    root = tmp_path / "normal-session"
    report = supervisor.run_fixture(root)
    assert report["status"] == "TIMEOUT_TREE_RELEASE_PASS"
    assert report["qualification_pass"] is True
    assert report["process_tree_release_verified"] is True
    assert report["cgroup_empty_or_removed"] is True
    assert report["process_identities_absent"] is True
    assert report["gpu_release_verified"] is False
    assert report["science_executable"] is False


@pytest.mark.skipif(not RUN_HOST_TESTS, reason="owner-host systemd qualification is explicit opt-in")
def test_owner_host_systemd_cleans_live_tree_after_supervisor_sigkill(tmp_path):
    root = tmp_path / "crashed-session"
    marker = tmp_path / "supervisor-ready.json"
    source_root = str(Path(supervisor.__file__).resolve().parents[2])
    script = (
        "import sys,time\n"
        "sys.path.insert(0,sys.argv[1])\n"
        "from pathlib import Path\n"
        "from synaploom.research import m13b_d1a_systemd_cpu_supervisor as s\n"
        "s._run_fixture(Path(sys.argv[2]),"
        "pause_after_running_marker=Path(sys.argv[3]))\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-I", "-c", script,
         source_root, str(root), str(marker)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, close_fds=True,
    )
    unit = None
    try:
        deadline = time.monotonic() + 15
        while not marker.is_file():
            if parent.poll() is not None or time.monotonic() >= deadline:
                pytest.fail("supervisor did not reach durable running marker")
            time.sleep(.02)
        running = json.loads(marker.read_text(encoding="ascii"))
        unit = running["unit"]
        identities = running["processes"]
        assert all(supervisor._identity_alive(item) for item in identities)
        parent.kill()
        parent.wait(timeout=5)
        final = supervisor._wait_terminal(
            supervisor._which_required("systemctl"), unit,
            time.monotonic() + 12,
        )
        released, cgroup_empty, identities_absent = supervisor._wait_release(
            running["cgroup_path"], identities,
            time.monotonic() + supervisor.OBSERVE_MS / 1000,
        )
        assert final.get("Result") == "timeout"
        assert final.get("ExecMainCode") == "2"
        assert final.get("ExecMainStatus") == "9"
        assert released and cgroup_empty and identities_absent
        report = supervisor.inspect_fixture(root)
        assert report["status"] == "UNCLOSED_BLOCKED"
        assert report["retry_allowed"] is False
        assert report["science_executable"] is False
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if unit is not None:
            supervisor._cleanup_unit(unit)


def test_candidate_matches_exercised_process_tree_stop_policy(tmp_path):
    from synaploom.research import m13b_d1a_supervisor_contract as candidate

    argv = supervisor._systemd_argv(
        supervisor.UNIT_PREFIX + "b"*32 + ".service", tmp_path / "child",
        tmp_path / "ready", systemd_run="/usr/bin/systemd-run")
    props = dict(item.removeprefix("--property=").split("=", 1)
                 for item in argv if item.startswith("--property="))
    for arm in candidate.ARMS:
        unit = candidate.systemd_service_properties(
            arm, startup_ms=supervisor.STARTUP_MS, stop_ms=supervisor.STOP_MS,
            cleanup_commit_margin_ms=supervisor.OBSERVE_MS)
        assert unit["TimeoutStopFailureMode"] == "terminate"
        assert unit["KillSignal"] == "SIGTERM" and unit["FinalKillSignal"] == "SIGKILL"
        for key, value in unit.items():
            if key != "RuntimeMaxSec":
                assert props[key] == value
