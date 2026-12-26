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


def test_control_never_forwards_private_extras(probe):
    public = dict(core_ms=10, peak_allocated=1, peak_reserved=2)
    worker = dict(public, private_sha256="a"*64)
    assert probe._public_metrics(worker, "a"*64) == public
    for change in (dict(private_sha256="b"*64), dict(loss=1), dict(peak_reserved=True),
                   dict(core_ms=-1), dict(science_executable=True)):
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
