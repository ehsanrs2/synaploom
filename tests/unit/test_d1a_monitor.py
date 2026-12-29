import pytest
from synaploom.research import m13b_d1a_monitor as monitor

BASE = dict(uuid="a", graphics={"1/2": 100}, compute=[], temp=55, free=9000,
            gap_ns=1, offset_ns=2, util=15)


@pytest.mark.parametrize("change", [
    {"uuid":"b"}, {"free":2047}, {"temp":80}, {"graphics":{"1/3":1}},
    {"graphics":{"1/2":613}}, {"compute":[4, 5]}, {"gap_ns":3000000001},
    {"offset_ns":100000003},
])
def test_interference(change):
    assert monitor.violation(BASE, BASE | change, {4}, 0)


def test_idle_and_worker():
    assert not monitor.violation(BASE, BASE | dict(compute=[4], util=100), {4}, 0)
    assert monitor.violation(BASE, BASE, set(), 3)
    assert monitor.violation(BASE, BASE | dict(util=41), set(), 1, True)


def test_fault_latched(tmp_path, monkeypatch):
    from types import SimpleNamespace
    m = monitor.Monitor(tmp_path, "a")
    m.inhibitor = SimpleNamespace(poll=lambda: None)
    with (tmp_path / "log").open("w") as m.log:
        monkeypatch.setattr(monitor, "snapshot", lambda: BASE | dict(compute=[99]))
        with pytest.raises(RuntimeError, match="foreign_compute"):
            m.sample()
        monkeypatch.setattr(monitor, "snapshot", lambda: BASE.copy())
        with pytest.raises(RuntimeError, match="foreign_compute"):
            m.sample()


def test_durable_inventory_prefix_cannot_be_removed(tmp_path, monkeypatch):
    from types import SimpleNamespace
    m = monitor.Monitor(tmp_path, "a")
    m.inhibitor = SimpleNamespace(poll=lambda: None)
    path = tmp_path / "telemetry"
    monkeypatch.setattr(monitor, "snapshot", BASE.copy)
    with path.open("w") as m.log:
        m.sample()
        m.sample()
    assert m.samples == 2 and m.verify_log() == m.hasher.hexdigest()
    path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
    with pytest.raises(ValueError, match="telemetry damaged"):
        m.verify_log()
