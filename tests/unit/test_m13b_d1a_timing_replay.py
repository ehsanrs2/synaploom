from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[2] / "experiments/scripts/m13b_d1a_timing_replay.py"
spec = spec_from_file_location("timing_replay", script)
timing = module_from_spec(spec)
spec.loader.exec_module(timing)


def scenario(**kwargs):
    options = dict(setup_ms=100, margin_ms=1000, close_ms=200)
    return timing.replay([(1000, 1100)] * 720, **(options | kwargs))


def test_all_times_and_closure_charged():
    expected = 720 * 1100 + 300
    assert scenario() == dict(status="REPLAY_FITS", occupied_ms=expected, attempts=720,
                              not_started=0, science_executable=False)
    assert scenario(stress_percent=125)["occupied_ms"] == 720 * 1375 + 300
    assert scenario(close_ms=timing.LIMIT_MS - expected + 201)["status"] == "BUDGET_EXHAUSTED"


@pytest.mark.parametrize("index,limit", [(718, 120000), (719, 300000)])
def test_last_two_timeouts_stop_and_charge_cleanup(index, limit):
    result = scenario(timeout_at=index)
    assert result["status"] == "TIMEOUT"
    assert result["attempts"] == index + 1 and result["not_started"] == 719 - index
    assert result["occupied_ms"] == 300 + index * 1100 + limit + 1000
    start = timing.LIMIT_MS - index * 1100 - limit - 1000
    if index == 719:
        # Last progressive slot is the most restrictive reservation in this trace.
        assert scenario(setup_ms=start, timeout_at=index, close_ms=0)["occupied_ms"] == timing.LIMIT_MS
        assert scenario(setup_ms=start + 1)["status"] == "RESERVATION_BLOCK"
        assert scenario(setup_ms=start + 1)["not_started"] == 1


def test_fail_closed_on_malformed_or_late_intervals():
    for traces in ([(1, 1)] * 719, [(2, 1)] * 720, [(True, 2)] * 720):
        with pytest.raises(ValueError):
            timing.replay(traces, setup_ms=0, margin_ms=100, close_ms=0)
    for trace, status in (((300001, 300010), "TIMEOUT"), ((300000, 300101), "LATE_COMMIT")):
        result = timing.replay([trace] * 720, setup_ms=0, margin_ms=100, close_ms=0)
        assert result["status"] == status and result["attempts"] == 1


def test_stress_table_maintains_alternating_slots():
    slow, fast = timing.ARMS
    table = timing.stress_table({slow: (120000, 121000), fast: (58000, 59000)})
    assert table[0]["occupied_ms"] == 360 * 180000 + 20000
    assert [row["status"] for row in table] == [
        "REPLAY_FITS", "REPLAY_FITS", "REPLAY_FITS", "RESERVATION_BLOCK",
        "TIMEOUT", "TIMEOUT"]
    assert table[-1]["occupied_ms"] == 330000 + (360 * 180000 - 121000) * 3 // 2
