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


def test_integrated_envelope_charges_gaps_and_separate_worst_intervals():
    p, f = timing.ARMS
    traces = [(p, 110, 111), (f, 50, 56), (f, 55, 60), (p, 100, 120)]
    # 53 ms outside measured slots plus 4 ms of possible rounding.
    pair = timing.integrated_envelope(traces, occupied_ms=400)
    assert pair == {p: (110, 188), f: (55, 119)}
    assert 2 * sum(t[1] for t in pair.values()) >= 400
    for invalid in (traces[:3], traces[1:] + traces[:1], [(p, True, 110)] + traces[1:]):
        with pytest.raises(ValueError):
            timing.integrated_envelope(invalid, occupied_ms=400)
    with pytest.raises(ValueError):
        timing.integrated_envelope(traces, occupied_ms=340)


def test_integrated_measurements_do_not_establish_uniform_feasibility():
    p, f = timing.ARMS
    pair = timing.integrated_envelope(
        [(p, 119184, 119266), (f, 56085, 56152), (f, 55856, 55987), (p, 116692, 116792)],
        occupied_ms=348580)
    assert pair == {p: (119184, 119672), f: (56085, 56604)}
    base, _, stress, edge, fixed, progressive = timing.stress_table(pair)
    assert base["occupied_ms"] == 63_479_360 and stress["occupied_ms"] == 95_209_400
    assert edge["status"] == "REPLAY_FITS" and timing.LIMIT_MS - edge["occupied_ms"] == 98_440
    assert fixed["status"] == progressive["status"] == "TIMEOUT"
    earlier = timing.stress_table({p: (124508, 124996), f: (57459, 57978)})[3]
    assert earlier["status"] == "RESERVATION_BLOCK" and earlier["not_started"] == 26
