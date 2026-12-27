from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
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
    blocked = scenario(close_ms=timing.LIMIT_MS - expected + 201)
    assert blocked["status"] == "RESERVATION_BLOCK" and blocked["occupied_ms"] <= timing.LIMIT_MS
    assert scenario(close_ms=timing.LIMIT_MS)["status"] == "BUDGET_EXHAUSTED"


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
        assert scenario(setup_ms=start - 200, timeout_at=index)["occupied_ms"] == timing.LIMIT_MS
        assert scenario(setup_ms=start - 199, timeout_at=index)["status"] == "RESERVATION_BLOCK"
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
    # Earlier replay charged closure only after the final admission. The
    # last worker plus cleanup fits here, but leaves <10 s for closure.
    assert edge["status"] == "RESERVATION_BLOCK" and edge["attempts"] == 719
    assert edge["occupied_ms"] == 107_698_117
    assert edge["occupied_ms"] - 10000 + 310000 <= timing.LIMIT_MS < edge["occupied_ms"] + 310000
    assert fixed["status"] == progressive["status"] == "TIMEOUT"
    earlier = timing.stress_table({p: (124508, 124996), f: (57459, 57978)})[3]
    assert earlier["status"] == "RESERVATION_BLOCK" and earlier["not_started"] == 26


def test_multi_session_limits_include_first_fixed_after_idle():
    p, f = timing.ARMS
    # Max exit over all sessions, max post-exit tail from the two integrated
    # sessions, and worst whole-session residual (including rounding) per slot.
    unprofiled = [(p, 119184, 119266), (f, 56085, 56152), (f, 55856, 55987), (p, 116692, 116792)]
    profiled = [(p, 117172, 117280), (f, 56144, 56227), (f, 55548, 55636), (p, 117431, 117508)]
    residual = max(total - sum(t[2] - 1 for t in trace) for total, trace in
                   [(348580, unprofiled), (347013, profiled)])
    assert residual == 387
    pair = {}
    for arm, other_exit in [(p, 124508), (f, 58848)]:
        group = [(end, stop) for case, end, stop in unprofiled + profiled if case == arm]
        exit_ms = max([other_exit] + [e for e, _ in group])
        tail = max(stop - end for end, stop in group) + 1
        pair[arm] = exit_ms, exit_ms + tail + residual
    assert pair == {p: (124508, 125004), f: (58848, 59367)}
    results = timing.stress_table(pair)
    assert [r["occupied_ms"] for r in results[:3]] == [66393560, 82987040, 99580520]
    assert results[3]["not_started"] == 32
    assert results[4]["status"] == results[5]["status"] == "TIMEOUT"
    traces = [pair[p], pair[f], pair[f], pair[p]] * 180
    for pct, expected in ((162, 720), (163, 718)):
        result = timing.replay(traces, setup_ms=10000, margin_ms=10000, close_ms=10000,
                               stress_percent=pct)
        # Independently sum pre-slot elapsed times. A 420-second pair of
        # individual caps does not substitute for the actual ordered ledger.
        used = 10000
        for index, (arm, (end, through)) in enumerate(zip((p, f, f, p) * 180, traces)):
            reservation = 310000 if arm == p else 130000
            if used + reservation + 10000 > 108000000:
                assert index == expected
                break
            used += ceil(Fraction(end * pct, 100)) + ceil(Fraction((through - end) * pct, 100))
        assert result["attempts"] == expected
        assert result["occupied_ms"] == used + 10000


def test_guarded_trace_and_historical_envelope():
    p, f = timing.ARMS
    observed = [(p, 120063, 120095), (f, 56261, 56291),
                (f, 56655, 56689), (p, 120065, 120094)]
    bounds = timing.integrated_envelope(observed, occupied_ms=353461)
    assert bounds == {p: (120065, 120394), f: (56655, 56986)}
    historical = {p: (124508, 125004), f: (58848, 59367)}
    for arm in timing.ARMS:
        end, total = bounds[arm]
        old_end, old_total = historical[arm]
        assert end <= old_end and total - end <= old_total - old_end
    rows = timing.stress_table(historical)
    assert [r["attempts"] for r in rows] == [720, 720, 720, 688, 719, 720]
