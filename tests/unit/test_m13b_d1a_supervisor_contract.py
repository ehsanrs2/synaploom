from copy import deepcopy

import pytest

from synaploom.research import m13b_d1a_supervisor_contract as q
from synaploom.research.m13b_d1a_seed_population import prospective_population


@pytest.fixture
def bound():
    population=prospective_population([13,17,41])
    # Deterministic repeated constants, NOT a scientific draw.
    registry=q.registry_candidate([population["minimum"]]*360,population)
    return registry, {"population":population,
                      "expected_registry_sha256":q.digest(registry),
                      "cleanup_commit_margin_ms":1000}


def record(slot,start):
    return {"slot_id":slot["slot_id"],"start_ms":start,
            "worker_end_ms":start+10,"release_ms":start+20,
            "commit_ms":start+30,"state":"COMPLETE",
            "release_evidence_sha256":"a"*64,"sealed_outcome_sha256":"b"*64}


def test_real_shape_and_duplicate_identity(bound):
    registry,kw=bound
    slots=q.bind_registry(registry,population=kw["population"],
                          expected_registry_sha256=kw["expected_registry_sha256"])
    assert len(slots)==720 and len({s["slot_id"] for s in slots})==720
    assert len({s["seed"] for s in slots})==1
    assert [s["arm"] for s in slots[:4]]==[q.ARMS[0],q.ARMS[1],q.ARMS[1],q.ARMS[0]]
    bad=deepcopy(registry)
    bad["slots"][2]["draw_index"]=True
    with pytest.raises(ValueError):
        q.bind_registry(bad,population=kw["population"],
                        expected_registry_sha256=q.digest(bad))
    with pytest.raises(ValueError):
        q.registry_candidate([20261026]*360,kw["population"])


def test_manager_and_budget():
    props=q.systemd_service_properties(q.ARMS[0],startup_ms=1000,stop_ms=200,
                                      cleanup_commit_margin_ms=1000)
    assert props["RuntimeMaxSec"]=="299000ms"
    assert props["Restart"]=="no" and props["KillMode"]=="control-group"
    assert props["NotifyAccess"]=="none"
    limit=q.LIMIT_MS-q.TIMEOUT_MS[q.ARMS[1]]-1000
    assert q.slot_deadlines(q.ARMS[1],start_ms=limit,
                            cleanup_commit_margin_ms=1000)["terminal_commit_deadline_ms"]==q.LIMIT_MS
    with pytest.raises(ValueError):
        q.slot_deadlines(q.ARMS[1],start_ms=limit+1,cleanup_commit_margin_ms=1000)
    with pytest.raises(ValueError):
        q.systemd_service_properties(q.ARMS[1],startup_ms=1,stop_ms=1000,
                                     cleanup_commit_margin_ms=1000)


def test_closed_registry_contains_no_outcomes(bound):
    registry,kw=bound
    records=[record(s,i*40) for i,s in enumerate(registry["slots"])]
    close=records[-1]["commit_ms"]
    envelope={"kind":q.KIND,"registry_sha256":kw["expected_registry_sha256"],
              "cleanup_commit_margin_ms":1000,"records":records,
              "close_ms":close,"close_reason":"COMPLETE"}
    result=q.verify_closed(registry,**kw,records=records,close_ms=close,
                           close_reason="COMPLETE",expected_closure_sha256=q.digest(envelope))
    assert result["complete_within_declared_budget"] and result["completed"]==720
    assert not result["analysis_authorized"] and not result["science_executable"]
    with pytest.raises(ValueError):
        q.verify_closed(registry,**kw,records=records[:-1],close_ms=close,
                        close_reason="COMPLETE",expected_closure_sha256=q.digest(envelope))


def test_fail_closed_on_late_unsealed_or_unknown_release(bound):
    registry,kw=bound
    first=record(registry["slots"][0],0)
    for change in ({"commit_ms":q.TIMEOUT_MS[q.ARMS[0]]+1001},
                   {"sealed_outcome_sha256":None},
                   {"release_evidence_sha256":None}):
        with pytest.raises(ValueError):
            q.verify_prefix(registry,**kw,records=[{**first,**change}])
    failed={**first,"state":"UNKNOWN_RELEASE","release_ms":None,
            "release_evidence_sha256":None,"sealed_outcome_sha256":None}
    assert q.verify_prefix(registry,**kw,records=[failed])["next_slot"] is None
    with pytest.raises(ValueError):
        q.verify_prefix(registry,**kw,records=[failed,record(registry["slots"][1],100)])
    with pytest.raises(ValueError):
        q.verify_prefix(registry,**kw,records=[first,first])


def test_dispatch_still_disabled():
    with pytest.raises(RuntimeError,match="SCIENCE_GPU_NO_GO"):
        q.run_supervised_science()


def test_failed_slot_may_use_cleanup_window_but_commit_must_be_bounded(bound):
    registry,kw=bound
    first=record(registry["slots"][0],0)
    timeout=q.TIMEOUT_MS[q.ARMS[0]]
    timed_out={**first,"worker_end_ms":timeout+100,
               "release_ms":timeout+200,"commit_ms":timeout+500,
               "state":"TIMEOUT","sealed_outcome_sha256":None}
    result=q.verify_prefix(registry,**kw,records=[timed_out])
    assert result["stopped"] and result["completed"]==0
    late_commit={**timed_out,"commit_ms":timeout+kw["cleanup_commit_margin_ms"]+1}
    with pytest.raises(ValueError,match="cleanup/commit"):
        q.verify_prefix(registry,**kw,records=[late_commit])


def test_global_budget_overrun_must_be_declared(bound):
    registry,kw=bound
    first=record(registry["slots"][0],0)
    close=q.LIMIT_MS+1
    envelope={"kind":q.KIND,"registry_sha256":kw["expected_registry_sha256"],
              "cleanup_commit_margin_ms":kw["cleanup_commit_margin_ms"],
              "records":[first],"close_ms":close,
              "close_reason":"BUDGET_EXHAUSTED"}
    result=q.verify_closed(registry,**kw,records=[first],close_ms=close,
        close_reason="BUDGET_EXHAUSTED",
        expected_closure_sha256=q.digest(envelope))
    assert result["status"]=="BUDGET_EXHAUSTED"
    assert not result["complete_within_declared_budget"]
    with pytest.raises(ValueError):
        q.verify_closed(registry,**kw,records=[first],close_ms=close,
            close_reason="FAILED",expected_closure_sha256=q.digest({
                **envelope,"close_reason":"FAILED"}))


@pytest.mark.parametrize("index", [0, 1])
def test_separate_close_reserve_in_admission_replay_and_receipt(bound, index):
    registry, kw = bound
    slot = registry["slots"][index]
    reserve = 10000
    margin = kw["cleanup_commit_margin_ms"]
    last = q.LIMIT_MS - q.TIMEOUT_MS[slot["arm"]] - margin - reserve
    records = [record(registry["slots"][0], 0)] if index else []
    q.verify_prefix(registry, **kw, records=records + [record(slot, last)],
                    close_reserve_ms=reserve)
    with pytest.raises(ValueError, match="insufficient remaining"):
        q.verify_prefix(registry, **kw, records=records + [record(slot, last + 1)],
                        close_reserve_ms=reserve)
    for elapsed, reason in [(last, "INTERRUPTED"), (last + 1, "BUDGET_EXHAUSTED")]:
        envelope = dict(kind=q.KIND, registry_sha256=kw["expected_registry_sha256"],
                        cleanup_commit_margin_ms=margin, records=records, close_ms=elapsed,
                        close_reason=reason, close_reserve_ms=reserve)
        args = dict(kw, records=records, close_ms=elapsed, close_reason=reason,
                    expected_closure_sha256=q.digest(envelope))
        assert q.verify_closed(registry, **args, close_reserve_ms=reserve)["status"] == reason
        with pytest.raises(ValueError):
            q.verify_closed(registry, **args)
        with pytest.raises(ValueError):
            q.verify_closed(registry, **args, close_reserve_ms=reserve + 1)


@pytest.mark.parametrize("reserve", [-1, True, 0.0, q.LIMIT_MS])
def test_invalid_closure_reserve_rejected_without_starts(bound, reserve):
    registry, kw = bound
    with pytest.raises(ValueError, match="closure reserve"):
        q.verify_prefix(registry, **kw, records=[], close_reserve_ms=reserve)
