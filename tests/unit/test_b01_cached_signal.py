"""Independent checks of the deterministic recurrence and the audit split."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean

import pytest


@pytest.fixture(scope="module")
def probe():
    path = Path(__file__).resolve().parents[2] / "experiments/scripts/b01_cached_signal.py"
    spec = spec_from_file_location("cached_signal", path)
    experiment = module_from_spec(spec)
    spec.loader.exec_module(experiment)
    return experiment


@pytest.fixture(scope="module")
def runs(probe):
    return probe.run()


def test_gradient_against_finite_difference(probe):
    from math import exp, log1p
    for x in (.5, -.2, -1., .3, 1.):
        for w in (-.7, .9):
            h = 1e-6
            plus = log1p(exp(-2*x*(w+h)))
            minus = log1p(exp(-2*x*(w-h)))
            assert probe.gradient(w, x) == pytest.approx((plus - minus) / (2*h), abs=1e-9)


def test_matched_budget_and_incoming_learning(runs):
    assert len(runs) == 8
    for rows in runs.values():
        assert len(rows) == 8
        for row in rows:
            assert len(set(row["choices"])) == len(row["choices"]) == 4
            history = row["history"]
            assert [r["active"] for r in history] == [17, 18, 19] + [20]*9
            for key in ("new_within", "new_joint"):
                assert [r[key] for r in history] == [.5, .75, .875] + [1.]*9


def test_selection_independent_of_audit_and_live_context(probe, monkeypatch, runs):
    monkeypatch.setattr(probe, "audit", lambda *args: {"ignored": 0})
    assert probe.stream("cached_min", 0)["choices"] == runs["cached_min"][0]["choices"]
    # No current old-gradient evaluation in cached decisions themselves.
    monkeypatch.setattr(probe, "gradient", lambda *args: pytest.fail("unexpected gradient"))
    pairs = [(2., -.1), (1., 1.)]
    assert probe.select("cached_first", [0, 1], pairs, None, [-.5]*2) == 0
    assert probe.select("cached_min", [0, 1], pairs, None, [-.5]*2) == 1


def test_persistence_and_staleness(runs):
    def final(policy, key):
        return mean(r["history"][-1][key] for r in runs[policy])

    assert final("cosine", "old_within") == 39/64
    assert final("persistent_cosine", "old_within") == 41/64
    assert final("cached_first", "old_within") == 43/64
    assert final("live_first", "old_within") == 44/64
    for policy in ("live_min", "cached_min"):
        assert final(policy, "old_within") == .75
        assert final(policy, "old_joint") == .0625
        assert mean(r["immediate_false"] for r in runs[policy]) == 1
    assert mean(r["live_disagreements"] for r in runs["cached_min"]) == 1
    assert final("cached_min", "old_loss_delta") > final("live_min", "old_loss_delta")
