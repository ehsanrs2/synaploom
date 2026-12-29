"""Generated CPU invariants for the reserve timing counterexample."""
from importlib.util import module_from_spec, spec_from_file_location
from math import exp
from pathlib import Path
from statistics import mean

import pytest
import torch


@pytest.fixture(scope="module")
def fixture():
    path = Path(__file__).resolve().parents[2] / "experiments/scripts/b01_recruitment.py"
    spec = spec_from_file_location("b01_recruitment", path)
    experiment = module_from_spec(spec)
    spec.loader.exec_module(experiment)
    return experiment


def test_identical_angles_can_have_different_retention(fixture):
    state = torch.get_rng_state()
    rows = fixture.run()["candidates"]
    assert torch.equal(state, torch.get_rng_state())
    assert rows["weak"]["cosine"] == pytest.approx(rows["strong"]["cosine"])
    assert rows["weak"]["shared"]["old_only"] == 1
    assert rows["strong"]["shared"]["old_only"] == 0
    assert rows["strong"]["recruited"]["old_only"] == 1
    assert rows["strong"]["conflict_scores"][0] == pytest.approx(
        .9 * 2 / ((1 + exp(-2)) * (1 + exp(1))))
    assert rows["transient"]["sign_flip"]
    assert rows["low"]["shared"]["old_only"] == 1


def test_fixed_capacity_and_exhaustion(fixture):
    streams = fixture.run()["streams"]
    for policy, runs in streams.items():
        assert len(runs) == 8
        for row in runs:
            stages = row["recruited"]
            assert stages == sorted(set(stages))
            assert len(stages) == (0 if policy == "never" else 4)
            assert row["hits"] + row["false"] == len(stages)
            assert row["hits"] + row["missed"] == 9
            assert row["new_all"] == pytest.approx(.75)
            assert row["old_only"] == pytest.approx(1 - row["missed"] / 24)
    assert all(r["recruited"] == [0, 6, 12, 18] for r in streams["scheduled"])
    assert mean(r["false"] for r in streams["scheduled"]) == 2.5
    assert all(r["false"] == 2 for r in streams["cosine"])
    assert all(r["hits"] == 4 and r["blocked"] == 5 for r in streams["live"])
    assert streams["live"] == streams["stored"]


def test_snapshot_trigger_uses_no_audit_or_live_observation(fixture):
    assert fixture._trigger("stored", 0, {"stored_scores": [.3, .4]}, .2)
    assert not fixture._trigger("stored", 0, {"stored_scores": [.2, .4]}, .2)
    assert not fixture._trigger("stored", 0, {"stored_scores": [.4, -.1]}, .2)
    assert all(row["false"] == 1 for row in fixture.run(.05)["streams"]["stored"])
    assert all(row["exhausted_at"] is None for row in fixture.run(.45)["streams"]["stored"])
    # Rescaling old gradients alone can change selection at the boundary.
    streams = fixture.run(.43)["streams"]
    assert all(r["hits"] == 4 for r in streams["stored"])
    assert all(r["hits"] == 0 for r in streams["live"])
