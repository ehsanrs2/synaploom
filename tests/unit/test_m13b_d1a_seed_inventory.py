"""A02a. Reconcile the review manifest without creating a registry or sampling."""

from itertools import pairwise
import json
from pathlib import Path

import pytest

from synaploom.protocols import (
    h1a, h1a2, h1a_eval_batch_sensitivity, h1a_order_sensitivity, h1a_stability,
)
from synaploom.research import (
    m13b_cost_calibration as calibration,
    m13b_d1a_seed_population as seeds,
    m13b_d4_fullshape_cost as cost,
    m13b_prereg_candidate as prior,
    m13b_trainonly_cuda_pilot as pilot,
)
from synaploom.research.m13b_d3_prpl_eb_cpu import ROOT_SEED

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/research/m13b_external_baselines/D1A_SEED_INVENTORY_CANDIDATE_V1.json"
LOW, HIGH = 1_000_000, 4_294_867_295
STAGE_STARTS = (0, 10007, 20014, 30021, 40028, 50035, 60042, 70049, 80056, 90063)


def expand(ranges):
    values = set()
    for first, last in ranges:
        assert type(first) is type(last) is int and 0 <= first <= last
        values.update(range(first, last + 1))
    return values


def test_inventory_agrees_with_protocol_and_engineering_definitions():
    inventory = json.loads(MANIFEST.read_text())
    expected = {
        h1a: h1a.H1AProtocol().seeds,
        h1a_stability: h1a_stability.H1A_STABILITY_SEEDS,
        h1a2: h1a2.H1A2_SEEDS,
        h1a_order_sensitivity: h1a_order_sensitivity.H1A_ORDER_SEEDS,
        h1a_eval_batch_sensitivity: h1a_eval_batch_sensitivity.H1A_EVALBATCH_SEEDS,
        prior: prior.PROPOSED_SEED_IDS,
        pilot: [pilot.ENGINEERING_SEED],
        calibration: [calibration.SEED],
        cost: [cost.ENGINEERING_SEED],
    }
    by_file = {Path(item["source"]).stem: expand(item["ranges"])
               for item in inventory["epoch_base_ranges"]}
    for module, ids in expected.items():
        assert by_file[Path(module.__file__).stem] == set(ids)
    assert pilot.MASK_SEED == calibration.MASK_SEED == cost.MASK_SEED == 17
    assert pilot.SPLIT_SEED == calibration.SPLIT_SEED == cost.EVAL_SUBSET_SEED == 41


def test_reviewed_inventory_digest_and_exclusions():
    inventory = json.loads(MANIFEST.read_text())
    offsets = [start + epoch for start in STAGE_STARTS for epoch in range(20)]
    assert list(seeds.OFFSETS) == offsets
    assert HIGH + max(offsets) == 4_294_957_377 < 2**32
    values = set()
    for key in ("epoch_base_ranges", "other_ranges"):
        for item in inventory[key]:
            assert item["use"] and (ROOT / item["source"]).is_file()
            for base in expand(item["ranges"]):
                if key == "epoch_base_ranges":
                    values.update(base + offset for offset in offsets)
                else:
                    values.add(base)

    assert seeds.KNOWN_MASK_RESERVED == (20261026, 20261027)
    assert {v for v in values if v >= LOW} == {LOW, 20261026, 20261027, ROOT_SEED}
    report = seeds.prospective_population(sorted(values))
    assert (report["minimum"], report["maximum"]) == (LOW, HIGH)
    assert report["historical_and_reserved_values"] == sorted(values)
    assert report["record_sha256"] == inventory["population_record_sha256"]
    assert inventory["open_items"]
    for key in ("historical_inventory_complete", "population_frozen",
                "seed_draw_executed", "science_executable"):
        assert inventory[key] is report[key] is False

    # Each stage contributes a 21-wide gap from consecutive masks and a
    # disjoint 20-wide gap from the Monte Carlo root. The fixture clips at LOW.
    gaps = [[LOW, LOW]]
    for start in reversed(STAGE_STARTS):
        gaps.extend([[20261007 - start, 20261027 - start],
                     [20261090 - start, 20261109 - start]])
    assert gaps == inventory["excluded_base_ranges"]
    assert report["excluded_base_values"] == sorted(expand(gaps))
    assert report["population_count"] == inventory["population_count"] == HIGH - LOW + 1 - 411


def test_rank_at_every_gap_and_inclusive_boundaries():
    # Omit out-of-range values for fast repeated revalidation. Check both
    # endpoints and an interior rank of every contiguous admissible interval.
    report = seeds.prospective_population([LOW, ROOT_SEED])
    gaps = json.loads(MANIFEST.read_text())["excluded_base_ranges"]
    assert report["excluded_base_values"] == sorted(expand(gaps))
    ordinal = 0
    for (_, end), (start, _) in pairwise(gaps + [[HIGH + 1, HIGH + 1]]):
        width = start - end - 1
        for offset in (0, width // 2, width - 1):
            assert seeds.base_at_ordinal(report, ordinal + offset) == end + 1 + offset
        ordinal += width
    assert ordinal == report["population_count"]
    for invalid in (-1, ordinal, True):
        with pytest.raises(ValueError, match="ordinal"):
            seeds.base_at_ordinal(report, invalid)


@pytest.fixture
def history():
    import importlib.util
    path = ROOT / "experiments/scripts/m13b_d1a_history.py"
    spec = importlib.util.spec_from_file_location("d1a_history", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def declaration(**changes):
    return {"source": "synthetic-only", "complete": False,
            "epoch_bases": [], "other_values": [], **changes}


def test_manual_history_reproduces_candidate_without_certifying_it(history):
    expected = json.loads(MANIFEST.read_text())
    for complete in (True, False):
        result = history.reconcile(declaration(complete=complete, epoch_bases=[13, 13],
                                               other_values=[20261026, 20261027]))
        assert result["population_record_sha256"] == expected["population_record_sha256"]
        assert result["owner_declared_complete"] is complete
        assert result["additional_excluded_bases"] == 0
        assert result["excluded_bases"] == 411
        for key in ("historical_inventory_complete", "population_frozen",
                    "seed_draw_executed", "science_executable"):
            assert result[key] is False


def test_manual_base_below_range_still_excludes_derived_collisions(history):
    # Compare independently enumerated differences between old and future
    # permutations. The already-reserved lower endpoint is not a new exclusion.
    offsets = {start + e for start in STAGE_STARTS for e in range(20)}
    collisions = {LOW - 1 + before - after for before in offsets for after in offsets}
    expected = {base for base in collisions if base > LOW}
    result = history.reconcile(declaration(epoch_bases=[LOW - 1]))
    assert result["additional_excluded_bases"] == len(expected) > 0
    assert history.reconcile(declaration(other_values=[LOW - 1]))["additional_excluded_bases"] == 0
    assert history.reconcile(declaration(other_values=[HIGH + 90082]))["additional_excluded_bases"] == 1


@pytest.mark.parametrize("changes", [
    {"complete": 1}, {"source": " "}, {"epoch_bases": [True]}, {"other_values": [-1]},
    {"epoch_bases": [2**64 - 1]}, {"other_values": [1.0]}, {"scores": []},
])
def test_bad_manual_inputs_never_change_population(history, changes):
    with pytest.raises(ValueError):
        history.reconcile(declaration(**changes))


def test_history_cli_hides_inputs_and_rejects_duplicate_fields(history, tmp_path, monkeypatch, capsys):
    import sys
    path = tmp_path / "history.json"
    monkeypatch.setattr(sys, "argv", ["history", "--seed-only-json", str(path)])
    path.write_text(json.dumps(declaration()))
    history.main()
    output = capsys.readouterr().out
    assert "synthetic-only" not in output and "epoch_bases" not in output
    assert json.loads(output)["excluded_bases"] == 411
    path.write_text('{"complete":false,' + json.dumps(declaration())[1:])
    with pytest.raises(SystemExit) as exc:
        history.main()
    assert exc.value.code == 2
    assert "synthetic-only" not in capsys.readouterr().err


@pytest.mark.parametrize("key", ["other_ranges", "excluded_base_ranges"])
def test_changed_candidate_blocks_private_reconciliation(history, tmp_path, monkeypatch, key):
    changed = json.loads(MANIFEST.read_text())
    changed[key].append({"ranges": [[HIGH, HIGH]]} if key == "other_ranges" else [HIGH, HIGH])
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed))
    monkeypatch.setattr(history, "INVENTORY", path)
    with pytest.raises(ValueError, match="inventory drift"):
        history.reconcile(declaration())


def test_owner_history_record_replays_against_exact_inventory(history):
    from hashlib import sha256

    record = json.loads(MANIFEST.with_name("D1A_SEED_HISTORY_RECONCILIATION_V1.json").read_text())
    assert record["inventory"] == MANIFEST.name
    assert record["inventory_sha256"] == sha256(MANIFEST.read_bytes()).hexdigest()
    # Reproduce the arithmetic for no additional values. The test does not
    # authenticate the declaration or make a population-freeze decision.
    report = history.reconcile(declaration(complete=True))
    assert record["reconciliation"] == report
    assert report["population_record_sha256"] == json.loads(MANIFEST.read_text())["population_record_sha256"]


def test_rank_registry_uses_every_gap_and_preserves_duplicate_indices():
    from synaploom.research import m13b_d1a_supervisor_contract as control

    manifest = json.loads(MANIFEST.read_text())
    values = set()
    for entry in manifest["epoch_base_ranges"]:
        for base in expand(entry["ranges"]):
            values.update(base + start + e for start in STAGE_STARTS for e in range(20))
    for entry in manifest["other_ranges"]:
        values.update(expand(entry["ranges"]))
    population = seeds.prospective_population(sorted(values))
    kw = dict(population=population, expected_population_sha256=manifest["population_record_sha256"])
    # Independent gap walk. Repeat boundaries instead of sampling.
    cases = []
    ordinal = 0
    gaps = manifest["excluded_base_ranges"]
    for (_, end), (start, _) in pairwise(gaps + [[HIGH + 1, HIGH + 1]]):
        width = start - end - 1
        cases.extend([(ordinal, end + 1), (ordinal + width - 1, start - 1)])
        ordinal += width
    cases = (cases * 360)[:360]
    ranks = [r for r, _ in cases]
    registry = control.registry_from_ordinals(ranks, **kw)
    assert registry == control.registry_candidate([s for _, s in cases], population)
    assert not registry["science_executable"]
    assert len({slot["slot_id"] for slot in registry["slots"]}) == 720
    assert [s["draw_index"] for s in registry["slots"][::2]] == list(range(360))
    assert [s["arm"] for s in registry["slots"][::2]] == list(control.ARMS) * 180
    changed = control.registry_from_ordinals(ranks[::-1], **kw)
    with pytest.raises(ValueError):
        control.bind_registry(changed, population=population,
                              expected_registry_sha256=control.digest(registry))
    for invalid in (ranks[:-1], ranks + [0], [False] + ranks[1:], ranks[:-1] + [ordinal]):
        with pytest.raises(ValueError):
            control.registry_from_ordinals(invalid, **kw)
    with pytest.raises(ValueError, match="detached population"):
        control.registry_from_ordinals(ranks, population=population, expected_population_sha256="0"*64)


@pytest.mark.parametrize("key", ["minimum", "population_count", "science_executable"])
def test_population_rejects_numerically_equal_type_drift(key):
    from synaploom.research import m13b_d1a_supervisor_contract as control

    report = seeds.prospective_population([13])
    changed = {**report, key: float(report[key])}
    assert changed == report
    with pytest.raises(ValueError, match="population report mismatch"):
        seeds.base_at_ordinal(changed, 0)
    with pytest.raises(ValueError, match="population report mismatch"):
        control.registry_candidate([LOW] * 360, changed)
