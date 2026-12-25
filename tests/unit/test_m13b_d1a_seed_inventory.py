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
