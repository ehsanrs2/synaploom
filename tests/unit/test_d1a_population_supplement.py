"""Reconstruct the prospective V2 inventory without sampling or creating a registry."""
import ast
from hashlib import sha256
import json
from pathlib import Path

from synaploom.research import m13b_d1a_seed_population as seeds


ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "docs/research/m13b_external_baselines"


def test_prospective_supplement():
    update = json.loads((RECORDS / "D1A_SEED_SUPPLEMENT_V2.json").read_bytes())
    for field, directory in (("inventory", RECORDS), ("history", RECORDS),
                             ("population_implementation", ROOT)):
        assert sha256((directory / update[field]).read_bytes()).hexdigest() == update[field + "_sha256"]
    inventory = json.loads((RECORDS / update["inventory"]).read_bytes())
    history = json.loads((RECORDS / update["history"]).read_bytes())
    assert history["inventory_sha256"] == update["inventory_sha256"]
    assert history["reconciliation"]["owner_declared_complete"] is True
    assert update["epoch_bases"] == [] and update["other_values"] == [1_000_001]

    # No execution of the mock registry fixture.
    source = ast.parse((ROOT / update["source"]).read_bytes())
    fixture, = [f for f in source.body if isinstance(f, ast.FunctionDef) and f.name == update["fixture"]]
    literals = {x.value for x in ast.walk(fixture)
                if isinstance(x, ast.Constant) and type(x.value) is int and x.value >= 1_000_000}
    assert literals == {1_000_000, *update["other_values"]}

    offsets = [s * 10007 + e for s in range(10) for e in range(20)]
    values = {base + offset
              for key, additions in (("epoch_base_ranges", offsets), ("other_ranges", [0]))
              for item in inventory[key] for first, last in item["ranges"]
              for base in range(first, last + 1) for offset in additions}
    assert {7, 13, 91} <= values
    original = seeds.prospective_population(sorted(values))
    assert original["record_sha256"] == history["reconciliation"]["population_record_sha256"]
    values.update(update["other_values"])
    report = seeds.prospective_population(sorted(values))
    low, high = update["minimum"], update["maximum"]
    assert (low, high) == (1_000_000, 2**32 - 100_001)
    assert high + max(offsets) == update["maximum_derived"] < 2**32
    previous = {n for a, b in inventory["excluded_base_ranges"] for n in range(a, b + 1)}
    excluded = {v - o for v in values if v >= low for o in offsets if low <= v - o <= high}
    assert previous < excluded and excluded - previous == {low + 1}
    assert len(excluded - previous) == update["additional_excluded_bases"]
    assert len(excluded) == update["excluded_bases"] == 412
    assert report["excluded_base_values"] == sorted(excluded)
    assert report["population_count"] == update["population_count"] == high - low + 1 - len(excluded)
    for key in ("population_frozen", "seed_draw_executed", "science_executable"):
        assert report[key] is update[key] is False
    fingerprint = report.pop("record_sha256")
    raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert sha256(raw).hexdigest() == fingerprint == update["population_record_sha256"]
