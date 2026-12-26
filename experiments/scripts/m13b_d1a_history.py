"""Reconcile private seed-only declarations with the reviewed candidate. No RNG."""
import argparse
import json
from pathlib import Path

from synaploom.research.m13b_d1a_seed_population import (
    OFFSETS, prospective_population,
)

INVENTORY = (Path(__file__).resolve().parents[2] /
             "docs/research/m13b_external_baselines/D1A_SEED_INVENTORY_CANDIDATE_V1.json")


def _add(values, ids, offsets):
    upper = 2**64 - 1 - max(offsets)
    for base in ids:
        if type(base) is not int or not 0 <= base <= upper:
            raise ValueError("invalid historical seed or derived value")
        values.update(base + offset for offset in offsets)


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate declaration field")
    return result


def reconcile(declaration):
    """Use all 200 offsets for historical H1a bases, even below SEED_MIN."""
    candidate = json.loads(INVENTORY.read_text(), object_pairs_hook=_unique_fields)
    values = set()
    for key, offsets in (("epoch_base_ranges", OFFSETS), ("other_ranges", (0,))):
        for item in candidate[key]:
            for first, last in item["ranges"]:
                _add(values, range(first, last + 1), offsets)
    baseline = prospective_population(sorted(values))
    listed = [value for first, last in candidate["excluded_base_ranges"]
              for value in range(first, last + 1)]
    if (baseline["record_sha256"] != candidate["population_record_sha256"]
            or baseline["population_count"] != candidate["population_count"]
            or baseline["excluded_base_values"] != listed):
        raise ValueError("tracked inventory drift")

    fields = {"source", "complete", "epoch_bases", "other_values"}
    if (type(declaration) is not dict or set(declaration) != fields
            or type(declaration["source"]) is not str or not declaration["source"].strip()
            or type(declaration["complete"]) is not bool
            or type(declaration["epoch_bases"]) is not list
            or type(declaration["other_values"]) is not list):
        raise ValueError("expected an explicit seed-only declaration")
    _add(values, declaration["epoch_bases"], OFFSETS)
    _add(values, declaration["other_values"], (0,))
    updated = prospective_population(sorted(values))
    return {
        "owner_declared_complete": declaration["complete"],
        "additional_excluded_bases": baseline["population_count"] - updated["population_count"],
        "excluded_bases": len(updated["excluded_base_values"]),
        "population_count": updated["population_count"],
        "population_record_sha256": updated["record_sha256"],
        "historical_inventory_complete": False,
        "population_frozen": False,
        "seed_draw_executed": False,
        "science_executable": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-only-json", required=True, type=Path)
    args = parser.parse_args()
    try:
        private = json.loads(args.seed_only_json.read_text(), object_pairs_hook=_unique_fields)
        summary = reconcile(private)
    except (OSError, ValueError, RecursionError):
        parser.error("cannot reconcile seed-only declaration")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
