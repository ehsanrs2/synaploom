"""Prospective seed exclusion arithmetic, no RNG or sampling.

Input is a reviewed list of historically used/reserved integer seed values,
including any historical derived values. Completeness is an external obligation.
"""
from __future__ import annotations

from bisect import bisect_right

from synaploom.research.m13b_d1a_actual_cpu_training_path import (
    SEED_MIN, SEED_MAX, MAX_OFFSET, _digest,
)

# Training base RNG plus independently seeded epoch permutations.
OFFSETS = tuple(sorted({0} | {s*10007+e for s in range(10) for e in range(20)}))
KNOWN_MASK_RESERVED = (20261026,20261027)


def prospective_population(historical_values: list[int]) -> dict:
    """Conservative numerical exclusion across variable seed namespaces.

    Fixed mask seeds are intentionally constant for all future arms; exclude
    those values from VARIABLE training/base/epoch RNG uses, not the fixed mask.
    No claim that distinct independently sampled base seeds have disjoint
    internal RNG streams. Do not reject duplicates or condition on outcomes.
    """
    if type(historical_values) is not list or any(
        type(x) is not int or not 0<=x<=2**64-1 for x in historical_values
    ):
        raise ValueError("explicit nonnegative historical integer values required")
    values=sorted(set(historical_values)|set(KNOWN_MASK_RESERVED))
    excluded=sorted({v-o for v in values for o in OFFSETS
                     if SEED_MIN<=v-o<=SEED_MAX})
    count=SEED_MAX-SEED_MIN+1-len(excluded)
    if count<=0 or max(OFFSETS)!=MAX_OFFSET:
        raise ValueError("empty or inconsistent prospective population")
    report={"kind":"M13B_D1A_PROSPECTIVE_SEED_POPULATION_V1",
            "minimum":SEED_MIN,"maximum":SEED_MAX,
            "variable_offsets":list(OFFSETS),
            "historical_and_reserved_values":values,
            "excluded_base_values":excluded,"population_count":count,
            "historical_inventory_complete":False,"population_frozen":False,
            "seed_draw_executed":False,"science_executable":False}
    report["record_sha256"]=_digest(report)
    return report


def checked_population(report: dict) -> dict:
    """Reconstruct once. Python equality alone conflates False, 0 and 0.0."""
    if type(report) is not dict:
        raise ValueError("expected prospective population")
    expected=prospective_population(report.get("historical_and_reserved_values"))
    if report != expected or _digest(report) != _digest(expected):
        raise ValueError("population report mismatch")
    return expected


def base_at_ordinal(report: dict, ordinal: int) -> int:
    """Deterministic rank mapping, not a random draw or execution registry."""
    return _map_ordinal(checked_population(report), ordinal)


def _map_ordinal(report, ordinal):
    if type(ordinal) is not int or not 0<=ordinal<report["population_count"]:
        raise ValueError("ordinal outside prospective population")
    excluded=report["excluded_base_values"]
    lo,hi=SEED_MIN,SEED_MAX
    while lo<hi:
        mid=(lo+hi)//2
        through=mid-SEED_MIN+1-bisect_right(excluded,mid)
        if through>ordinal:
            hi=mid
        else:
            lo=mid+1
    return lo
