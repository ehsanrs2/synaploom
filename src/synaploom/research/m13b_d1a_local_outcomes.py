"""Trusted-host D1-A V1. Generated evidence only. No science dispatcher."""

from hashlib import sha256

from synaploom.research.m13b_d1a_runner_control_cpu import ARMS, digest, validated_counts
from synaploom.research.m13b_d1a_supervisor_contract import _sha

KIND = "M13B_D1A_LOCAL_GENERATED_V1"
PINS = ("source_inventory_sha256", "original_row_manifest_sha256",
        "admitted_row_manifest_sha256", "feature_sha256", "fixed_mask_sha256")
CHAINS = ("initial_state_sha256", "final_state_sha256", "batch_evidence_chain_sha256")


def validate_pins(pins):
    if (type(pins) is not dict or set(pins) != set(PINS)
            or not all(_sha(v) for v in pins.values())):
        raise ValueError("invalid admission pins")


def validate_payload(slot, pins, payload):
    """Check the full-width worker envelope inside the private boundary.

    The supervisor supplies an already bound registry slot. Opaque model and
    batch commitments are declarations pending real worker qualification.
    """
    validate_pins(pins)
    if type(payload) is not dict or any(not _sha(payload.get(k)) for k in CHAINS):
        raise ValueError("missing worker evidence")
    events = payload.get("count_events")
    validated_counts(events)
    head = sha256(b"synaploom/m13b/d1a/live-counts/v1\0").hexdigest()
    for event in events:
        head = digest({"prior": head, "event": event})
    fixed = slot["arm"] == ARMS[1]
    expected = {
        **pins, "arm": slot["arm"], "seed": slot["seed"], "science_executable": False,
        "fixed_mask_sha256": pins["fixed_mask_sha256"] if fixed else None,
        "fixed_mask_checks": 8000 if fixed else 0,
        "actual_optimizer_post_hooks": 8000, "actual_train_batches": 8000,
        "actual_eval_batches": 1020, "actual_eval_calls": 255,
        "eval_count_chain_sha256": head, "count_events": events,
        **{k: payload[k] for k in CHAINS},
    }
    if (set(payload) != set(expected)
            or any(type(payload[k]) is not type(v) or payload[k] != v
                   for k, v in expected.items())):
        raise ValueError("private worker evidence mismatch")
