"""Internal generated engineering trajectory. Keep the returned evidence private."""
from synaploom.protocols.h1a2 import h1a2_protocol
from synaploom.research import m13b_d1a_actual_cpu_training_path as path
from synaploom.research.m13b_d1a_fullwidth_worker import REVIEWED_MASK_CANDIDATE
from synaploom.research.m13b_d1a_local_outcomes import validate_payload


def _generated_pins(source, manifest):
    rows = path._digest(manifest)
    # Generated partition identity only. Never use the protected snapshot pin.
    return dict(source_inventory_sha256=path._digest(source),
                original_row_manifest_sha256=rows, admitted_row_manifest_sha256=rows,
                feature_sha256=path._digest(manifest["partitions"]),
                fixed_mask_sha256=REVIEWED_MASK_CANDIDATE)


def _generated_payload(arm, *, device, profile=None):
    if arm not in path.ARMS or device not in ("cpu", "cuda:0"):
        raise ValueError("invalid engineering fixture")
    source = path.source_inventory()
    stream, manifest, parts = path._stream(full_width=True)
    pins = _generated_pins(source, manifest)
    rows = pins["original_row_manifest_sha256"]
    evidence = path._run_witnessed_trajectory(
        arm, stream=stream, manifest=manifest, parts=parts, proto=h1a2_protocol(),
        seed=path.SEED, device=device, expected_source=source,
        expected_mask=REVIEWED_MASK_CANDIDATE, generated_profile=profile)
    identity = dict(arm=arm, seed=path.SEED)
    payload = dict(evidence, **identity,
                     admitted_row_manifest_sha256=rows, feature_sha256=pins["feature_sha256"],
                     science_executable=False)
    validate_payload(identity, pins, payload)
    return payload
