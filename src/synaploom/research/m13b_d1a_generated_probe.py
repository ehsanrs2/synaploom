"""Internal generated engineering trajectory. Keep the returned evidence private."""
from synaploom.research import m13b_d1a_actual_cpu_training_path as path
from synaploom.research.m13b_d1a_fullwidth_worker import REVIEWED_MASK_CANDIDATE, _execute_bound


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
    return _execute_bound(arm=arm, seed=path.SEED, stream=stream, manifest=manifest,
                          parts=parts, source=source, mask=REVIEWED_MASK_CANDIDATE,
                          admitted_rows=rows, feature=pins["feature_sha256"],
                          device=device, profile=profile)
