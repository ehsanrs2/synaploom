"""Full-width worker composition, disabled pending final execution admission.

No CLI, no dispatch, no seed generation. Internal functions are not a security
sandbox. The public science entry deliberately rejects all calls before I/O.
"""
from __future__ import annotations

from pathlib import Path

import torch

from synaploom.protocols.h1a2 import H1A2_FEATURE_SHA256, h1a2_protocol
from synaploom.research import m13b_d1a_artifact_admission as admission
from synaploom.research.m13b_d1a_actual_cpu_training_path import (
    ARMS, SEED_MIN, SEED_MAX, _run_witnessed_trajectory, source_inventory,
)

REVIEWED_ROW_CANDIDATE = "0a8b0193487e71e888cf2853e69af8e205b05036fc20f13eed9be92ba98b62d2"
REVIEWED_MASK_CANDIDATE = "70b5bb98f68267cf95d00b328ae16c6ef5991b0ff1cf51f066153c4a063983ba"


def _bind_fullwidth_bundle(bundle, *, row_pin):
    """Pure CPU binding after pinned snapshot read, no model forward."""
    stream, manifest = admission.validate_and_bind_bundle(
        bundle, feature_dim=512, train_per_class=500, eval_per_class=100)
    if manifest["record_sha256"] != row_pin:
        raise ValueError("detached row manifest mismatch")
    # Adapt row layout for the already-qualified independent schedule witness.
    # Preserve the verified manifest identity separately in the eventual result.
    witness_manifest = {
        "kind": manifest["kind"], "order": manifest["order"],
        "partitions": manifest["partitions"],
        "tasks": [{"task_id": t["task_id"], "classes": t["classes"],
                   "train_original_ids": t["train"]["original_ids"],
                   "eval_original_ids": t["eval"]["original_ids"]}
                  for t in manifest["tasks"]],
    }
    parts = {s: (bundle[s+"_features"], bundle[s+"_targets"])
             for s in ("train", "eval")}
    return stream, witness_manifest, parts


def _compose_admitted_trajectory(*, arm, seed, feature_path: Path, source_pin,
                                 row_pin, mask_pin, device, profile=None, witness_pin=None):
    """Future private worker body. No enabled caller in this revision.

    Candidate identities alone are insufficient to authorize this body.
    Separate trusted registry, custody, determinism and supervisor needed.
    """
    if arm not in ARMS or type(seed) is not int or not SEED_MIN <= seed <= SEED_MAX:
        raise ValueError("invalid future trajectory identity")
    if row_pin != REVIEWED_ROW_CANDIDATE or mask_pin != REVIEWED_MASK_CANDIDATE:
        raise ValueError("candidate pin mismatch")
    if source_inventory() != source_pin:
        raise ValueError("detached source inventory mismatch")
    if device != "cuda:0":
        raise ValueError("future worker requires one assigned CUDA device")
    if torch.serialization.get_safe_globals():
        raise ValueError("fresh isolated worker must have empty additional safe globals")
    bundle = admission.read_pinned_tensor_snapshot(
        feature_path, expected_sha256=H1A2_FEATURE_SHA256)
    stream, witness_manifest, parts = _bind_fullwidth_bundle(bundle,row_pin=row_pin)
    from synaploom.research.m13b_d1a_actual_cpu_training_path import _digest
    if _digest(witness_manifest) != witness_pin:
        raise ValueError("adapted witness identity mismatch")
    identity = admission.fullwidth_model_candidate()
    if identity["fullwidth_mask_sha256_candidate"] != mask_pin:
        raise ValueError("full-width mask identity mismatch")
    return _execute_bound(arm=arm, seed=seed, stream=stream, manifest=witness_manifest,
                          parts=parts, source=source_pin, mask=mask_pin, admitted_rows=row_pin,
                          feature=H1A2_FEATURE_SHA256, device=device, profile=profile)


def _execute_bound(*, arm, seed, stream, manifest, parts, source, mask, admitted_rows,
                   feature, device, profile):
    """Common computation and private publication envelope after input binding."""
    from synaploom.research.m13b_d1a_local_outcomes import validate_payload
    from synaploom.research.m13b_d1a_actual_cpu_training_path import _digest

    pins = dict(source_inventory_sha256=_digest(source), fixed_mask_sha256=mask,
                original_row_manifest_sha256=_digest(manifest),
                admitted_row_manifest_sha256=admitted_rows, feature_sha256=feature)
    result = _run_witnessed_trajectory(
        arm, stream=stream, manifest=manifest, parts=parts,
        proto=h1a2_protocol(), seed=seed, device=device, expected_source=source,
        expected_mask=mask, generated_profile=profile)
    slot = dict(arm=arm, seed=seed)
    payload = dict(result, **slot, admitted_row_manifest_sha256=admitted_rows,
                   feature_sha256=feature, science_executable=False)
    validate_payload(slot, pins, payload)
    return payload


def run_science_slot(*args, **kwargs):
    """Hard stop before any file open, CUDA call, or optimizer operation."""
    raise RuntimeError("SCIENCE_GPU_NO_GO: full-width worker dispatch disabled")
