"""Manual owner-host admission evidence; no training or GPU dispatch.

Host-only mode does not open the feature file. Data-admission-only mode is
prepared for a separately authorized trusted witness, not automatic execution.
Neither mode draws scientific seeds or freezes the protocol.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Set before importing torch. This script must run in a fresh process.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from synaploom.research import m13b_d1a_artifact_admission as admission
from synaploom.research.m13b_d1a_actual_cpu_training_path import (
    source_inventory, seed_range_audit,
)

ROOT = Path(__file__).resolve().parents[2]
KIND = "M13B_D1A_OWNER_HOST_ADMISSION_V1"
INPUTS = ("uv.lock", "pyproject.toml", ".python-version",
          "experiments/scripts/m13b_d1a_owner_host_admission.py",
          "experiments/scripts/m13b_d1a_generated_cuda.py",
          "experiments/scripts/m13b_d1a_watchdog.py")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                   text=True).strip()


def verify_tree(expected_commit: str, inventory: dict[str, str]) -> dict[str, str]:
    """Check unfiltered file contents, even when Git status omits local edits."""
    prefix = "src/synaploom/"
    tracked = subprocess.check_output([
        "git", "-C", str(ROOT), "ls-tree", "-r", "-z", expected_commit,
        "--", prefix, *INPUTS,
    ]).decode("utf-8").split("\0")
    blobs = {}
    for entry in filter(None, tracked):
        info, path = entry.split("\t", 1)
        if path in INPUTS or path.endswith(".py"):
            mode, kind, blob = info.split()
            if (kind != "blob" or mode not in ("100644", "100755")
                    or (ROOT/path).resolve() != ROOT/path):
                raise ValueError("unexpected source file type or symlink")
            blobs[path] = blob
    if set(blobs) != set(INPUTS) | {prefix + name for name in inventory}:
        raise ValueError("Python or launcher inventory differs from tracked tree")
    if git("hash-object", "--no-filters", "--", *blobs).splitlines() != list(blobs.values()):
        raise ValueError("unfiltered source bytes differ from tracked tree")
    return {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in INPUTS}


def import_paths(inventory: dict[str, str]) -> dict[str, str]:
    """Bind every loaded package name to its own tracked source location."""
    source_root = ROOT / "src/synaploom"
    paths = {}
    for name, module in tuple(sys.modules.items()):
        if name == "synaploom" or name.startswith("synaploom."):
            parts = name.split(".")[1:]
            expected = "/".join([*parts, "__init__.py"]) if hasattr(module, "__path__") else (
                "/".join(parts) + ".py")
            origin = getattr(getattr(module, "__spec__", None), "origin", None)
            location = getattr(module, "__file__", None)
            if (expected not in inventory or not location or not origin
                    or Path(location).resolve() != source_root/expected
                    or Path(origin).resolve() != source_root/expected):
                raise ValueError("unexpected SynapLoom runtime import location")
            paths[name] = expected
    return paths


def checkout(expected_commit: str) -> dict:
    if (len(expected_commit) != 40
            or any(c not in "0123456789abcdef" for c in expected_commit)):
        raise ValueError("expected exact lowercase commit SHA")
    if git("rev-parse", "HEAD") != expected_commit:
        raise ValueError("checkout does not match expected commit")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("checkout must be clean including nonignored untracked files")
    inventory = source_inventory()
    inputs = verify_tree(expected_commit, inventory)
    return {"commit": expected_commit, "tree": git("rev-parse", "HEAD^{tree}"),
            "source_py_inventory": inventory,
            "import_paths": import_paths(inventory), "input_sha256": inputs,
            "uv_lock_sha256": inputs["uv.lock"]}


def runtime() -> dict:
    # CPU-only package/OS inventory. No CUDA initialization or device queries.
    distributions = sorted(
        (str(d.metadata["Name"]), str(d.version))
        for d in importlib.metadata.distributions() if d.metadata["Name"])
    return {"python": sys.version, "platform": platform.platform(),
            "interpreter_sha256": sha256(Path(sys.executable).read_bytes()).hexdigest(),
            "torch_init_sha256": sha256(Path(torch.__file__).read_bytes()).hexdigest(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "machine": platform.machine(), "torch": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda,
            "torch_build_config": torch.__config__.show(),
            "cpu_threads": torch.get_num_threads(),
            "cpu_affinity_count": len(os.sched_getaffinity(0)),
            "packages": distributions,
            "cuda_visibility_disabled": os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "cuda_initialized": torch.cuda.is_initialized()}


def host_report() -> dict:
    return {"model_identity": admission.fullwidth_model_candidate(),
            "seed_range_audit": seed_range_audit(),
            "known_in_range_mask_reservations_proposed": [20261026,20261027],
            "historical_exclusions_complete": False,
            "seed_registry": None,
            "protected_artifact_opened": False}


def data_report(path: Path) -> dict:
    """Derive candidate row pin only; authorization is external to this CLI."""
    started = time.monotonic_ns()
    # Dedicated one-purpose process, no additional custom safe globals.
    torch.serialization.clear_safe_globals()
    bundle = admission.read_pinned_tensor_snapshot(
        path, expected_sha256=admission.H1A2_FEATURE_SHA256)
    _, manifest = admission.validate_and_bind_bundle(
        bundle, feature_dim=512, train_per_class=500, eval_per_class=100)
    # Independently pin the layout consumed by the per-batch witness.
    witness = {key: manifest[key] for key in ("kind", "order", "partitions")}
    witness["tasks"] = [
        dict(task_id=t["task_id"], classes=t["classes"],
             train_original_ids=t["train"]["original_ids"],
             eval_original_ids=t["eval"]["original_ids"]) for t in manifest["tasks"]]
    # No raw features, labels, row lists, predictions, or accuracy exported.
    return {"protected_artifact_opened": True,
            "feature_sha256": admission.H1A2_FEATURE_SHA256,
            "row_manifest_sha256_candidate": manifest["record_sha256"],
            "adapted_witness_sha256": admission._digest(witness),
            "partition_digests": manifest["partitions"],
            "task_digests": [
                {"task_id": t["task_id"],
                 "train_rows": len(t["train"]["original_ids"]),
                 "eval_rows": len(t["eval"]["original_ids"]),
                 "train_features_sha256": t["train"]["features_sha256"],
                 "train_labels_sha256": t["train"]["labels_sha256"],
                 "eval_features_sha256": t["eval"]["features_sha256"],
                 "eval_labels_sha256": t["eval"]["labels_sha256"],
                 "eval_batch_original_ids_sha256": t["eval"]["batch_original_ids_sha256"]}
                for t in manifest["tasks"]],
            "admission_elapsed_ms": (time.monotonic_ns()-started+999999)//1000000,
            "restricted_load_passed": True,
            "restricted_load_policy": "FROZEN_SHA256_WEIGHTS_ONLY_SCOPED_TORCHVERSION_V1",
            "additional_safe_globals_after_load": len(torch.serialization.get_safe_globals()),
            "row_pin_independently_authenticated": False}


def write_exclusive(path: Path, payload: dict) -> None:
    raw = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")+b"\n"
    fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd,"wb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    fd = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main(argv=None) -> None:
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--host-only",action="store_true")
    modes.add_argument("--data-admission-only",action="store_true")
    p.add_argument("--expected-commit",required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--feature",type=Path)
    p.add_argument("--owner-data-admission-authorized",action="store_true")
    args=p.parse_args(argv)
    if args.host_only and (args.feature is not None or args.owner_data_admission_authorized):
        p.error("host-only never accepts data or data authorization")
    if args.data_admission_only and (args.feature is None or not args.owner_data_admission_authorized):
        p.error("separate owner data-admission approval and explicit path required")
    if args.output.resolve().is_relative_to(ROOT):
        p.error("evidence output must be outside repository")
    if args.output.exists() or args.output.is_symlink():
        p.error("output already exists")
    if not args.output.parent.is_dir():
        p.error("evidence parent must exist")
    before=checkout(args.expected_commit)
    env=runtime()
    if env["cuda_initialized"] or not env["cuda_visibility_disabled"]:
        raise RuntimeError("expected fresh CPU-only process")
    body=host_report() if args.host_only else data_report(args.feature)
    if checkout(args.expected_commit)!=before or torch.cuda.is_initialized():
        raise RuntimeError("checkout drift or unexpected CUDA initialization")
    report={"kind":KIND,"mode":"HOST_ONLY" if args.host_only else "DATA_ADMISSION_ONLY",
            "source":before,"runtime":env,"evidence":body,
            "source_authenticated":False,"external_custody_verified":False,
            "seed_draw_executed":False,"actual_optimizer_steps":0,
            "model_forward_calls":0,"protected_scores_accessed":False,
            "protocol_frozen":False,"science_executable":False,"gpu_authorized":False}
    report["record_sha256"]=admission._digest(report)
    write_exclusive(args.output,report)
    print(json.dumps({"mode":report["mode"],"record_sha256":report["record_sha256"],
                      "science_executable":False},sort_keys=True))


if __name__=="__main__":
    main()
