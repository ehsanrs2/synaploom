"""Construct pre-draw inputs. No data loading, sampling or launch on import."""
from hashlib import sha256
import json
from uuid import UUID
from pathlib import Path

from . import m13b_d1a_draw_transaction as tx
from . import m13b_d1a_fullwidth_worker as worker
from .m13b_d1a_runner_control_cpu import digest
from .m13b_d1a_seed_population import OFFSETS, prospective_population

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs/research/m13b_external_baselines"
WITNESS = "2d5f66da611a2375bbe074fa29bd2219f6181bd1c20cb8238a5b2e9a56d92b23"
INPUTS = ("uv.lock", "pyproject.toml", ".python-version",
          "experiments/scripts/m13b_d1a_owner_host_admission.py",
          "experiments/scripts/m13b_d1a_generated_cuda.py",
          "experiments/scripts/m13b_d1a_watchdog.py")
SUPPLEMENT = DOCS / "D1A_SEED_SUPPLEMENT_V2.json"


def population_v2():
    supplement = json.loads(SUPPLEMENT.read_bytes())
    reports = {}
    for key, base in (("inventory", DOCS), ("history", DOCS), ("population_implementation", ROOT)):
        raw = (base / supplement[key]).read_bytes()
        if sha256(raw).hexdigest() != supplement[key + "_sha256"]:
            raise ValueError("population source changed")
        if base == DOCS:
            reports[key] = json.loads(raw)
    if reports["history"]["reconciliation"]["owner_declared_complete"] is not True:
        raise ValueError("incomplete owner history")
    values = set(supplement["other_values"])
    for field, offsets in (("epoch_base_ranges", OFFSETS), ("other_ranges", (0,))):
        for group in reports["inventory"][field]:
            for low, high in group["ranges"]:
                for base in range(low, high + 1):
                    values.update(base + delta for delta in offsets)
    for base in supplement["epoch_bases"]:
        values.update(base + delta for delta in OFFSETS)
    population = prospective_population(sorted(values))
    if population["record_sha256"] != supplement["population_record_sha256"]:
        raise ValueError("population mismatch")
    return population


def _verify_source(hashes, source_digest):
    if (set(hashes) != set(INPUTS)
            or digest(worker.source_inventory()) != source_digest
            or any(sha256((ROOT / name).read_bytes()).hexdigest() != value
                   for name, value in hashes.items())):
        raise ValueError("source or dependency drift")


def _verify_execution(execution):
    from .m13b_d1a_local_outcomes import validate_pins

    validate_pins(execution["pins"])
    runtime = execution["runtime"]
    if (set(runtime) != {"runtime_sha256", "worker_sha256", "lock_sha256", "driver", "torch", "cuda"}
            or not all(tx.contract._sha(runtime[key]) for key in
                       ("runtime_sha256", "worker_sha256", "lock_sha256"))
            or not all(isinstance(runtime[key], str) and runtime[key] for key in ("driver", "torch", "cuda"))
            or "GPU-" + str(UUID(execution["device_uuid"][4:])) != execution["device_uuid"]
            or execution["cleanup_commit_margin_ms"] != 10000
            or execution["close_reserve_ms"] != 10000):
        raise ValueError("invalid candidate execution")


def candidate(host, data, *, checkout, runtime, device_uuid):
    """Return canonical inputs for detached review, without publishing them."""
    for report, mode in ((host, "HOST_ONLY"), (data, "DATA_ADMISSION_ONLY")):
        content = {k: v for k, v in report.items() if k != "record_sha256"}
        if (digest(content) != report["record_sha256"] or report["mode"] != mode
                or report["source"] != checkout or report["runtime"] != host["runtime"]
                or any(report[k] for k in ("seed_draw_executed", "actual_optimizer_steps",
                       "model_forward_calls", "protected_scores_accessed", "protocol_frozen",
                       "science_executable", "gpu_authorized"))):
            raise ValueError("stale or invalid admission report")
    _verify_source(checkout["input_sha256"], digest(checkout["source_py_inventory"]))
    evidence = data["evidence"]
    model = host["evidence"]["model_identity"]
    if (evidence["restricted_load_passed"] is not True
            or evidence["adapted_witness_sha256"] != WITNESS
            or host["runtime"]["cpu_threads"] != 4
            or host["runtime"]["cuda_initialized"] is not False
            or host["runtime"]["cuda_visibility_disabled"] is not True
            or evidence["feature_sha256"] != worker.H1A2_FEATURE_SHA256
            or evidence["row_manifest_sha256_candidate"] != worker.REVIEWED_ROW_CANDIDATE
            or model["fullwidth_mask_sha256_candidate"] != worker.REVIEWED_MASK_CANDIDATE
            or runtime["lock_sha256"] != checkout["uv_lock_sha256"]
            or runtime["torch"] != host["runtime"]["torch"]
            or runtime["cuda"] != host["runtime"]["torch_cuda_build"]):
        raise ValueError("host, mask or feature mismatch")
    inputs = checkout["input_sha256"]
    pins = dict(source_inventory_sha256=digest(checkout["source_py_inventory"]),
                original_row_manifest_sha256=evidence["adapted_witness_sha256"],
                admitted_row_manifest_sha256=worker.REVIEWED_ROW_CANDIDATE,
                feature_sha256=worker.H1A2_FEATURE_SHA256,
                fixed_mask_sha256=worker.REVIEWED_MASK_CANDIDATE)
    execution = dict(pins=pins, runtime=runtime, device_uuid=device_uuid,
                     launcher_sha256=inputs["experiments/scripts/m13b_d1a_generated_cuda.py"],
                     guard_sha256=inputs["experiments/scripts/m13b_d1a_watchdog.py"],
                     cleanup_commit_margin_ms=10000, close_reserve_ms=10000)
    _verify_execution(execution)
    population = population_v2()
    protocol = dict(population_sha256=population["record_sha256"],
                    design_sha256=tx.NUMERIC_DESIGN_SHA256, execution=execution)
    commitments = dict(source_commit=checkout["commit"], source_tree=checkout["tree"],
                       input_sha256=inputs, host_record_sha256=host["record_sha256"],
                       data_record_sha256=data["record_sha256"],
                       supplement_sha256=sha256(SUPPLEMENT.read_bytes()).hexdigest(),
                       population_sha256=population["record_sha256"],
                       protocol_sha256=sha256(tx.io._canonical(protocol)).hexdigest())
    return protocol, population, commitments


def _verify_review(protocol, population, review):
    if (review["protocol_sha256"] != sha256(tx.io._canonical(protocol)).hexdigest()
            or review["population_sha256"] != population["record_sha256"]
            or population["record_sha256"] != protocol["population_sha256"]
            or protocol["design_sha256"] != tx.NUMERIC_DESIGN_SHA256
            or review["supplement_sha256"] != sha256(SUPPLEMENT.read_bytes()).hexdigest()
            or population != population_v2()):
        raise ValueError("uncommitted protocol or population")
    execution = protocol["execution"]
    _verify_execution(execution)
    hashes = review["input_sha256"]
    _verify_source(hashes, execution["pins"]["source_inventory_sha256"])
    if (execution["runtime"]["lock_sha256"] != hashes["uv.lock"]
            or execution["launcher_sha256"] != hashes[INPUTS[-2]]
            or execution["guard_sha256"] != hashes[INPUTS[-1]]):
        raise ValueError("execution does not match reviewed inputs")


def _record_candidate_ranks(parent, protocol, population, review, *, review_sha256, rank_source):
    """Rehearse commitment and storage using supplied ranks."""
    if review_sha256 != digest(review):
        raise ValueError("detached review mismatch")
    _verify_review(protocol, population, review)
    tx.journal._private(parent)
    if parent.resolve() != parent:
        raise ValueError("aliased sampler path")
    # No repair or resampling if any publication fails.
    tx.io._write_new(parent, "protocol", protocol)
    tx.io._write_new(parent, "population", population)
    pins = {key: review[key] for key in ("population_sha256", "protocol_sha256")}
    closure = tx._record_once(parent, population, rank_source=rank_source, **pins)
    registry = tx.verify_transaction(parent, population, closure_sha256=closure, **pins)
    detached = dict(pins, closure_sha256=closure, registry_sha256=digest(registry))
    tx.verify_admission(parent, detached)
    return detached
