"""One generated full-width CPU trajectory per fresh process. No file inputs."""
import argparse
import json
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from synaploom.protocols.h1a2 import h1a2_protocol
from synaploom.research import m13b_d1a_actual_cpu_training_path as path
from synaploom.research.m13b_d1a_fullwidth_worker import REVIEWED_MASK_CANDIDATE
from synaploom.research.m13b_d1a_local_outcomes import validate_payload


def qualify(arm):
    started = time.monotonic_ns()
    torch.use_deterministic_algorithms(True)
    source = path.source_inventory()
    stream, manifest, parts = path._stream(full_width=True)
    rows = path._digest(manifest)
    # Generated partition identity only. Never use the protected snapshot pin.
    pins = dict(source_inventory_sha256=path._digest(source),
                original_row_manifest_sha256=rows, admitted_row_manifest_sha256=rows,
                feature_sha256=path._digest(manifest["partitions"]),
                fixed_mask_sha256=REVIEWED_MASK_CANDIDATE)
    evidence = path._run_witnessed_trajectory(
        arm, stream=stream, manifest=manifest, parts=parts, proto=h1a2_protocol(),
        seed=path.SEED, device="cpu", expected_source=source,
        expected_mask=REVIEWED_MASK_CANDIDATE)
    identity = dict(arm=arm, seed=path.SEED)
    validate_payload(identity, pins, dict(evidence, **identity,
                     admitted_row_manifest_sha256=rows, feature_sha256=pins["feature_sha256"],
                     science_executable=False))
    return {"kind": "D1A_GENERATED_FULLWIDTH_CPU_V1", "arm": arm,
            "elapsed_ns": time.monotonic_ns() - started, "threads": torch.get_num_threads(),
            "actual_optimizer_post_hooks": evidence["actual_optimizer_post_hooks"],
            "actual_eval_batches": evidence["actual_eval_batches"],
            "batch_evidence_chain_sha256": evidence["batch_evidence_chain_sha256"],
            "generated_data_only": True, "science_executable": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=path.ARMS)
    print(json.dumps(qualify(parser.parse_args().arm), sort_keys=True))
