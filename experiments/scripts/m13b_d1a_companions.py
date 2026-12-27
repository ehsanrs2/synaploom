"""D2.2 static, generated companion diagnostic. No training or protected inputs."""
from dataclasses import replace
from itertools import combinations
import json

import torch

from synaploom.model import SynapLoomModel
from synaploom.protocols.h1a2 import h1a2_protocol
from synaploom.research import m13b_d1a_actual_cpu_training_path as path
from synaploom.research.batch_composition import compare, diagnose
from synaploom.research.fixed_sparse_baseline import build_h1a_fixed_sparse_feasibility
from synaploom.research.m13b_d1a_fullwidth_worker import REVIEWED_MASK_CANDIDATE
from synaploom.research.m13b_d2_eval_guard import evaluation_policy_candidate


def _anchor_view(row):
    return torch.tensor(row["logits"], dtype=torch.float32), row["weights"], []


def _same_size(block):
    comparisons = []
    for i in range(8):
        anchor = [row for row in block if row["anchor_id"] == i]
        if len(anchor) != 3 or {row["composition"] for row in anchor} != {"same", "other", "mixed"}:
            raise RuntimeError("unmatched companion sets")
        for a, b in combinations(anchor, 2):
            comparisons.append(compare(_anchor_view(a), _anchor_view(b)))
    return {"comparisons": len(comparisons),
            "selection_changes": sum(c["selection_dependent"] for c in comparisons),
            "weight_changes": sum(c["weight_dependent"] for c in comparisons),
            "prediction_flips": sum(c["prediction_flip"] for c in comparisons),
            "max_logit_linf": max(c["logit_linf"] for c in comparisons)}


def _summary(model, task):
    groups, rows = [], []
    before = path.model_state_sha256(model)
    # Rotate each anchor to index zero to reuse the existing engineering RNG
    # ID 13 for every grouping. Retain the original task-local row IDs.
    for i in range(8):
        ids = torch.arange(len(task.train_y)).roll(-i)
        trial = diagnose(model, task.train_x[ids], task.train_y[ids],
                         sample_ids=ids.tolist(), anchors=[0], sizes=(232, 256), seed=13)
        for row in trial["rows"]:
            groups.append([row["anchor_id"], row["size"], row["composition"], row["member_ids"]])
            rows.append(row)
    if path.model_state_sha256(model) != before:
        raise RuntimeError("model drift")
    by_size = {}
    for size in (232, 256):
        block = [r for r in rows if r["size"] == size]
        if len(block) != 24:
            raise RuntimeError("missing intervention")
        by_size[str(size)] = {
            "within_size": _same_size(block),
            "comparisons": len(block),
            "selection_changes": sum(r["selection_dependent"] for r in block),
            "weight_changes": sum(r["weight_dependent"] for r in block),
            "prediction_flips": sum(r["prediction_flip"] for r in block),
            "max_logit_linf": max(r["logit_linf"] for r in block),
            "max_weight_l1": max(r["weight_l1"] for r in block),
            "permutation_flips": sum(r["permutation"]["prediction_flip"] for r in block),
            "max_permutation_linf": max(r["permutation"]["logit_linf"] for r in block),
        }
    return {"state_sha256": before, "groups_sha256": path._digest(groups), "by_size": by_size}


def run():
    protocol = h1a2_protocol()
    stream, _, _ = path._stream(full_width=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        progressive = SynapLoomModel(protocol.model_config())
        torch.manual_seed(13)
        surrogate = SynapLoomModel(replace(protocol, initial_recruited=13).model_config())
        fixed, ledger = build_h1a_fixed_sparse_feasibility(protocol, seed=13)
        if ledger.mask_sha256 != REVIEWED_MASK_CANDIDATE:
            raise RuntimeError("unexpected fixed mask")
        arms = {name: _summary(model, stream[0]) for name, model in (
            ("progressive_initial", progressive), ("fixed_initial", fixed),
            ("untrained_13_node_diagnostic", surrogate))}
    if len({a["groups_sha256"] for a in arms.values()}) != 1:
        raise RuntimeError("companion mismatch")
    return {"kind": "D1A_GENERATED_COMPANION_CHECK_V1", "task": 0, "anchors": list(range(8)),
            "eval_policy_sha256": evaluation_policy_candidate()["record_sha256"],
            "arms": arms, "trained": False, "science_executable": False}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
