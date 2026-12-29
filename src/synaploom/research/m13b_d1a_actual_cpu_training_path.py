"""Actual full-shape CPU training-path qualification, generated data only.

Uses the real H1a progressive builder, fixed sparse builder, optimizer,
continual trainer and evaluator. Reduced feature/model width; no science data,
scientific seed draw, protected evaluation, GPU execution or science verdict.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import time
from typing import Any

import torch

from synaploom.data.streams import ContinualStream, TensorTask, tensor_content_sha256
from synaploom.protocols.h1a import H1A_CLASS_ORDER, build_h1a_variant
from synaploom.protocols.h1a2 import h1a2_protocol
from synaploom.research.fixed_sparse_baseline import (
    build_h1a_fixed_sparse_feasibility, install_fixed_mask_guard,
)
from synaploom.research.m13b_d2_live_cpu_runner_probe import _preserve_cpu_rng
from synaploom.training.continual import run_continual_experiment
from synaploom.training.engine import TrainingEngine
from synaploom.training.state_digest import model_state_sha256

KIND = "M13B_D1A_ACTUAL_CPU_TRAINING_PATH_V1"
SEED = 13
MASK_SEED = 20261026
ARMS = ("progressive_reserve", "fixed_sparse_mlp")
STEPS = 8000
EVAL_CALLS = 255
EVAL_BATCHES = 1020
# This range audit is prospective, NOT a completed exclusion audit or a draw.
SEED_MIN = 1_000_000
SEED_MAX = 2**32-1-100_000
MAX_OFFSET = 9*10007+19


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def _digest(value: Any) -> str:
    return sha256(_canonical(value)).hexdigest()


def source_inventory() -> dict[str, str]:
    """Local Python source byte inventory, not authenticated import provenance."""
    root = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py")) if p.is_file()}


def seed_range_audit() -> dict[str, Any]:
    """Check current formula headroom for NumPy uint32 and CPU sampler."""
    if SEED_MAX+MAX_OFFSET > 2**32-1:
        raise ValueError("prospective seed range overflows uint32")
    return {"minimum_proposed": SEED_MIN, "maximum_proposed": SEED_MAX,
            "largest_current_epoch_offset": MAX_OFFSET,
            "maximum_derived_seed": SEED_MAX+MAX_OFFSET,
            "historical_exclusion_audit_complete": False,
            "independent_sampling_performed": False,
            "deterministic_cuda_mapping_qualified": False}


def _generated_partition(n: int, split: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Rows interleave classes. Distinct original-row bytes, no external input.
    ids = torch.arange(n, dtype=torch.int64)
    labels = (ids*37+split) % 100
    features = torch.stack((ids.float()/n, labels.float()/100,
                            torch.full((n,), float(split)),
                            *[(ids % k).float()/k for k in (3,5,7,11,13)]), dim=1)
    return features, labels


def _stream(*, full_width=False) -> tuple[ContinualStream, dict[str, Any], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    parts = {"train": _generated_partition(50_000, 1),
             "eval": _generated_partition(10_000, 2)}
    if full_width:
        # Repeat each generated row across 64 blocks with deterministic scales.
        # Exercises the frozen input shape without claiming natural feature statistics.
        scales = torch.arange(1, 65, dtype=torch.float32) / 64
        parts = {split: ((x[:, None, :] * scales[None, :, None]).flatten(1), y)
                 for split, (x, y) in parts.items()}
    tasks, manifest = [], {"kind": KIND, "partitions": {}, "tasks": []}
    for split, (x, y) in parts.items():
        manifest["partitions"][split] = {
            "features_sha256": tensor_content_sha256(x),
            "labels_sha256": tensor_content_sha256(y)}
    for stage in range(10):
        classes = tuple(H1A_CLASS_ORDER[stage*10:(stage+1)*10])
        tensors, entry = {}, {"task_id": stage, "classes": list(classes)}
        for split, (x, y) in parts.items():
            mask = torch.zeros_like(y, dtype=torch.bool)
            for c in classes:
                mask |= y == c
            # Same task-local order as the existing split-feature loader.
            source_ids = torch.nonzero(mask, as_tuple=False).flatten().tolist()
            # Independent Python membership construction.
            expected = [i for i, label in enumerate(y.tolist()) if label in classes]
            if source_ids != expected or len(expected) != (5000 if split=="train" else 1000):
                raise ValueError("original-row mapping mismatch")
            tensors[split+"_x"], tensors[split+"_y"] = x[mask], y[mask]
            entry[split+"_original_ids"] = source_ids
        tasks.append(TensorTask(task_id=stage, classes=classes, **tensors))
        manifest["tasks"].append(entry)
    for split in parts:
        ids = [i for task in manifest["tasks"] for i in task[split+"_original_ids"]]
        if sorted(ids) != list(range(len(parts[split][1]))):
            raise ValueError("original-row membership not an exact partition")
    return ContinualStream(tasks), manifest, parts


def _verify_sgd(model, opt, proto, updated):
    """Check terminal momentum against actual training participation."""
    if type(opt) is not torch.optim.SGD or len(opt.param_groups) != 1:
        raise ValueError("unexpected optimizer")
    group = opt.param_groups[0]
    params = list(model.parameters())
    if ([id(p) for p in group["params"]] != [id(p) for p in params]
            or group["lr"] != proto.learning_rate or group["momentum"] != proto.momentum
            or group["weight_decay"] != proto.weight_decay or group["dampening"] != 0
            or group["nesterov"] or group["maximize"]
            or not updated or set(opt.state) != updated or not updated <= set(params)):
        raise ValueError("SGD contract mismatch")
    finite = []
    for param, state in opt.state.items():
        buf = state.get("momentum_buffer")
        if (set(state) != {"momentum_buffer"} or not isinstance(buf, torch.Tensor)
                or buf.shape != param.shape or buf.dtype != param.dtype or buf.device != param.device):
            raise ValueError("invalid SGD momentum")
        finite.append(torch.isfinite(buf).all())
    if not torch.stack(finite).all().item():
        raise ValueError("nonfinite SGD momentum")


class _Witness:
    """Trusted in-process observer, independent schedule and source-row reference."""

    def __init__(self, manifest, parts, arm, model, optimizer, mask_digest, *, seed=SEED):
        self.manifest, self.parts = manifest, parts
        self.arm, self.model, self.optimizer = arm, model, optimizer
        self.mask_digest = mask_digest
        self.seed = seed
        self.count_events = []
        self.updated = set()
        self.steps = self.mask_passes = self.train_batches = self.eval_batches = 0
        self.eval_calls = 0
        self.stage_counts, self.epoch_counts = {}, {}
        self.pending_train = False
        self.events = self._expected()
        self.head = sha256(b"synaploom/m13b/d1a/live-cpu/v1\0").hexdigest()
        self.count_head = sha256(b"synaploom/m13b/d1a/live-counts/v1\0").hexdigest()
        self.counts = self._expected_counts()

    def _expected(self):
        for s in range(10):
            allowed = sorted(H1A_CLASS_ORDER[:(s+1)*10])
            for epoch in range(1,21):
                step = (s*20+epoch-1)*40
                generator = torch.Generator(device="cpu")
                generator.manual_seed(self.seed+s*10007+epoch-1)
                ids = torch.randperm(5000, generator=generator).tolist()
                for b in range(40):
                    yield ("train", s, s, epoch, step+b, 128, allowed,
                           b, ids[b*128:(b+1)*128])
                for b in range(4):
                    yield ("epoch", s, s, epoch, step+40, 256, allowed,
                           b, list(range(b*256,min((b+1)*256,1000))))
            for t in range(s+1):
                for b in range(4):
                    yield ("stage", s, t, 0, (s+1)*800, 256, allowed,
                           b, list(range(b*256,min((b+1)*256,1000))))

    def _expected_counts(self):
        for s in range(10):
            for e in range(1,21):
                yield ("epoch", s, s, e, (s*20+e)*40)
            for t in range(s+1):
                yield ("stage", s, t, 0, (s+1)*800)

    def batch(self, actual):
        if self.pending_train:
            raise ValueError("next batch arrived before actual optimizer post-hook")
        expected = next(self.events, None)
        if expected is None:
            raise ValueError("unexpected extra batch")
        phase,s,t,e,step,size,allowed,b,ids = expected
        split = "train" if phase=="train" else "eval"
        original_ids = [self.manifest["tasks"][t][split+"_original_ids"][i] for i in ids]
        x,y = self.parts[split]
        indices = torch.tensor(original_ids, dtype=torch.long)
        # Compare actual iterator bytes against independent ORIGINAL partition gather.
        ref = {"phase":phase,"stage":s,"task_id":t,"epoch":e,
               "global_step":step,"batch_size":size,"allowed_classes":allowed,
               "batch_index":b,"indices":ids,
               "features_sha256":tensor_content_sha256(x.index_select(0,indices)),
               "labels_sha256":tensor_content_sha256(y.index_select(0,indices))}
        if _canonical(actual) != _canonical(ref) or self.steps != step:
            raise ValueError("actual batch, row bytes, label, order, or optimizer count mismatch")
        self.head = _digest({"prior":self.head,"event":actual,"original_ids":original_ids})
        if phase=="train":
            self.train_batches += 1
            self.pending_train = True
        else:
            self.eval_batches += 1

    def post_step(self, opt, args, kwargs):
        if opt is not self.optimizer or not self.pending_train:
            raise ValueError("unexpected actual optimizer post-hook")
        # Fixed mask guard is installed BEFORE this observer; independently
        # validate the declared mask identity and inactive weights/momentum.
        if self.mask_digest is not None:
            self.model.assert_masks(opt)
            if self.model.mask_digest() != self.mask_digest:
                raise ValueError("fixed mask identity drift")
            self.mask_passes += 1
        self.updated.update(p for g in opt.param_groups for p in g["params"] if p.grad is not None)
        self.steps += 1
        self.pending_train = False

    def count(self, record):
        expected = next(self.counts, None)
        if expected is None:
            raise ValueError("extra evaluation count")
        phase,s,t,e,step = expected
        correct = record.get("correct")
        if (type(correct) is not int or not 0<=correct<=1000
                or self.steps != step or self.eval_batches != (self.eval_calls+1)*4
                or _canonical(record) != _canonical({
                    "phase":phase,"stage":s,"task_id":t,"task_index":t,
                    "epoch":e,"global_step":step,"batch_size":256,
                    "examples":1000,"correct":correct})):
            raise ValueError("exact evaluation count event mismatch")
        self.count_head = _digest({"prior":self.count_head,"event":record})
        self.count_events.append(dict(record))
        self.eval_calls += 1
        if phase == "epoch":
            self.epoch_counts[(s,e)] = correct
        else:
            self.stage_counts[(s,t)] = correct

    def finish(self, result):
        if (self.pending_train or self.steps != STEPS or self.train_batches != STEPS
                or self.eval_batches != EVAL_BATCHES or self.eval_calls != EVAL_CALLS
                or next(self.events,None) is not None or next(self.counts,None) is not None
                or self.mask_passes != (STEPS if self.mask_digest is not None else 0)):
            raise ValueError("incomplete actual training/evaluation evidence")
        for (s,t), count in self.stage_counts.items():
            accuracy = float(result.accuracy_matrix[s,t])
            if not isfinite(accuracy) or abs(accuracy-count/1000) > 1e-7:
                raise ValueError("stage count disagrees with actual result matrix")
        for (s,e), count in self.epoch_counts.items():
            if result.current_task_learning_curves[s][e-1]["accuracy"] != count/1000:
                raise ValueError("epoch count disagrees with actual learning curve")


def _profile_callbacks(witness, profile):
    """Time disjoint host intervals. Keep the original validation callbacks."""
    profile.update(train_window_ns=0, eval_window_ns=0, batch_check_ns=0,
                   post_step_check_ns=0, count_check_ns=0)
    window = None
    last = 0

    def wrap(check, key):
        def measured(*args):
            nonlocal window, last
            start = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
            if window:
                profile[window] += start - last
            result = check(*args)
            last = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
            profile[key] += last - start
            window = None
            if key == "batch_check_ns":
                window = "train_window_ns" if witness.pending_train else "eval_window_ns"
            return result
        return measured

    return (wrap(witness.batch, "batch_check_ns"), wrap(witness.post_step, "post_step_check_ns"),
            wrap(witness.count, "count_check_ns"))


def _run_witnessed_trajectory(arm, *, stream, manifest, parts, proto, seed,
                              device, expected_source, expected_mask=None, generated_profile=None):
    """Internal shared execution core; NOT a launcher or authorization boundary.

    Generated qualification can opt into timing outside the private envelope.
    The admitted full-width path must bind all inputs before entering.
    Keep raw count events inside the caller's private outcome boundary.
    """
    if arm not in ARMS:
        raise ValueError("unknown trajectory arm")
    if source_inventory()!=expected_source:
        raise ValueError("local source inventory pin mismatch")
    if type(seed) is not int or not 0 <= seed <= SEED_MAX:
        raise ValueError("invalid bounded training seed")
    mask,guard,hook=None,None,None
    if arm == ARMS[0]:
        model,_,engine,_=build_h1a_variant(arm,stream=stream,seed=seed,protocol=proto)
        model.to(device)
    else:
        model,ledger=build_h1a_fixed_sparse_feasibility(
            proto,seed=seed,mask_seed=MASK_SEED)
        mask=ledger.mask_sha256
        if expected_mask is not None and mask!=expected_mask:
            raise ValueError("detached fixed mask mismatch")
        model.to(device)
        if model.mask_digest()!=mask:
            raise ValueError("mask changed on device transfer")
        engine=None
    # Construct optimizer AFTER transfer; bind the actual device parameters.
    opt=torch.optim.SGD(model.parameters(),lr=proto.learning_rate,
                         momentum=proto.momentum,weight_decay=proto.weight_decay)
    if engine is not None:
        engine=TrainingEngine(model,opt,controller=engine.controller,
                              criterion=engine.criterion,importance_decay=engine.importance_decay)
    try:
        if mask is not None:
            guard=install_fixed_mask_guard(model,opt)
        start_state=model_state_sha256(model)
        witness=_Witness(manifest,parts,arm,model,opt,mask,seed=seed)
        batch, post_step, count = witness.batch, witness.post_step, witness.count
        if generated_profile is not None:
            batch, post_step, count = _profile_callbacks(witness, generated_profile)
        hook=opt.register_step_post_hook(post_step)
        result=run_continual_experiment(
            model,stream,opt,engine=engine,
            config=proto.continual_config(seed=seed,device=device),
            batch_evidence_observer=batch,
            evaluation_count_observer=count)
        witness.finish(result)
        _verify_sgd(model, opt, proto, witness.updated)
        if generated_profile is not None:
            generated_profile["momentum_bytes"] = sum(
                buf.numel() * buf.element_size() for state in opt.state.values()
                if (buf := state.get("momentum_buffer")) is not None)
        if result.global_steps!=witness.steps:
            raise ValueError("runner and actual optimizer count disagree")
        if arm==ARMS[0]:
            if [x.recruited_nodes for x in result.structural_history]!=list(range(4,14)):
                raise ValueError("progressive recruitment schedule drift")
        else:
            model.assert_masks(opt)
        if source_inventory()!=expected_source:
            raise ValueError("source changed during local qualification")
        for split,(x,y) in parts.items():
            if manifest["partitions"][split]!={"features_sha256":tensor_content_sha256(x),
                                               "labels_sha256":tensor_content_sha256(y)}:
                raise ValueError("original partition changed")
        return {"actual_optimizer_post_hooks":witness.steps,
                "actual_train_batches":witness.train_batches,
                "actual_eval_batches":witness.eval_batches,
                "actual_eval_calls":witness.eval_calls,
                "fixed_mask_checks":witness.mask_passes,
                "fixed_mask_sha256":mask,
                "source_inventory_sha256":_digest(expected_source),
                "original_row_manifest_sha256":_digest(manifest),
                "batch_evidence_chain_sha256":witness.head,
                "eval_count_chain_sha256":witness.count_head,
                "initial_state_sha256":start_state,
                "final_state_sha256":model_state_sha256(model),
                "count_events":witness.count_events}
    finally:
        if hook is not None:
            hook.remove()
        if guard is not None:
            guard.remove()


def run_generated_fullshape_cpu(arm: str, *, expected_source: dict[str,str] | None = None):
    """Fixed artificial stream, engineering seed 13, one CPU arm per call."""
    if arm not in ARMS:
        raise ValueError("unknown CPU qualification arm")
    before=source_inventory()
    if expected_source is not None and before!=expected_source:
        raise ValueError("local source inventory pin mismatch")
    seed_range_audit()
    previous_threads=torch.get_num_threads()
    with _preserve_cpu_rng():
        torch.set_num_threads(1)
        try:
            stream,manifest,parts=_stream()
            proto=replace(h1a2_protocol(),feature_dim=8,d_model=8,d_hidden=12)
            evidence=_run_witnessed_trajectory(
                arm,stream=stream,manifest=manifest,parts=parts,proto=proto,
                seed=SEED,device="cpu",expected_source=before)
            # Counts are verified by the shared core, not exported by fixture.
            del evidence["count_events"]
            evidence["fixed_mask_sha256_reduced_width"]=evidence.pop("fixed_mask_sha256")
            return {**evidence,"kind":KIND,"arm":arm,"engineering_seed":SEED,
                    "reduced_width":True,"generated_data_only":True,
                    "science_executable":False,"scientific_claim":"NONE",
                    "external_attestation":False}
        finally:
            torch.set_num_threads(previous_threads)
