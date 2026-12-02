"""D1-A pre-execution artifact admission primitives, not a science launcher.

No default feature path, no data reads on import, no seed draws or training.
Protected bundle admission on the owner host is a separate authorized operation.
"""
from __future__ import annotations

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import stat
from typing import Any

import torch
from torch.torch_version import TorchVersion

from synaploom.data.streams import ContinualStream, TensorTask, tensor_content_sha256
from synaploom.protocols.h1a import H1A_CLASS_ORDER
from synaploom.protocols.h1a2 import H1A2_FEATURE_SHA256, h1a2_protocol
from synaploom.research.fixed_sparse_baseline import build_h1a_fixed_sparse_feasibility
from synaploom.research.m13b_stagewise_budget import build_m13b_stagewise_audit

KIND = "M13B_D1A_ARTIFACT_ADMISSION_V1"
MAX_BYTES = 160 * 1024 * 1024
MASK_SEED = 20261026


def _digest(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("ascii")).hexdigest()


def read_pinned_tensor_snapshot(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Restricted loading of one bounded, immutable, verified byte snapshot.

    Expected digest must come from a separately trusted manifest. Equality
    alone is not publisher authentication. No unrestricted pickle fallback
    or persistent allowlist modification. Only the exact historical feature
    digest permits a scoped TorchVersion metadata compatibility exception.
    Call in a dedicated single-threaded admission process. No file reopening.
    """
    if (type(expected_sha256) is not str or len(expected_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_sha256)):
        raise ValueError("invalid trusted digest")
    fd = os.open(Path(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_BYTES:
            raise ValueError("expected bounded regular tensor artifact")
        raw = f.read(MAX_BYTES+1)
    if len(raw) != info.st_size or len(raw) > MAX_BYTES:
        raise ValueError("artifact size changed or exceeds limit")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("artifact SHA-256 mismatch before deserialization")
    if torch.serialization.get_safe_globals():
        raise ValueError("unexpected custom safe globals; use a clean isolated worker")
    if expected_sha256 == H1A2_FEATURE_SHA256:
        # Original feature extractor serialized torch.__version__ (TorchVersion,
        # a str subclass). Permit only this specific class for the frozen bytes.
        # Static inspection is supplemental, not a proof of pickle safety.
        extra = set(torch.serialization.get_unsafe_globals_in_checkpoint(io.BytesIO(raw)))
        if extra - {"torch.torch_version.TorchVersion"}:
            raise ValueError("unexpected historical checkpoint globals")
        with torch.serialization.safe_globals([TorchVersion] if extra else []):
            value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if torch.serialization.get_safe_globals():
            raise ValueError("unexpected safe globals after scoped load")
    else:
        value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if type(value) is not dict:
        raise ValueError("expected a plain tensor bundle dictionary")
    return value


def validate_and_bind_bundle(bundle: dict[str, Any], *, feature_dim: int,
                             train_per_class: int, eval_per_class: int,
                             ) -> tuple[ContinualStream, dict[str, Any]]:
    """Construct exact O0 stream and original-row provenance from admitted tensors.

    Caller must supply previously verified bytes. Small geometry is supported
    for qualification only. The real science geometry has a separate gate.
    """
    if any(type(x) is not int or x <= 0 for x in
           (feature_dim, train_per_class, eval_per_class)):
        raise ValueError("invalid bundle geometry")
    keys = {"train_features", "train_targets", "eval_features", "eval_targets", "metadata"}
    if type(bundle) is not dict or set(bundle) != keys:
        raise ValueError("unexpected bundle schema")
    md = bundle["metadata"]
    expected = {"dataset":"CIFAR100", "feature_extractor":"torchvision.resnet18",
                "weights":"IMAGENET1K_V1", "feature_dim":feature_dim,
                "train_examples":100*train_per_class,"eval_examples":100*eval_per_class}
    if type(md) is not dict or any(type(md.get(k)) is not type(v) or md[k]!=v
                                  for k,v in expected.items()):
        raise ValueError("bundle metadata mismatch")
    # Do not silently coerce dtype, class IDs or nonfinite values.
    parts = {}
    manifest = {"kind":KIND, "order":"O0", "partitions":{}, "tasks":[]}
    for split,n in (("train",train_per_class),("eval",eval_per_class)):
        x,y = bundle[split+"_features"],bundle[split+"_targets"]
        if (type(x) is not torch.Tensor or type(y) is not torch.Tensor
                or x.device.type!="cpu" or y.device.type!="cpu"
                or x.layout!=torch.strided or y.layout!=torch.strided
                or x.dtype!=torch.float32 or y.dtype!=torch.int64
                or x.shape!=(100*n,feature_dim) or y.shape!=(100*n,)
                or not bool(torch.isfinite(x).all())
                or int(y.min())<0 or int(y.max())>99
                or not torch.equal(torch.bincount(y,minlength=100),
                                   torch.full((100,),n,dtype=torch.long))):
            raise ValueError("bundle tensor dtype, geometry, finite or class inventory mismatch")
        parts[split]=(x,y)
        manifest["partitions"][split]={"features_sha256":tensor_content_sha256(x),
                                       "labels_sha256":tensor_content_sha256(y)}
    tasks = []
    for stage in range(10):
        classes=tuple(H1A_CLASS_ORDER[stage*10:(stage+1)*10])
        entry={"task_id":stage,"classes":list(classes)}
        tensors={}
        for split,(x,y) in parts.items():
            mask=torch.zeros_like(y,dtype=torch.bool)
            for c in classes:
                mask |= y==c
            ids=torch.nonzero(mask,as_tuple=False).flatten()
            # Preserve original bundle row order, not class-sorted order.
            reference=[i for i,label in enumerate(y.tolist()) if label in classes]
            if ids.tolist()!=reference:
                raise ValueError("original-row mapping mismatch")
            bx,by=x[mask],y[mask]
            if (tensor_content_sha256(bx)!=tensor_content_sha256(x.index_select(0,ids))
                    or tensor_content_sha256(by)!=tensor_content_sha256(y.index_select(0,ids))):
                raise ValueError("task byte membership mismatch")
            entry[split]={"original_ids":reference,
                          "features_sha256":tensor_content_sha256(bx),
                          "labels_sha256":tensor_content_sha256(by)}
            tensors[split+"_x"],tensors[split+"_y"]=bx,by
        # Evaluation grouping must match the existing reference B256 policy.
        eval_ids=entry["eval"]["original_ids"]
        entry["eval"]["batch_original_ids_sha256"]=_digest(
            [eval_ids[i:i+256] for i in range(0,len(eval_ids),256)])
        tasks.append(TensorTask(task_id=stage,classes=classes,**tensors))
        manifest["tasks"].append(entry)
    for split,(x,_) in parts.items():
        ids=[i for t in manifest["tasks"] for i in t[split]["original_ids"]]
        if sorted(ids)!=list(range(len(x))):
            raise ValueError("partition rows missing or duplicated")
    manifest["record_sha256"]=_digest(manifest)
    return ContinualStream(tasks),manifest


def fullwidth_model_candidate() -> dict[str, Any]:
    """Construct full-width CPU resource/mask identity; zero training/data access.

    Existing engineering seeds only; two initializations must have the same
    fixed mask. Not an authenticated external pin or real GPU fairness claim.
    """
    proto=h1a2_protocol()
    if (proto.feature_dim,proto.d_model,proto.d_hidden,proto.num_nodes,
        proto.initial_recruited,proto.top_k,proto.num_classes,
        proto.classes_per_task,proto.epochs_per_task,proto.batch_size,
        proto.eval_batch_size,proto.learning_rate,proto.momentum,proto.weight_decay
        )!=(512,128,256,16,4,4,100,10,20,128,256,.01,.9,.0005):
        raise ValueError("full-width protocol drift")
    audit=build_m13b_stagewise_audit()
    masks=[]
    ledgers=[]
    for seed in (13,17):
        model,ledger=build_h1a_fixed_sparse_feasibility(proto,seed=seed,mask_seed=MASK_SEED)
        model.assert_masks()
        masks.append(model.mask_digest())
        ledgers.append(ledger.as_dict())
    if (masks[0]!=masks[1] or masks[0]!=audit["fixed_sparse_mask_sha256"]
            or ledgers[0]!=ledgers[1] or audit["reference_total_trainable"]!=1172196
            or audit["fixed_sparse_total_trainable"]!=1172226
            or audit["physical_trainable_relative_error"]>.02
            or not audit["per_task_ideal_relative_error_at_most_10pct"]):
        raise ValueError("full-width candidate or resource gate drift")
    return {"kind":KIND,"science_executable":False,"protocol":proto.as_dict(),
            "feature_sha256_expected_not_read":H1A2_FEATURE_SHA256,
            "fullwidth_mask_sha256_candidate":masks[0],"mask_seed":MASK_SEED,
            "resource_ledger":ledgers[0],"stagewise_audit_sha256":audit["record_sha256"],
            "torch_version":str(torch.__version__),
            "actual_gpu_compute_equal":False,"independent_attestation":False,
            "protected_bundle_read":False,"actual_optimizer_steps":0}


def admit_frozen_bundle(path: Path, *, expected_row_manifest_sha256: str,
                        ) -> tuple[ContinualStream, dict[str, Any]]:
    """Future worker data gate; call only after separate owner data authorization.

    The known historical feature digest is fixed, not a caller option.
    The independent row-manifest pin is mandatory. This function is not a
    permission check and does not authorize opening the protected artifact.
    No CLI or worker invokes it yet. Tests use artificial snapshots only.
    """
    if (type(expected_row_manifest_sha256) is not str
            or len(expected_row_manifest_sha256)!=64
            or any(c not in "0123456789abcdef" for c in expected_row_manifest_sha256)):
        raise ValueError("missing detached original-row manifest pin")
    bundle=read_pinned_tensor_snapshot(path,expected_sha256=H1A2_FEATURE_SHA256)
    stream,manifest=validate_and_bind_bundle(
        bundle,feature_dim=512,train_per_class=500,eval_per_class=100)
    if manifest["record_sha256"]!=expected_row_manifest_sha256:
        raise ValueError("detached row manifest mismatch")
    return stream,manifest
