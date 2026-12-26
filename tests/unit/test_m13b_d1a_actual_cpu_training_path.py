"""CPU-only real training path tests, full geometry but artificial tensors."""
from types import SimpleNamespace

import pytest
import torch

from synaploom.data.streams import iter_tensor_batches, tensor_content_sha256
from synaploom.research import m13b_d1a_actual_cpu_training_path as q


def test_observed_batch_bytes_and_order_include_short_tail():
    x = torch.arange(24, dtype=torch.float32).reshape(8,3)
    y = torch.arange(8,dtype=torch.long)
    records = []
    actual = list(iter_tensor_batches(x,y,batch_size=3,shuffle=True,seed=13,
                                      batch_observer=records.append))
    legacy = list(iter_tensor_batches(x,y,batch_size=3,shuffle=True,seed=13))
    assert len(records)==3
    assert [len(r["indices"]) for r in records]==[3,3,2]
    assert sorted(i for r in records for i in r["indices"])==list(range(8))
    for j,((bx,by),(lx,ly),r) in enumerate(zip(actual,legacy,records)):
        assert torch.equal(bx,lx) and torch.equal(by,ly)
        assert r["batch_index"]==j
        assert torch.equal(by,torch.tensor(r["indices"]))
        assert r["features_sha256"]==tensor_content_sha256(bx)
        assert r["labels_sha256"]==tensor_content_sha256(by)


def test_dtype_shape_and_order_are_bound():
    x = torch.arange(6,dtype=torch.float32)
    assert tensor_content_sha256(x)!=tensor_content_sha256(x.reshape(2,3))
    assert tensor_content_sha256(x)!=tensor_content_sha256(x.long())
    assert tensor_content_sha256(x)!=tensor_content_sha256(x.flip(0))


def test_seed_range_headroom_not_seed_draw_or_attestation():
    a=q.seed_range_audit()
    assert a["largest_current_epoch_offset"]==90082
    assert a["maximum_derived_seed"]<=2**32-1
    assert not a["historical_exclusion_audit_complete"]
    assert not a["independent_sampling_performed"]
    assert not a["deterministic_cuda_mapping_qualified"]


def test_unknown_arm_and_source_pin_rejected_before_stream(monkeypatch):
    monkeypatch.setattr(q,"_stream",lambda:pytest.fail("unexpected data generation"))
    with pytest.raises(ValueError,match="unknown"):
        q.run_generated_fullshape_cpu("unregistered")
    with pytest.raises(ValueError,match="source inventory"):
        q.run_generated_fullshape_cpu(q.ARMS[0],expected_source={})


@pytest.mark.parametrize("damage", ["indices","features_sha256","labels_sha256","allowed_classes"])
def test_witness_rejects_mismatched_actual_batch(damage):
    stream,manifest,parts=q._stream()
    w=q._Witness(manifest,parts,q.ARMS[0],None,None,None)
    records=[]
    task=stream[0]
    next(iter_tensor_batches(task.train_x,task.train_y,batch_size=128,
                             shuffle=True,seed=q.SEED,batch_observer=records.append))
    event={**records[0],"phase":"train","stage":0,"task_id":0,"epoch":1,
           "global_step":0,"batch_size":128,"allowed_classes":sorted(task.classes)}
    if damage=="indices":
        event[damage]=event[damage][::-1]
    elif damage=="allowed_classes":
        event[damage]=[]
    else:
        event[damage]="0"*64
    with pytest.raises(ValueError,match="actual batch"):
        w.batch(event)


def test_nonfinite_seen_stage_rejected_even_when_unseen_cells_are_nan():
    witness = q._Witness(None, None, q.ARMS[0], None, None, None)
    witness.steps = witness.train_batches = q.STEPS
    witness.eval_batches, witness.eval_calls = q.EVAL_BATCHES, q.EVAL_CALLS
    witness.events, witness.counts = iter(()), iter(())
    witness.stage_counts = {(s, t): 500 for s in range(10) for t in range(s+1)}
    matrix = torch.full((10, 10), float("nan"))
    for s, t in witness.stage_counts:
        matrix[s, t] = 0.5
    result = SimpleNamespace(accuracy_matrix=matrix)
    witness.finish(result)
    matrix[9, 0] = float("nan")
    with pytest.raises(ValueError, match="stage count"):
        witness.finish(result)


def test_missing_optimizer_post_hook_stops_next_batch(monkeypatch):
    register = torch.optim.SGD.register_step_post_hook

    def remove_hook(optimizer, hook):
        handle = register(optimizer, hook)
        handle.remove()
        return handle

    monkeypatch.setattr(torch.optim.SGD, "register_step_post_hook", remove_hook)
    with pytest.raises(ValueError, match="before actual optimizer post-hook"):
        q.run_generated_fullshape_cpu(q.ARMS[0])


def test_permuted_evaluation_rows_rejected_even_with_unchanged_indices(monkeypatch):
    original = q._stream

    def permuted_stream():
        stream, manifest, parts = original()
        # Leave the reference partition and iterator indices untouched.
        for tensor in (stream[0].eval_x, stream[0].eval_y):
            tensor[:256] = tensor[:256].flip(0)
        return stream, manifest, parts

    monkeypatch.setattr(q, "_stream", permuted_stream)
    with pytest.raises(ValueError, match="actual batch"):
        q.run_generated_fullshape_cpu(q.ARMS[0])


@pytest.fixture(scope="module")
def full_pair():
    pins=q.source_inventory()
    return [q.run_generated_fullshape_cpu(a,expected_source=pins) for a in q.ARMS]


def test_both_real_architecture_paths_full_8000_steps_and_exact_batch_geometry(full_pair):
    for arm,result in zip(q.ARMS,full_pair):
        assert result["arm"]==arm
        assert result["actual_optimizer_post_hooks"]==8000
        assert result["actual_train_batches"]==8000
        assert result["actual_eval_batches"]==1020
        assert result["actual_eval_calls"]==255
        assert result["fixed_mask_checks"]==(8000 if arm==q.ARMS[1] else 0)
        assert result["generated_data_only"] and result["reduced_width"]
        assert not result["science_executable"] and not result["external_attestation"]
        assert result["initial_state_sha256"]!=result["final_state_sha256"]
    p,f=full_pair
    assert p["source_inventory_sha256"]==f["source_inventory_sha256"]
    assert p["original_row_manifest_sha256"]==f["original_row_manifest_sha256"]
    assert p["batch_evidence_chain_sha256"]==f["batch_evidence_chain_sha256"]
    assert p["fixed_mask_sha256_reduced_width"] is None
    assert len(f["fixed_mask_sha256_reduced_width"])==64


def test_generated_full_width_stream_retains_original_row_identity():
    stream, manifest, parts = q._stream(full_width=True)
    for split, total, per_task in (("train", 50000, 5000), ("eval", 10000, 1000)):
        x, y = parts[split]
        assert x.shape == (total, 512)
        assert torch.isfinite(x).all()
        assert manifest["partitions"][split]["features_sha256"] == tensor_content_sha256(x)
        for stage, record in enumerate(manifest["tasks"]):
            ids = record[split + "_original_ids"]
            assert len(ids) == per_task
            assert torch.equal(getattr(stream[stage], split + "_x"), x[ids])
            assert torch.equal(getattr(stream[stage], split + "_y"), y[ids])
