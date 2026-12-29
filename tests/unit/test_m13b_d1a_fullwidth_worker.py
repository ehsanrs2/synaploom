import pytest

from synaploom.research import m13b_d1a_fullwidth_worker as worker
from synaploom.research import m13b_d1a_seed_population as seeds


def test_science_dispatch_disabled_before_io(monkeypatch):
    monkeypatch.setattr(worker,"_compose_admitted_trajectory",
                        lambda **kw:pytest.fail("science worker dispatched"))
    monkeypatch.setattr(worker.admission,"read_pinned_tensor_snapshot",
                        lambda *a,**kw:pytest.fail("protected artifact accessed"))
    with pytest.raises(RuntimeError,match="SCIENCE_GPU_NO_GO"):
        worker.run_science_slot(arm=worker.ARMS[0],feature_path="never-opened")


def test_future_worker_rejects_bad_identity_before_artifact_open(monkeypatch):
    monkeypatch.setattr(worker.admission,"read_pinned_tensor_snapshot",
                        lambda *a,**kw:pytest.fail("protected artifact accessed"))
    with pytest.raises(ValueError,match="candidate pin"):
        worker._compose_admitted_trajectory(
            arm=worker.ARMS[0],seed=worker.SEED_MIN,feature_path="never-opened",
            source_pin={},row_pin="0"*64,mask_pin=worker.REVIEWED_MASK_CANDIDATE,
            device="cuda:0")


def test_manifest_bridge_preserves_verified_original_rows(monkeypatch):
    # Pure adapter fixture, not evidence of real data admission.
    bundle={s+"_"+k:object() for s in ("train","eval") for k in ("features","targets")}
    stream=object()
    manifest={"record_sha256":"a"*64,"kind":"fixture","order":"O0",
              "partitions":{"train":{},"eval":{}},
              "tasks":[{"task_id":0,"classes":[0],
                        "train":{"original_ids":[3,7]},
                        "eval":{"original_ids":[2]}}]}
    def validate(b,**kw):
        assert b is bundle
        assert kw==dict(feature_dim=512,train_per_class=500,eval_per_class=100)
        return stream,manifest
    monkeypatch.setattr(worker.admission,"validate_and_bind_bundle",validate)
    st,m,parts=worker._bind_fullwidth_bundle(bundle,row_pin="a"*64)
    assert st is stream
    assert m["tasks"][0]["train_original_ids"]==[3,7]
    assert m["tasks"][0]["eval_original_ids"]==[2]
    assert parts["train"]==(bundle["train_features"],bundle["train_targets"])
    with pytest.raises(ValueError,match="row manifest"):
        worker._bind_fullwidth_bundle(bundle,row_pin="b"*64)


def test_seed_exclusions_cover_base_and_epoch_offsets():
    # Deterministic values for arithmetic tests only, not a sampled registry.
    value=seeds.SEED_MIN+seeds.MAX_OFFSET
    report=seeds.prospective_population([value,13,17,41])
    excluded=set(report["excluded_base_values"])
    assert all(value-offset in excluded for offset in seeds.OFFSETS)
    assert all(v-o in excluded for v in seeds.KNOWN_MASK_RESERVED for o in seeds.OFFSETS)
    assert report["population_count"]==seeds.SEED_MAX-seeds.SEED_MIN+1-len(excluded)
    assert not report["population_frozen"] and not report["historical_inventory_complete"]
    assert not report["seed_draw_executed"]
    assert len(seeds.OFFSETS)==200
    first=seeds.base_at_ordinal(report,0)
    # Final-stage epoch offsets MAX_OFFSET-19..MAX_OFFSET exclude
    # the entire initial 20-value block, not just its first element.
    assert set(range(seeds.SEED_MIN,seeds.SEED_MIN+20)) <= excluded
    assert first==seeds.SEED_MIN+20
    assert first not in excluded
    assert all(x in excluded for x in range(seeds.SEED_MIN,first))
    assert seeds.base_at_ordinal(report,report["population_count"]-1)==seeds.SEED_MAX
    for ordinal in (0,1,100,100000):
        candidate=seeds.base_at_ordinal(report,ordinal)
        assert candidate not in excluded
        assert candidate-seeds.SEED_MIN-sum(x<candidate for x in excluded)==ordinal
    with pytest.raises(ValueError):
        seeds.base_at_ordinal(report,report["population_count"])
    with pytest.raises(ValueError):
        seeds.base_at_ordinal({**report,"population_count":1},0)
    with pytest.raises(ValueError):
        seeds.prospective_population([True])


def test_wrong_witness_pin_denied_before_execution(monkeypatch):
    monkeypatch.setattr(worker.torch.serialization, "get_safe_globals", lambda: [])
    monkeypatch.setattr(worker, "source_inventory", lambda: {})
    monkeypatch.setattr(worker.admission, "read_pinned_tensor_snapshot", lambda *a, **k: {})
    monkeypatch.setattr(worker, "_bind_fullwidth_bundle", lambda *a, **k: (None, {}, None))
    monkeypatch.setattr(worker, "_execute_bound", lambda **k: pytest.fail("training reached"))
    with pytest.raises(ValueError, match="adapted witness"):
        worker._compose_admitted_trajectory(
            arm=worker.ARMS[0], seed=worker.SEED_MIN, feature_path="never-opened",
            source_pin={}, row_pin=worker.REVIEWED_ROW_CANDIDATE,
            mask_pin=worker.REVIEWED_MASK_CANDIDATE, device="cuda:0", witness_pin="b"*64)
