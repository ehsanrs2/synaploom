"""Synthetic host records and the existing reviewed population only."""
from hashlib import sha256
import pytest

from synaploom.research import m13b_d1a_freeze as freeze


def test_freeze_inputs_and_drift(tmp_path):
    hashes = {name: sha256((freeze.ROOT / name).read_bytes()).hexdigest() for name in freeze.INPUTS}
    checkout = dict(input_sha256=hashes, uv_lock_sha256=hashes["uv.lock"],
                    source_py_inventory=freeze.worker.source_inventory(), commit="a"*40, tree="b"*40)
    runtime = dict(torch="mock", cuda="mock", lock_sha256=hashes["uv.lock"], driver="mock",
                   runtime_sha256="a"*64, worker_sha256="b"*64)
    common = dict(source=checkout, runtime=dict(torch="mock", torch_cuda_build="mock",
                  cpu_threads=4, cuda_initialized=False, cuda_visibility_disabled=True),
                  actual_optimizer_steps=0, model_forward_calls=0, protocol_frozen=False,
                  seed_draw_executed=False, protected_scores_accessed=False,
                  science_executable=False, gpu_authorized=False)
    host = dict(common, mode="HOST_ONLY", evidence=dict(model_identity=dict(
        fullwidth_mask_sha256_candidate=freeze.worker.REVIEWED_MASK_CANDIDATE)))
    data = dict(common, mode="DATA_ADMISSION_ONLY", evidence=dict(
        feature_sha256=freeze.worker.H1A2_FEATURE_SHA256,
        row_manifest_sha256_candidate=freeze.worker.REVIEWED_ROW_CANDIDATE,
        adapted_witness_sha256=freeze.WITNESS, restricted_load_passed=True))
    for record in (host, data):
        record["record_sha256"] = freeze.digest(record)
    kw = dict(checkout=checkout, runtime=runtime, device_uuid="GPU-00000000-0000-0000-0000-000000000000")
    protocol, population, review = freeze.candidate(host, data, **kw)
    assert population["population_count"] == 4293866884
    assert population["record_sha256"] == review["population_sha256"]
    assert review["protocol_sha256"] == sha256(freeze.tx.io._canonical(protocol)).hexdigest()
    assert not population["seed_draw_executed"]
    calls = []

    def endpoint(upper):
        assert (tmp_path / "d1a-ranks-v1/claim").exists()
        calls.append(upper)
        return 0

    options = dict(review_sha256=freeze.digest(review), rank_source=endpoint)
    with pytest.raises(ValueError):
        freeze._record_candidate_ranks(tmp_path, protocol, population, dict(review, protocol_sha256="f"*64), **options)
    changed = dict(review, input_sha256=dict(hashes, **{"uv.lock": "f"*64}))
    with pytest.raises(ValueError, match="drift"):
        freeze._record_candidate_ranks(tmp_path, protocol, population, changed,
                                       review_sha256=freeze.digest(changed), rank_source=endpoint)
    with pytest.raises(ValueError):
        freeze.candidate(host, data, **dict(kw, device_uuid="wrong"))
    assert not calls and not list(tmp_path.iterdir())
    detached = freeze._record_candidate_ranks(tmp_path, protocol, population, review, **options)
    bound = freeze.tx.verify_admission(tmp_path, detached)
    assert len(bound["registry"]["slots"]) == 720
    with pytest.raises(FileExistsError):
        freeze._record_candidate_ranks(tmp_path, protocol, population, review, **options)
    assert calls == [population["population_count"]]*360
    with pytest.raises(ValueError):
        freeze.candidate(host, dict(data, mode="HOST_ONLY"), **kw)
    data["evidence"]["adapted_witness_sha256"] = "0"*64
    del data["record_sha256"]
    data["record_sha256"] = freeze.digest(data)
    with pytest.raises(ValueError, match="mismatch"):
        freeze.candidate(host, data, **kw)
