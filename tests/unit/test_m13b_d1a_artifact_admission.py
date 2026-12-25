from hashlib import sha256
import io

import pytest
import torch

from synaploom.data.streams import tensor_content_sha256
from synaploom.protocols.h1a import H1A_CLASS_ORDER
from synaploom.research import m13b_d1a_artifact_admission as q


@pytest.fixture(autouse=True)
def isolated_allowlist_for_fixture():
    # Torch itself may register additional globals on import. The future
    # dedicated single-purpose data worker must explicitly clear them before
    # admission. Restore the shared pytest process after each test.
    saved=torch.serialization.get_safe_globals()
    torch.serialization.clear_safe_globals()
    try:
        yield
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(saved)


def bundle():
    result={"metadata":{"dataset":"CIFAR100",
                        "feature_extractor":"torchvision.resnet18",
                        "weights":"IMAGENET1K_V1","feature_dim":3,
                        "train_examples":200,"eval_examples":100}}
    for split,n in (("train",200),("eval",100)):
        ids=torch.arange(n,dtype=torch.long)
        y=(37*ids+1)%100
        x=torch.stack((ids.float(),y.float(),torch.ones(n)),dim=1)
        result[split+"_features"]=x
        result[split+"_targets"]=y
    return result


def write_bundle(path, value):
    torch.save(value,path)
    return sha256(path.read_bytes()).hexdigest()


def test_pinned_load_and_exact_original_row_binding(tmp_path):
    p=tmp_path/"generated.pt"
    h=write_bundle(p,bundle())
    loaded=q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    stream,manifest=q.validate_and_bind_bundle(
        loaded,feature_dim=3,train_per_class=2,eval_per_class=1)
    assert len(stream)==10
    for stage,task in enumerate(stream):
        classes=H1A_CLASS_ORDER[stage*10:(stage+1)*10]
        assert task.classes==classes
        for split in ("train","eval"):
            ids=[i for i,y in enumerate(loaded[split+"_targets"].tolist()) if y in classes]
            row=manifest["tasks"][stage][split]
            assert row["original_ids"]==ids
            assert row["features_sha256"]==tensor_content_sha256(
                loaded[split+"_features"][ids])
            assert row["labels_sha256"]==tensor_content_sha256(
                loaded[split+"_targets"][ids])
    assert manifest["record_sha256"]==q._digest(
        {k:v for k,v in manifest.items() if k!="record_sha256"})


def test_wrong_hash_never_invokes_deserializer(tmp_path,monkeypatch):
    p=tmp_path/"generated.pt"
    write_bundle(p,bundle())
    monkeypatch.setattr(torch,"load",lambda *a,**kw:pytest.fail("unverified load"))
    with pytest.raises(ValueError,match="SHA-256"):
        q.read_pinned_tensor_snapshot(p,expected_sha256="0"*64)


def test_exact_snapshot_not_reopened_after_hash(tmp_path,monkeypatch):
    p=tmp_path/"generated.pt"
    h=write_bundle(p,bundle())
    original=torch.load
    def load_snapshot(source,**kwargs):
        p.write_bytes(b"replaced after verification")
        assert isinstance(source,io.BytesIO)
        assert kwargs=={"map_location":"cpu","weights_only":True}
        assert sha256(source.getvalue()).hexdigest()==h
        return original(source,**kwargs)
    monkeypatch.setattr(torch,"load",load_snapshot)
    loaded=q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    assert loaded["train_features"].shape==(200,3)


class UnsupportedFixture:
    pass


def test_restricted_loader_never_falls_back(tmp_path,monkeypatch):
    p=tmp_path/"unsupported.pt"
    h=write_bundle(p,{"unsupported":UnsupportedFixture()})
    original=torch.load
    calls=[]
    def record(*a,**kw):
        calls.append(kw.get("weights_only"))
        return original(*a,**kw)
    monkeypatch.setattr(torch,"load",record)
    with pytest.raises(Exception):
        q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    assert calls==[True]


def test_symlink_and_size_limit(tmp_path,monkeypatch):
    p=tmp_path/"generated.pt"
    h=write_bundle(p,bundle())
    link=tmp_path/"link.pt"
    link.symlink_to(p)
    with pytest.raises(OSError):
        q.read_pinned_tensor_snapshot(link,expected_sha256=h)
    monkeypatch.setattr(q,"MAX_BYTES",16)
    with pytest.raises(ValueError,match="bounded"):
        q.read_pinned_tensor_snapshot(p,expected_sha256=h)


@pytest.mark.parametrize("damage",["dtype","label_dtype","nan","class","count","metadata","extra"])
def test_invalid_bundle_rejected(damage):
    b=bundle()
    if damage=="dtype":
        b["train_features"]=b["train_features"].double()
    elif damage=="label_dtype":
        b["train_targets"]=b["train_targets"].float()
    elif damage=="nan":
        b["eval_features"][0,0]=float("nan")
    elif damage=="class":
        b["eval_targets"][0]=100
    elif damage=="count":
        b["train_targets"][0]=b["train_targets"][1]
    elif damage=="metadata":
        b["metadata"]["weights"]="OTHER"
    else:
        b["unexpected"]=None
    with pytest.raises(ValueError):
        q.validate_and_bind_bundle(b,feature_dim=3,train_per_class=2,eval_per_class=1)


def test_fullwidth_cpu_model_identity_and_fixed_mask():
    before=torch.get_rng_state().clone()
    result=q.fullwidth_model_candidate()
    assert torch.equal(before,torch.get_rng_state())
    assert result["protocol"]["feature_dim"]==512
    assert result["protocol"]["d_model"]==128
    assert result["protocol"]["d_hidden"]==256
    assert result["mask_seed"]==20261026
    assert len(result["fullwidth_mask_sha256_candidate"])==64
    ledger=result["resource_ledger"]
    assert ledger["total_allocated_trainable"]==1172226
    assert ledger["target_synaploom_total_trainable"]==1172196
    assert result["actual_optimizer_steps"]==0
    assert not result["protected_bundle_read"]
    assert not result["independent_attestation"]
    assert not result["science_executable"]


def test_custom_safe_globals_blocked_before_load(tmp_path,monkeypatch):
    p=tmp_path/"generated.pt"
    h=write_bundle(p,bundle())
    monkeypatch.setattr(torch.serialization,"get_safe_globals",lambda:[UnsupportedFixture])
    monkeypatch.setattr(torch,"load",lambda *a,**kw:pytest.fail("unexpected load"))
    with pytest.raises(ValueError,match="safe globals"):
        q.read_pinned_tensor_snapshot(p,expected_sha256=h)


def test_future_real_boundary_pins_required_before_open(monkeypatch):
    monkeypatch.setattr(q,"read_pinned_tensor_snapshot",lambda *a,**kw:pytest.fail("unexpected read"))
    with pytest.raises(ValueError,match="detached"):
        q.admit_frozen_bundle("not-accessed.pt",expected_row_manifest_sha256="")


def test_future_boundary_calls_fixed_historical_pin_and_geometry(monkeypatch):
    loaded={"artificial_stub":True}
    stream=object()
    calls=[]
    def load(path,*,expected_sha256):
        calls.append(("load",path,expected_sha256))
        return loaded
    def validate(value,**kw):
        assert value is loaded
        calls.append(("validate",kw))
        return stream,{"record_sha256":"a"*64}
    monkeypatch.setattr(q,"read_pinned_tensor_snapshot",load)
    monkeypatch.setattr(q,"validate_and_bind_bundle",validate)
    assert q.admit_frozen_bundle("not-accessed.pt",expected_row_manifest_sha256="a"*64)[0] is stream
    assert calls==[("load","not-accessed.pt",q.H1A2_FEATURE_SHA256),
                   ("validate",dict(feature_dim=512,train_per_class=500,eval_per_class=100))]
    with pytest.raises(ValueError,match="detached row manifest"):
        q.admit_frozen_bundle("not-accessed.pt",expected_row_manifest_sha256="b"*64)


def test_historical_version_metadata_scoped_and_tensor_identity(tmp_path,monkeypatch):
    from torch.torch_version import TorchVersion
    fixture=bundle()
    fixture["metadata"]["torch_version"]=TorchVersion("2.14.1+cpu")
    p=tmp_path/"historical_fixture.pt"
    h=write_bundle(p,fixture)
    # A fixture digest stands in for the one hard-coded historical pin.
    # Generic caller-supplied digest must never grant the exception.
    with pytest.raises(Exception,match="TorchVersion"):
        q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    monkeypatch.setattr(q,"H1A2_FEATURE_SHA256",h)
    original=torch.load
    calls=[]
    def record(*args,**kwargs):
        calls.append((kwargs,torch.serialization.get_safe_globals()))
        return original(*args,**kwargs)
    monkeypatch.setattr(torch,"load",record)
    loaded=q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    assert calls==[({"map_location":"cpu","weights_only":True},[TorchVersion])]
    assert torch.serialization.get_safe_globals()==[]
    assert str(loaded["metadata"]["torch_version"])=="2.14.1+cpu"
    for key in ("train_features","train_targets","eval_features","eval_targets"):
        assert tensor_content_sha256(loaded[key])==tensor_content_sha256(fixture[key])
    _,manifest=q.validate_and_bind_bundle(loaded,feature_dim=3,train_per_class=2,eval_per_class=1)
    _,reference=q.validate_and_bind_bundle(fixture,feature_dim=3,train_per_class=2,eval_per_class=1)
    assert manifest==reference
    assert sha256(p.read_bytes()).hexdigest()==h


def test_historical_exception_rejects_other_globals_before_load(tmp_path,monkeypatch):
    from torch.torch_version import TorchVersion
    p=tmp_path/"mixed.pt"
    h=write_bundle(p,{"version":TorchVersion("2.14.1"),"other":UnsupportedFixture()})
    monkeypatch.setattr(q,"H1A2_FEATURE_SHA256",h)
    monkeypatch.setattr(torch,"load",lambda *a,**kw:pytest.fail("unexpected load"))
    with pytest.raises(ValueError,match="unexpected historical checkpoint globals"):
        q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    assert torch.serialization.get_safe_globals()==[]


def test_historical_exception_restores_allowlist_on_failure(tmp_path,monkeypatch):
    from torch.torch_version import TorchVersion
    p=tmp_path/"historical_fixture.pt"
    h=write_bundle(p,{"version":TorchVersion("2.14.1")})
    monkeypatch.setattr(q,"H1A2_FEATURE_SHA256",h)
    def fail(*args,**kwargs):
        assert kwargs["weights_only"] is True
        assert torch.serialization.get_safe_globals()==[TorchVersion]
        raise RuntimeError("injected restricted loader failure")
    monkeypatch.setattr(torch,"load",fail)
    with pytest.raises(RuntimeError,match="injected"):
        q.read_pinned_tensor_snapshot(p,expected_sha256=h)
    assert torch.serialization.get_safe_globals()==[]


@pytest.mark.parametrize("field", ["train_features", "eval_targets"])
def test_shape_preserving_row_or_label_shift_changes_detached_pin(field, monkeypatch):
    value = bundle()
    validate = q.validate_and_bind_bundle
    geometry = dict(feature_dim=3, train_per_class=2, eval_per_class=1)
    _, reference = validate(value, **geometry)
    value[field] = value[field].roll(1, dims=0)
    # Keep the tensor inventory valid. Isolate the row gate from the file gate.
    monkeypatch.setattr(q, "read_pinned_tensor_snapshot", lambda *a, **kw: value)
    monkeypatch.setattr(q, "validate_and_bind_bundle",
                        lambda b, **kw: validate(b, **geometry))
    with pytest.raises(ValueError, match="detached row manifest"):
        q.admit_frozen_bundle("generated", expected_row_manifest_sha256=reference["record_sha256"])


def test_wrong_mask_rejected_before_snapshot(monkeypatch):
    from synaploom.research import m13b_d1a_fullwidth_worker as worker

    monkeypatch.setattr(q, "read_pinned_tensor_snapshot",
                        lambda *a, **kw: pytest.fail("unexpected read"))
    with pytest.raises(ValueError, match="candidate pin"):
        worker._compose_admitted_trajectory(
            arm=worker.ARMS[1], seed=worker.SEED_MIN, feature_path="generated",
            source_pin={}, row_pin=worker.REVIEWED_ROW_CANDIDATE, mask_pin="0"*64,
            device="cuda:0")


@pytest.fixture
def launcher(monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2]/"experiments/scripts/m13b_d1a_owner_host_admission.py"
    spec = importlib.util.spec_from_file_location("admission_launcher", path)
    module = importlib.util.module_from_spec(spec)
    # Restore the caller's environment after importing the CPU-only launcher.
    with monkeypatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "")
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("target", ["module", "spec"])
def test_import_path_must_match_qualified_module_name(launcher, monkeypatch, target):
    inventory = launcher.source_inventory()
    assert launcher.import_paths(inventory)[q.__name__] == "research/m13b_d1a_artifact_admission.py"
    other = str(launcher.ROOT/"src/synaploom/model.py")
    if target == "module":
        monkeypatch.setattr(q, "__file__", other)
    else:
        monkeypatch.setattr(q.__spec__, "origin", other)
    with pytest.raises(ValueError, match="runtime import"):
        launcher.import_paths(inventory)


@pytest.mark.parametrize("changed", ["src/synaploom/model.py", "uv.lock",
                                     "experiments/scripts/m13b_d1a_owner_host_admission.py"])
def test_unfiltered_tree_bytes_checked_despite_clean_status(launcher, monkeypatch, tmp_path, changed):
    # Supply a generated tree listing. The byte comparison uses real Git without a repository.
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    paths = ["src/synaploom/model.py", *launcher.INPUTS]
    for path in paths:
        (tmp_path/path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path/path).write_bytes(b"fixture")
    check = launcher.subprocess.check_output
    blob = launcher.git("hash-object", "--no-filters", "--", paths[0])
    listing = "".join(f"100644 blob {blob}\t{path}\0" for path in paths).encode()
    monkeypatch.setattr(launcher.subprocess, "check_output",
                        lambda cmd, **kw: listing if "ls-tree" in cmd else check(cmd, **kw))
    inventory = {"model.py": sha256(b"fixture").hexdigest()}
    assert launcher.verify_tree("fixture", inventory)["uv.lock"] == inventory["model.py"]
    (tmp_path/changed).write_bytes(b"drift")
    with pytest.raises(ValueError, match="unfiltered source"):
        launcher.verify_tree("fixture", inventory)
