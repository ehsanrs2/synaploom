"""No real draws. Use the same mock rank for every pair."""
import pytest

from synaploom.research import m13b_d1a_draw_transaction as tx
from synaploom.research.m13b_d1a_seed_population import prospective_population


@pytest.fixture
def fixture(tmp_path):
    population = prospective_population([])
    return tmp_path, population, dict(population_sha256=population["record_sha256"],
                                      protocol_sha256="a"*64)


def test_immutable_rank_transaction(fixture):
    root, population, pins = fixture
    calls = []

    def source(upper):
        assert (root / "d1a-ranks-v1/claim").is_file()
        calls.append(upper)
        return 0

    closure = tx._record_once(root, population, rank_source=source, **pins)
    assert calls == [population["population_count"]]*360
    registry = tx.verify_transaction(root, population, closure_sha256=closure, **pins)
    assert len(registry["slots"]) == 720
    assert len({slot["seed"] for slot in registry["slots"]}) == 1
    assert [slot["draw_index"] for slot in registry["slots"][::2]] == list(range(360))
    with pytest.raises(FileExistsError):
        tx._record_once(root, population, rank_source=source, **pins)
    assert len(calls) == 360
    with pytest.raises(ValueError):
        tx.verify_transaction(root, population, closure_sha256="0"*64, **pins)
    (root / "d1a-ranks-v1/part-1").write_bytes((root / "d1a-ranks-v1/part-0").read_bytes())
    with pytest.raises(ValueError, match="partition"):
        tx.verify_transaction(root, population, closure_sha256=closure, **pins)


def test_interrupted_rank_transaction(fixture):
    root, population, pins = fixture

    def fail(upper):
        raise OSError("entropy unavailable")

    with pytest.raises(ValueError):
        tx._record_once(root, population, rank_source=fail, **dict(pins, protocol_sha256=None))
    assert not list(root.iterdir())
    with pytest.raises(OSError, match="entropy"):
        tx._record_once(root, population, rank_source=fail, **pins)
    with pytest.raises(FileExistsError):
        tx._record_once(root, population, rank_source=fail, **pins)
    with pytest.raises(FileNotFoundError):
        tx.verify_transaction(root, population, closure_sha256="0"*64, **pins)


def test_admission_requires_all_detached_commitments(fixture):
    root, population, pins = fixture
    execution = dict(pins={}, runtime={}, device_uuid="mock", launcher_sha256="b"*64,
                     guard_sha256="c"*64, cleanup_commit_margin_ms=10000, close_reserve_ms=10000)
    tx.io._write_new(root, "population", population)
    pins["protocol_sha256"] = tx.io._write_new(root, "protocol", dict(
        population_sha256=pins["population_sha256"], design_sha256=tx.NUMERIC_DESIGN_SHA256, execution=execution))
    closure = tx._record_once(root, population, rank_source=lambda upper: 0, **pins)
    registry = tx.verify_transaction(root, population, closure_sha256=closure, **pins)
    commitments = dict(pins, closure_sha256=closure, registry_sha256=tx.digest(registry))
    assert tx.verify_admission(root, commitments)["registry"] == registry
    alias = root / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        tx.verify_admission(alias, commitments)
    for field in commitments:
        with pytest.raises(ValueError):
            tx.verify_admission(root, dict(commitments, **{field: "f"*64}))
    with pytest.raises(RuntimeError, match="SCIENCE_GPU_NO_GO"):
        tx.contract.run_supervised_science()


def test_numeric_design_pin_matches_reviewed_record():
    from hashlib import sha256
    from pathlib import Path
    docs = Path(__file__).resolve().parents[2] / "docs/research/m13b_external_baselines"
    raw = (docs / "D1A_OWNER_APPROVED_NUMERIC_DESIGN_V1.json").read_bytes()
    assert sha256(raw).hexdigest() == tx.NUMERIC_DESIGN_SHA256
