"""No real draws. Use the same mock rank for every pair."""
import importlib.util
from pathlib import Path

import pytest

from synaploom.research.m13b_d1a_seed_population import prospective_population

script = Path(__file__).resolve().parents[2] / "experiments/scripts/m13b_d1a_draw_transaction.py"
spec = importlib.util.spec_from_file_location("draw_fixture", script)
tx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tx)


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
