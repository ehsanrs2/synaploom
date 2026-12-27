"""Synthetic CPU controls for the B02 streaming baseline."""
import pytest
import torch

from synaploom.research.b02_ncm import StreamingNCM


def test_revisited_classes_match_offline_means_with_constant_storage():
    x = torch.tensor([[2., 1.], [6., 2.], [0., 1.], [6., 4.], [4., 1.]], requires_grad=True)
    y = torch.tensor([3, 1, 3, 1, 3])
    model = StreamingNCM(5, 2)
    assert model.state_bytes == 5 * (2 * 8 + 8)
    with pytest.raises(ValueError, match="no observed"):
        model.predict(x)
    model.update(x[:1], y[:1])
    assert model.predict(x).tolist() == [3] * len(x)
    model.update(x[1:4], y[1:4])
    model.update(x[4:], y[4:])
    assert model.state_bytes == 120
    scores = model.scores(x)
    assert not scores.requires_grad
    assert torch.isneginf(scores[:, [0, 2, 4]]).all()
    for c in (1, 3):
        mean = x[y == c].double().mean(0)
        torch.testing.assert_close(scores[:, c], -(x.double() - mean).square().sum(1))
    assert model.predict(x).tolist() == y.tolist()
    x.detach().zero_()
    assert model.predict(torch.tensor([[6., 3.]])).item() == 1


def test_tie_is_resolved_across_seen_classes_only():
    model = StreamingNCM(4, 1)
    model.update(torch.tensor([[-2.], [2.]]), torch.tensor([3, 1]))
    assert model.predict(torch.zeros(1, 1)).item() == 1


@pytest.mark.parametrize("bad", [torch.tensor([-1]), torch.tensor([3]), torch.tensor([1.]),
                                  torch.tensor([[1]]), torch.tensor([0, 2])])
def test_rejected_batch_cannot_change_predictions(bad):
    model = StreamingNCM(3, 1)
    x = torch.tensor([[1.]])
    model.update(x, torch.tensor([1]))
    before = model.scores(x)
    with pytest.raises(ValueError):
        model.update(x * 3, bad)
    with pytest.raises(ValueError):
        model.update(x * torch.nan, torch.tensor([0]))
    assert torch.equal(before, model.scores(x))


def test_overflow_is_atomic():
    model = StreamingNCM(2, 1)
    model.update(torch.zeros(1, 1), torch.tensor([0]))
    with pytest.raises(OverflowError):
        model.update(torch.full((2, 1), 1e308, dtype=torch.float64), torch.tensor([1, 1]))
    assert model.predict(torch.ones(1, 1)).item() == 0
