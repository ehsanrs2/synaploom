"""Generated decision scores only."""
import pytest
import torch

from synaploom.research.b01_confusion import stage_confusion


def test_separate_competition_and_local_loss():
    # Column 4 is unseen. The last old example loses both locally and globally.
    logits = torch.tensor([[5., 1, 0, 0, 99], [1., 4, 6, 0, 99], [3., 1, 0, 7, 99],
                           [0., 0, 8, 1, 99], [4., 1, 0, 3, 99]])
    labels = torch.tensor([0, 1, 1, 2, 3])
    original = logits.clone()
    out = stage_confusion(logits, labels, [(1, 0), (3, 2)])
    assert torch.equal(original, logits)
    assert out["task_confusion"] == [[1, 2], [1, 1]]
    assert out["old_to_new_fraction"] == 2/3 and out["old_to_new_error_share"] == 1
    old, new = out["by_task"]
    assert old["mean_competing_task_margin"] == (5 - 2 - 6)/3
    assert old["within_task_errors"] == old["recoverable_errors"] == 1
    assert new["accuracy"] == .5 and new["oracle_accuracy"] == 1
    for row in (old, new):
        assert row["correct"] + row["within_task_errors"] + row["recoverable_errors"] == row["examples"]


def test_ties_use_global_ids_and_old_to_old_errors_are_distinct():
    out = stage_confusion(torch.ones(3, 5), torch.tensor([2, 0, 1]), [[3, 2], [0], [1]])
    assert out["task_confusion"] == [[0, 1, 0]] * 3
    assert out["old_errors"] == 1 and out["old_to_new_error_share"] == 0
    assert out["by_task"][0]["recoverable_errors"] == 1


def test_perfect_and_first_stage_undefined_denominators():
    scores = torch.eye(4)
    first = stage_confusion(scores[:2], torch.arange(2), [[0, 1]])
    assert first["old_to_new_fraction"] is None
    assert first["by_task"][0]["mean_competing_task_margin"] is None
    full = stage_confusion(scores, torch.arange(4), [[0, 1], [2, 3]])
    assert full["old_to_new_fraction"] == 0
    assert full["old_to_new_error_share"] is None
    assert full["task_confusion"] == [[2, 0], [0, 2]]


@pytest.mark.parametrize("groups, labels", [
    ([[0], [0]], [0]), ([[0], [1]], [0]), ([[0]], [1]), ([[0]], [-1]),
    ([[True]], [1]), ([[2]], [0]), ([[]], [0]), ([], [0]), ([[0]], [0.])])
def test_reject_invalid_or_incomplete_stage(groups, labels):
    with pytest.raises(ValueError):
        stage_confusion(torch.eye(2)[:1], torch.tensor(labels), groups)


def test_reject_nonfinite():
    with pytest.raises(ValueError):
        stage_confusion(torch.tensor([[float("nan")]]), torch.tensor([0]), [[0]])


def test_new_centroid_can_divert_old_prediction_with_unchanged_old_means():
    from synaploom.research.b02_ncm import StreamingNCM

    model = StreamingNCM(4, 1)
    model.update(torch.tensor([[0.], [6.]]), torch.tensor([0, 1]))
    x = torch.tensor([[2.], [6.], [2.5]])
    y = torch.arange(3)
    old = stage_confusion(model.scores(x[:2]), y[:2], [[0, 1]])
    assert old["by_task"][0]["correct"] == 2
    model.update(x[2:], y[2:])
    scores = model.scores(x)
    new = stage_confusion(scores, y, [[0, 1], [2]])
    assert new["old_to_new"] == new["by_task"][0]["recoverable_errors"] == 1
    assert new["by_task"][0]["within_task_errors"] == 0
    scores[0, 1] = -torch.inf
    with pytest.raises(ValueError):
        stage_confusion(scores, y, [[0, 1], [2]])
