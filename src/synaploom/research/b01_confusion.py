"""Offline B01 stage diagnostics from a single set of CPU logits."""

from collections.abc import Sequence

import torch


@torch.no_grad()
def stage_confusion(
    logits: torch.Tensor, targets: torch.Tensor, seen_tasks: Sequence[Sequence[int]]
) -> dict:
    """Compare seen-class and true-task decisions without a second forward.

    Pass outputs (unseen columns may be masked with negative infinity) with global class columns and chronological disjoint
    class groups through the current stage. Ties favor the smallest global ID.
    Matrix rows denote true tasks and columns denote predicted tasks. Fractions
    with no eligible examples and margins without competing tasks are undefined.
    """
    if (logits.device.type != "cpu" or targets.device.type != "cpu"
            or logits.ndim != 2 or targets.shape != logits.shape[:1]
            or not logits.is_floating_point() or targets.dtype != torch.long
            or torch.isnan(logits).any() or torch.isposinf(logits).any()):
        raise ValueError("expected CPU logits [N,C] and int64 targets [N]")
    n, width = logits.shape
    groups = len(seen_tasks)
    if not groups or n == 0:
        raise ValueError("empty stage")
    owner = torch.full((width,), -1, dtype=torch.long, device="cpu")
    for task, classes in enumerate(seen_tasks):
        if not len(classes):
            raise ValueError("empty task")
        for label in classes:
            if type(label) is not int or not 0 <= label < width or owner[label] != -1:
                raise ValueError("invalid or duplicate class")
            owner[label] = task
    if (targets < 0).any() or (targets >= width).any() or (owner[targets] < 0).any():
        raise ValueError("target outside seen classes")

    truth = owner[targets]
    seen = owner >= 0
    if not torch.isfinite(logits[:, seen]).all():
        raise ValueError("nonfinite seen scores")
    predicted = logits.masked_fill(~seen, -torch.inf).argmax(1)
    destination = owner[predicted]
    matrix = torch.bincount(truth * groups + destination, minlength=groups**2).view(groups, groups)
    if (matrix.sum(1) == 0).any():
        raise ValueError("missing task observations")

    rows = []
    for task in range(groups):
        idx = truth == task
        local = owner == task
        scores, labels = logits[idx], targets[idx]
        total = len(labels)
        correct = int((predicted[idx] == labels).sum())
        oracle = scores.masked_fill(~local, -torch.inf).argmax(1)
        within = int((oracle == labels).sum())
        margin = None
        if groups > 1:
            rival = scores[:, seen & ~local].amax(1)
            target = scores.gather(1, labels[:, None]).squeeze(1)
            margins = target.double() - rival.double()
            mean = margins.mean()
            if not torch.isfinite(mean):
                raise ValueError("nonfinite margin")
            margin = float(mean)
        rows.append(dict(task=task, examples=total, correct=correct, oracle_correct=within,
                         accuracy=correct / total, oracle_accuracy=within / total,
                         within_task_errors=total - within, recoverable_errors=within - correct,
                         mean_competing_task_margin=margin))

    old_total = sum(r["examples"] for r in rows[:-1])
    old_errors = old_total - sum(r["correct"] for r in rows[:-1])
    diverted = int(matrix[:-1, -1].sum())
    return dict(stage=groups - 1, task_confusion=matrix.tolist(), by_task=rows,
                old_examples=old_total, old_errors=old_errors, old_to_new=diverted,
                old_to_new_fraction=diverted / old_total if old_total else None,
                old_to_new_error_share=diverted / old_errors if old_errors else None)
