"""One generated CPU update with shared or disjoint parameter support."""
import json

import torch
from torch.nn.functional import cross_entropy, cosine_similarity

from synaploom.research.b01_confusion import stage_confusion


def _scores(x, weight):
    return torch.stack((x * weight, -x * weight), dim=1)


def _condition(new_index):
    # Both assignments allocate two coefficients and start at identical logits.
    w = torch.ones(2, dtype=torch.float64, device="cpu", requires_grad=True)
    old_probe = w.new_tensor([.5, -.5])
    new_train = w.new_tensor([1., -1.])
    y = torch.tensor([0, 1], device="cpu")

    def old_loss(weights):
        return cross_entropy(_scores(old_probe, weights[0]), y)

    def new_loss(weights):
        return cross_entropy(_scores(new_train, weights[new_index]), y.flip(0))

    old_grad, = torch.autograd.grad(old_loss(w), w)
    new_grad, = torch.autograd.grad(new_loss(w), w)
    # Unit learning rate. The diagnostic old probe never contributes to SGD.
    after = w.detach() - new_grad
    before = w.detach()
    anchors = w.new_tensor([1.25, -1.25, 1.25, -1.25, -2., 2.])
    offset = w.new_tensor([-.5, -.5, .5, .5, 3., 3.])
    labels = torch.tensor([0, 1, 0, 1, 2, 3], device="cpu")

    def evaluate(weights):
        old = _scores(anchors, weights[0])
        new = _scores(anchors, weights[new_index]) + offset[:, None]
        report = stage_confusion(torch.cat((old, new), dim=1), labels, [[0, 1], [2, 3]])
        old_row, new_row = report["by_task"]
        return dict(old_only=old_row["oracle_accuracy"], old_all=old_row["accuracy"],
                    competition_errors=old_row["recoverable_errors"],
                    within_errors=old_row["within_task_errors"], new_all=new_row["accuracy"],
                    old_to_new=report["old_to_new_fraction"])

    return dict(before=evaluate(before), after=evaluate(after),
                gradient_dot=float(old_grad @ new_grad),
                gradient_cosine=float(cosine_similarity(old_grad, new_grad, dim=0)),
                old_loss_change=float(old_loss(after) - old_loss(before)),
                new_loss_change=float(new_loss(after) - new_loss(before)),
                old_parameter_change=float(after[0] - before[0]))


def run():
    return {"shared": _condition(0), "disjoint": _condition(1)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
