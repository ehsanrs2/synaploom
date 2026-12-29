from types import SimpleNamespace
import pytest
import torch

from synaploom.research import m13b_d1a_actual_cpu_training_path as path


@pytest.mark.parametrize("damage", ["missing", "shape", "nan", "weight_decay", "reordered"])
def test_momentum_for_updated_parameters_only(damage):
    model = torch.nn.Linear(2, 1)
    proto = SimpleNamespace(learning_rate=.02, momentum=.9, weight_decay=.001)
    opt = torch.optim.SGD(model.parameters(), lr=.02, momentum=.9, weight_decay=.001)
    model.weight.grad = torch.ones_like(model.weight)
    opt.step()
    path._verify_sgd(model, opt, proto, {model.weight})
    state = opt.state[model.weight]
    if damage == "missing":
        state.clear()
    elif damage == "shape":
        state["momentum_buffer"] = torch.zeros(3)
    elif damage == "nan":
        state["momentum_buffer"].fill_(float("nan"))
    elif damage == "weight_decay":
        opt.param_groups[0]["weight_decay"] = 0.
    else:
        opt.param_groups[0]["params"].reverse()
    with pytest.raises(ValueError):
        path._verify_sgd(model, opt, proto, {model.weight})
