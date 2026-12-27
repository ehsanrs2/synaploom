"""CPU replay of scheduled recruitment across a real checkpoint boundary."""

import torch
from torch.nn import functional as F

from synaploom.config import GraphConfig, ModelConfig
from synaploom.model import SynapLoomModel
from synaploom.research.grouped_sample_routing import GroupedSampleRouting
from synaploom.research.sample_routing import SampleRoutingReference


def _setup(wrapper, seed):
    graph = GraphConfig(
        num_nodes=6, initial_recruited=2, top_k=2, q_max=0,
        d_model=8, d_hidden=16, router_dim=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        network = wrapper(SynapLoomModel(ModelConfig(input_dim=5, num_classes=3, graph=graph)))
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01, momentum=0.9, weight_decay=0.001)
    return network, optimizer, torch.Generator().manual_seed(13)


def _step(run, index):
    network, optimizer, generator = run
    x = torch.randn(8, 5, generator=generator)
    # Revisit each imprint on the immediately following batch.
    x[0] = torch.eye(5)[index // 2]
    targets = torch.randint(3, (8,), generator=generator)
    optimizer.zero_grad(set_to_none=True)
    out = network(x)
    F.cross_entropy(out.logits, targets).backward()
    optimizer.step()
    node = 2 + index // 2
    state = network.model.graph_state
    if index % 2 == 0:
        assert state.recruited_ids().tolist() == list(range(node))
        assert node not in out.selected_node_ids
        state.recruit(node, F.normalize(out.queries[0].detach(), dim=0))
        assert state.recruited_ids().tolist() == list(range(node + 1))
    else:
        assert node in out.selected_node_ids[0]
    return (out.selected_node_ids, out.logits.detach(), out.weights.detach(),
            out.queries.detach(), [p.grad for p in network.parameters()])


def _state(run):
    network, optimizer, generator = run
    return dict(model=network.state_dict(), optimizer=optimizer.state_dict(), rng=generator.get_state())


def test_recruitment_checkpoint_replays_grouped_sgd_and_matches_row_reference(tmp_path):
    reference = _setup(SampleRoutingReference, 7)
    grouped = _setup(GroupedSampleRouting, 7)
    tolerance = dict(atol=1e-6, rtol=1e-5)
    for index in range(4):
        if index == 2:
            path = tmp_path / "training.pt"
            assert grouped[1].state
            torch.save(dict(**_state(grouped), step=index), path)
            restored = _setup(GroupedSampleRouting, 91)
            saved = torch.load(path, weights_only=True)
            assert saved["step"] == index
            restored[0].load_state_dict(saved["model"])
            restored[1].load_state_dict(saved["optimizer"])
            restored[2].set_state(saved["rng"])
            torch.testing.assert_close(_state(restored), _state(grouped), atol=0, rtol=0)

        expected = _step(reference, index)
        actual = _step(grouped, index)
        assert torch.equal(actual[0], expected[0])
        torch.testing.assert_close(actual, expected, **tolerance)
        torch.testing.assert_close(_state(grouped), _state(reference), **tolerance)
        if index >= 2:
            torch.testing.assert_close(_step(restored, saved["step"]), actual, atol=0, rtol=0)
            saved["step"] += 1
            torch.testing.assert_close(_state(restored), _state(grouped), atol=0, rtol=0)
