"""Independent static D1-A accounting. No forward, training, data or CUDA."""

import torch

from synaploom.model import SynapLoomModel
from synaploom.protocols.h1a2 import h1a2_protocol
from synaploom.research.fixed_sparse_baseline import build_h1a_fixed_sparse_feasibility
from synaploom.research.m13b_d1a_actual_cpu_training_path import _Witness
from synaploom.research.m13b_stagewise_budget import build_m13b_stagewise_audit


def _size(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def test_d1a_reachable_weights_and_train_plus_evaluation_work():
    protocol = h1a2_protocol()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        progressive = SynapLoomModel(protocol.model_config())
        fixed, ledger = build_h1a_fixed_sparse_feasibility(protocol, seed=13)

    graph = progressive.graph_state.config
    assert graph.message_rounds == graph.q_max == 0
    assert _size(progressive.executor.relations) == 16_384
    shared = sum(map(_size, (progressive.encoder, progressive.router, progressive.head)))
    expert = _size(progressive.executor.microcircuits[0])
    assert (shared, expert, _size(progressive.graph_state)) == (94_948, 66_176, 2_048)
    assert [shared + r * (expert + graph.router_dim) for r in (4, 13)] == [360_164, 956_900]

    assert fixed.first.mask.any(dim=1).all() and fixed.second.mask.any(dim=0).all()
    masks = [layer.mask for layer in fixed.masked_layers()]
    body = sum(mask.numel() for mask in masks)
    enabled = sum(int(mask.sum()) for mask in masks)
    assert sum(m.numel() * m.element_size() for m in masks) == ledger.mask_buffer_bytes == 1_089_024
    assert _size(fixed) - body + enabled == 361_734

    # Independently sum all linear forward work using layer sizes and the
    # witness evaluation schedule. Training has nine delayed recruitments.
    shared_macs = fixed.encoder.weight.numel() + fixed.head.weight.numel()
    routed_macs = shared_macs + progressive.router.query.weight.numel() + graph.top_k * (
        2 * graph.d_model * graph.d_hidden)
    totals = build_m13b_stagewise_audit()["all_task_linear_mac_estimates"]
    assert totals["progressive_reserve"] == (
        1_000_000 * routed_macs + graph.router_dim * (800 * sum(range(4, 14)) - 9))
    assert totals["fixed_sparse_ideal"] == 1_000_000 * (shared_macs + enabled)
    assert totals["fixed_sparse_dense_kernel_linear_proxy"] == 1_000_000 * (shared_macs + body)

    witness = _Witness(None, None, "progressive_reserve", progressive, None, None)
    calls = list(witness._expected_counts())
    assert len(calls) == 255
    scores = sum(4 * (4 + stage) * graph.router_dim for _, stage, *_ in calls)
    assert 255_000 * routed_macs + scores == 91_001_472_000
    assert 255_000 * (shared_macs + enabled) == 91_001_340_000
    assert 255_000 * (shared_macs + body) == 297_676_800_000
