"""Generated, initialized models only. No data input or optimizer."""
import importlib.util
import json
from pathlib import Path


def test_matched_full_width_companion_probe():
    source = Path(__file__).resolve().parents[2] / "experiments/scripts/m13b_d1a_companions.py"
    spec = importlib.util.spec_from_file_location("companions", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    weights = {4: .75, 1: .25}
    _, aligned, _ = module._anchor_view({"logits": [0., 1.], "weights": weights})
    assert aligned == weights
    report = module.run()
    assert not report["trained"] and not report["science_executable"]
    assert report["eval_policy_sha256"] == "e639086968337c07cf71cfdeb347f7b25b17028c25aa2760b7c8deef9e21abf7"
    arms = report["arms"]
    assert len({a["groups_sha256"] for a in arms.values()}) == 1
    assert len({a["state_sha256"] for a in arms.values()}) == 3
    for size in ("232", "256"):
        assert all(a["by_size"][size]["comparisons"] == 24 for a in arms.values())
        assert all(a["by_size"][size]["within_size"]["comparisons"] == 24 for a in arms.values())
        fixed = arms["fixed_initial"]["by_size"][size]
        assert fixed["selection_changes"] == fixed["weight_changes"] == 0
        assert fixed["max_logit_linf"] < 1e-5
        assert fixed["within_size"]["max_logit_linf"] < 1e-5
        initial = arms["progressive_initial"]["by_size"][size]
        assert initial["selection_changes"] == 0
        assert initial["weight_changes"] > 0
        assert initial["within_size"]["weight_changes"] > 0
    assert '"logits"' not in json.dumps(report)
