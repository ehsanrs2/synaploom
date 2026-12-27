from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


def test_matched_centroid_and_drift_interventions():
    script = Path(__file__).resolve().parents[2] / "experiments/scripts/b01_stream.py"
    spec = spec_from_file_location("b01_stream", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    before = torch.get_rng_state()
    results = module.run()
    assert results == module.run()
    assert torch.equal(before, torch.get_rng_state())
    for condition in ("frozen", "reflected"):
        a = results["balanced_" + condition].copy()
        b = results["imbalanced_" + condition].copy()
        assert a.pop("support_counts") == (2, 2, 2, 2)
        assert b.pop("support_counts") == (2, 8, 16, 2)
        assert a == b
        assert a["state_bytes"] == 64
        assert a["initial_old_accuracy"] == 1
        assert a["new_to_old"] == .5
        assert a["old_recoverable_errors"] + a["old_within_task_errors"] == 4 * (1 - a["final_old_accuracy"])
    frozen = results["balanced_frozen"]
    assert frozen["task_confusion"] == [[2, 2], [2, 2]]
    assert frozen["old_to_new"] == .5
    assert frozen["old_mean_displacement"] == frozen["within_task_accuracy_change"] == 0
    assert frozen["old_recoverable_errors"] == 2
    reflected = results["balanced_reflected"]
    assert reflected["task_confusion"] == [[4, 0], [2, 2]]
    assert reflected["old_to_new"] == reflected["final_old_accuracy"] == 0
    assert reflected["old_mean_displacement"] == 8
    assert reflected["old_within_task_errors"] == 4
    assert reflected["within_task_accuracy_change"] == -1
