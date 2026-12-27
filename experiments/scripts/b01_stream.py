"""Generated CPU counterexamples for B01 and B02. No study inputs or RNG."""
import json

import torch

from synaploom.research.b01_confusion import stage_confusion
from synaploom.research.b02_ncm import StreamingNCM


@torch.no_grad()
def run():
    tasks = [[0, 1], [2, 3]]
    # Each support pair is symmetric about its class centroid. Repeat
    # pairs to change frequency alone while keeping means exactly fixed.
    supports = torch.tensor([[-.125, .125], [7.875, 8.125],
                             [1.875, 2.125], [9.875, 10.125]], device="cpu")
    anchors = torch.tensor([.25, 1.75, 8.25, 9.75, .75, 2.25, 8.75, 10.25],
                           device="cpu").reshape(-1, 1)
    labels = torch.arange(4, device="cpu").repeat_interleave(2)
    reports = {}
    for counts in ((2, 2, 2, 2), (2, 8, 16, 2)):
        model = StreamingNCM(4, 1)
        for stage, classes in enumerate(tasks):
            for c in classes:
                model.update(supports[c].repeat(counts[c] // 2).reshape(-1, 1),
                             torch.full((counts[c],), c, device="cpu"))
            if stage == 0:
                initial = stage_confusion(model.scores(anchors[:4]), labels[:4], tasks[:1])
        old = anchors[:4]
        for name, current in (("frozen", old), ("reflected", 8 - old)):
            x = torch.cat([current, anchors[4:]])
            final = stage_confusion(model.scores(x), labels, tasks)
            row = final["by_task"][0]
            reverse = final["task_confusion"][1][0]
            report = dict(
                support_counts=counts, state_bytes=model.state_bytes,
                initial_old_accuracy=initial["by_task"][0]["accuracy"],
                final_old_accuracy=row["accuracy"],
                within_task_accuracy_change=row["oracle_accuracy"] - initial["by_task"][0]["oracle_accuracy"],
                old_mean_displacement=float((current - old).abs().mean()),
                old_to_new=final["old_to_new_fraction"],
                new_to_old=reverse / final["by_task"][1]["examples"],
                old_recoverable_errors=row["recoverable_errors"],
                old_within_task_errors=row["within_task_errors"],
                task_confusion=final["task_confusion"],
            )
            reports[("balanced" if counts[1] == 2 else "imbalanced") + "_" + name] = report
    return reports


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
