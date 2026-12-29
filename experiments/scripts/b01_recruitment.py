"""Generated CPU counterexample for gradient-triggered recruitment. No study inputs."""
import json
from itertools import product

import torch
from torch.nn.functional import cosine_similarity, cross_entropy

from synaploom.research.b01_confusion import stage_confusion


# Each entry describes an independent pair of old and incoming binary heads.
# alpha is the incoming head's loading on the old parameter. Signed magnitudes
# encode the two incoming training batches. A negative sign reverses labels.
MOTIF = ("weak", "strong", "aligned", "transient", "strong", "low", "aligned", "strong")
BATCHES = {
    "weak": (.9, -.2, -.2),
    "strong": (.9, -1., -1.),
    "aligned": (.9, 1., 1.),
    "transient": (.9, -1., .3),
    "low": (.1, -1., -1.),
}
N = 3 * len(MOTIF)
RESERVES = 4
POLICIES = ("never", "scheduled", "cosine", "live", "stored")


def _scores(x, w):
    return torch.stack((x * w, -x * w), dim=1)


def _candidate(name):
    alpha, first, second = BATCHES[name]
    w = torch.ones(2, dtype=torch.float64, device="cpu", requires_grad=True)
    y = torch.tensor([0, 1], device="cpu")
    mix = w.new_tensor([alpha, 1 - alpha])

    def gradient(route, size):
        x = w.new_tensor([abs(size), -abs(size)])
        loss = cross_entropy(_scores(x, route @ w), y if size > 0 else y.flip(0))
        return torch.autograd.grad(loss, w)[0]

    old_route = w.new_tensor([1., 0.])
    # Store only a gradient computed at old fit time. Future decisions made
    # with this snapshot do not use old examples. Live probes are separate.
    stored = gradient(old_route, .75)
    live = gradient(old_route, .5)
    incoming = torch.stack([gradient(mix, size) for size in (first, second)])
    cosines = cosine_similarity(incoming, live.expand_as(incoming), dim=1)
    harmful = -incoming @ live
    estimated = -incoming @ stored
    update = incoming.mean(dim=0)
    # A fresh reserve copies the old scalar before the same new-head update.
    # Since each pair is visited once, this local calculation exactly models
    # independent coordinates and never reads the held-out probes to decide.
    after = w.detach() - update

    def audit(old_weight):
        anchors = w.new_tensor([1.25, -1.25, 1.25, -1.25, 2., -2.])
        offsets = w.new_tensor([-.5, -.5, .5, .5, 3., 3.])
        new_target = y if first > 0 else y.flip(0)
        labels = torch.cat((y, y, new_target + 2))
        old = _scores(anchors, old_weight)
        new = _scores(anchors, mix @ after) + offsets[:, None]
        report = stage_confusion(torch.cat((old, new), dim=1), labels, [[0, 1], [2, 3]])
        before = _scores(anchors[:4], 1.)
        delta = cross_entropy(old[:4], labels[:4]) - cross_entropy(before, labels[:4])
        return dict(old_only=report["by_task"][0]["oracle_accuracy"],
                    old_all=report["by_task"][0]["accuracy"],
                    old_to_new=report["old_to_new_fraction"],
                    new_all=report["by_task"][1]["accuracy"], old_loss_change=float(delta))

    return dict(cosine=float(cosines[0]), overlap_loading=alpha,
                conflict_scores=harmful.tolist(), stored_scores=estimated.tolist(),
                sign_flip=bool((cosines[0] < 0) != (cosines[1] < 0)),
                shared=audit(after[0]), recruited=audit(1.))


def _trigger(policy, stage, row, threshold):
    if policy == "never":
        return False
    if policy == "scheduled":
        return stage % (N // RESERVES) == 0
    if policy == "cosine":
        return row["cosine"] < 0
    if policy == "live":
        return min(row["conflict_scores"]) > threshold
    if policy == "stored":
        return min(row["stored_scores"]) > threshold
    raise ValueError("unknown policy")


def _stream(rows, shift, policy, threshold):
    decisions = []
    blocked = false = missed = hits = 0
    metrics = {k: 0. for k in rows["weak"]["shared"]}
    for stage in range(N):
        row = rows[MOTIF[(stage + shift) % len(MOTIF)]]
        request = _trigger(policy, stage, row, threshold)
        recruit = request and len(decisions) < RESERVES
        if recruit:
            decisions.append(stage)
        blocked += int(request and not recruit)
        # Counterfactual audit only. An error means a loss of old-only accuracy.
        harm = row["shared"]["old_only"] < 1.
        hits += int(recruit and harm)
        false += int(recruit and not harm)
        missed += int(not recruit and harm)
        for key, value in row["recruited" if recruit else "shared"].items():
            metrics[key] += value / N
    return dict(**metrics, recruited=decisions, hits=hits, false=false,
                missed=missed, blocked=blocked,
                exhausted_at=decisions[-1] + 1 if len(decisions) == RESERVES else None)


def run(threshold=.2):
    rows = {name: _candidate(name) for name in BATCHES}
    streams = {policy: [] for policy in POLICIES}
    for shift, policy in product(range(len(MOTIF)), POLICIES):
        streams[policy].append(_stream(rows, shift, policy, threshold))
    return dict(candidates=rows, streams=streams)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
