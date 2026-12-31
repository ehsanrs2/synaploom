"""Deterministic B01 development stream. Balanced binary cross entropy, unit SGD."""
import json
from math import exp, hypot, log1p
from statistics import mean

# Positive signed magnitudes encode regular labels; negative reverse them.
# Each incoming context has a fixed target. A transient batch contradicts it.
CYCLE = ((-.2, -.2), (-1., .3), (-1., -1.), (-.2, -.2), (-1., -1.), (-.2, -.2))
LOADING = (.9, .9, .9, .9, .9, .1, .9, .1)
ROUNDS = 2 * len(CYCLE)
SPEND = (0, 1, 2, 3)
POLICIES = ("scheduled", "overlap", "cosine", "persistent_cosine",
            "cached_first", "cached_min", "live_first", "live_min")


def gradient(weight, signed_input):
    return -2 * signed_input / (1 + exp(2 * signed_input * weight))


def incoming(context, step, shared, private):
    alpha = LOADING[context]
    weight = alpha * shared + (1 - alpha) * private
    batches = CYCLE[(context + step) % len(CYCLE)] if context < len(CYCLE) else (1., 1.)
    return tuple(gradient(weight, x) for x in batches)


def score(policy, context, pair, reference):
    alpha = LOADING[context]
    if policy == "scheduled":
        return 0.
    if policy == "overlap":
        return alpha
    if policy in ("cosine", "persistent_cosine"):
        sign = pair[0] if policy == "cosine" else min(pair)
        return (1 if sign > 0 else -1) * alpha / hypot(alpha, 1 - alpha)
    if policy in ("cached_first", "live_first", "cached_min", "live_min"):
        return -reference * alpha * (min(pair) if policy.endswith("_min") else pair[0])
    raise ValueError("unknown policy")


def select(policy, eligible, pairs, shared, cached):
    # eligible order implements the predeclared schedule and all tie breaks.
    def key(i):
        ref = None
        if policy.startswith("live"):
            ref = gradient(shared[i], .5)
        elif policy.startswith("cached"):
            ref = cached[i]
        return score(policy, i, pairs[i], ref)
    return max(eligible, key=key)


def audit(old, new, reverse):
    # Symmetric inputs ±1.25 and ±2. Joint ties go to the old head.
    diversion = mean(abs(new) * 1.25 + offset > abs(old) * 1.25 for offset in (-.5, .5))
    correct = float(new < 0 if reverse else new > 0)
    if old == 0 or new == 0:
        raise ValueError("unexpected tie within a binary head")
    return dict(old_within=float(old > 0), old_joint=(1 - diversion) * (old > 0),
                old_to_new=diversion, old_loss_delta=log1p(exp(-2.5 * old)) - log1p(exp(-2.5)),
                new_within=correct, new_joint=correct * (2 * abs(new) + 3 > 2 * abs(old)))


def stream(policy, shift):
    # Shared tracks the incoming path, including its copy after a split.
    # Frozen stores the previous value still served to each protected old head.
    n = len(LOADING)
    shared, private = [1.] * n, [1.] * n
    cached = [gradient(x, .5) for x in shared] if policy.startswith("cached") else None
    order = [(shift + i) % n for i in range(n)]
    frozen, choices, history = {}, [], []
    disagreements = false = missed = 0
    for step in range(ROUNDS):
        pairs = [incoming(i, step, shared[i], private[i]) for i in range(n)]
        selected = None
        eligible = [i for i in order if i not in frozen]
        if step in SPEND:
            selected = select(policy, eligible, pairs, shared, cached)
            choices.append(selected)
            frozen[selected] = shared[selected]
        # Offline diagnostics after selection. No audit value affects the next decision.
        if selected is not None and cached:
            live = policy.replace("cached", "live")
            disagreements += selected != select(live, eligible, pairs, shared, None)
        rows = []
        for i, alpha in enumerate(LOADING):
            update = mean(pairs[i])
            before = shared[i]
            shared[i] -= alpha * update
            private[i] -= (1 - alpha) * update
            harm = before > 0 and shared[i] < 0
            false += i == selected and not harm
            missed += i in eligible and i != selected and harm
            new = alpha * shared[i] + (1 - alpha) * private[i]
            rows.append(audit(frozen.get(i, shared[i]), new, i < len(CYCLE)))
        history.append(dict(active=2*n + len(frozen),
                            **{k: mean(row[k] for row in rows) for k in rows[0]}))
    return dict(choices=choices, immediate_false=false, missed=missed, history=history,
                live_disagreements=disagreements if cached else None)


def run():
    return {policy: [stream(policy, shift) for shift in range(len(LOADING))]
            for policy in POLICIES}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
