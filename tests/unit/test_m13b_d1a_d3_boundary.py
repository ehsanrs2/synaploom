"""Independent D1-A count-grid examples. No sampling or protected outcomes."""
from fractions import Fraction

import pytest

from synaploom.research.m13b_d1a_runner_control_cpu import (
    KIND, exact_endpoints, fixed_stake,
)


def test_endpoint_windows_and_sign():
    # Perfect performance outside the windows must contribute nothing.
    progressive = {
        "kind": KIND, "slot_id": "generated",
        "stage_correct": [[1000] * i for i in range(1, 10)] + [[1] + [0] * 9],
        "epoch_correct": [[1000] * 20 for _ in range(8)]
        + [[2] + [0] * 19, [0] * 18 + [3, 0]],
        "epoch_steps": list(range(40, 8001, 40)),
    }
    final, late = exact_endpoints(progressive)
    assert (final, late) == (Fraction(1, 10000), Fraction(5, 40000))
    fixed = Fraction(1, 100)
    assert fixed_stake([fixed - final] * 360)["reject_positive_null"]
    assert not fixed_stake([final - fixed] * 360)["reject_positive_null"]


@pytest.mark.parametrize("denominator", [10000, 40000])
@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_exact_threshold_and_one_count_neighbors(denominator, shift):
    # Four doublings and a factor 5/4 give exactly 20. A one-count
    # improvement still has a reported lower bound of zero on this grid.
    deltas = [Fraction(1)] * 4 + [Fraction(1, 4) + Fraction(shift, denominator)]
    deltas += [Fraction(0)] * 355
    result = fixed_stake(deltas)
    assert Fraction(result["exact_e_value"]) == 20 + Fraction(16 * shift, denominator)
    assert result["reject_positive_null"] is (shift >= 0)
    assert result["marginal_lower_95_grid_floor_millionths"] == min(shift, 0)


@pytest.mark.parametrize("count,total,floor", [
    (-10000, 10000, -1000000), (0, 10000, -8287), (50, 10000, -3329),
    (83, 10000, -56), (84, 10000, 43), (100, 10000, 1630),
    (334, 40000, -7), (335, 40000, 18), (10000, 10000, 983426),
])
def test_constant_delta_grid(count, total, floor):
    result = fixed_stake([Fraction(count, total)] * 360)
    assert result["marginal_lower_95_grid_floor_millionths"] == floor
    assert result["reject_positive_null"] is ((total + count)**360 >= 20 * total**360)


def test_one_total_loss_overrides_359_maximal_gains():
    result = fixed_stake([Fraction(1)] * 359 + [Fraction(-1)])
    assert Fraction(result["mean_difference"]) > 0
    assert result["exact_e_value"] == "0"
    assert result["marginal_lower_95_grid_floor_millionths"] == -1_000_000
    assert not result["reject_positive_null"]


@pytest.mark.parametrize("count,total", [(84, 10000), (335, 40000)])
def test_exact_null_size_on_approved_grid_with_rare_total_loss(count, total):
    # Under this iid null any low draw kills the product. If low draws
    # instead time out, all completed registries reject. Never retry.
    high, low = Fraction(count, total), Fraction(-1)
    p = 1 / (1 + high)
    assert p * high + (1 - p) * low == 0
    assert fixed_stake([high] * 360)["reject_positive_null"]
    assert not fixed_stake([high] * 359 + [low])["reject_positive_null"]
    assert Fraction(49, 1000) < p**360 <= Fraction(1, 20)
