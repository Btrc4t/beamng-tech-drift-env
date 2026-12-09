"""The pedals: the gear channel is the throttle.

There is no throttle pedal in the action space. Each gear slot's [0, 1] value is
a gear request; at or above GEAR_ENGAGE it is also the throttle that gear is
driven with. Below that threshold the gear can still be requested, but its
throttle is shut, leaving room for the brake or parking brake to take over. These
tests cover how the channels resolve into the pedals the env sends to the game,
and how a recorded gear round-trips through the encoding. No game needed.
"""
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    ALLOWED_GEARS,
    GEAR_ENGAGE,
    GEAR_MIN,
    STEERING_AXES,
    action_to_gear,
    gear_to_action,
    pedals_from_action,
)


def _action(brake, parkingbrake, gears, steering=(0.0, 0.0)):
    """A full action vector: steering, brake, parking brake, gear values."""
    return np.concatenate([steering, [brake, parkingbrake], gears], dtype=np.float32)


def _zero_gears():
    return np.zeros(len(ALLOWED_GEARS), dtype=np.float32)


def test_action_space_has_no_throttle_pedal():
    from beamng_tech_env.envs.base import make_action_space

    space = make_action_space()
    assert space.shape == (STEERING_AXES + 2 + len(ALLOWED_GEARS),)
    assert space.low[STEERING_AXES:STEERING_AXES + 2] == pytest.approx([0.0, 0.0])
    assert space.high[STEERING_AXES:STEERING_AXES + 2] == pytest.approx([1.0, 1.0])


def test_the_gear_value_is_the_throttle():
    action = _action(0.0, 0.0, [0.0, 0.0, 0.8, 0.0, 0.0])  # 2nd gear at 80%
    throttle, brake, pb = pedals_from_action(action)
    assert (throttle, brake, pb) == pytest.approx((0.8, 0.0, 0.0))
    assert action_to_gear(action[STEERING_AXES + 2:]) == 2


def test_the_max_gear_is_the_throttle_when_it_engages():
    gears = [0.0, 0.0, 0.0, 0.5, 0.0]  # 3rd gear at 50%
    assert action_to_gear(gears) == 3
    assert pedals_from_action(_action(0.0, 0.0, gears)) == pytest.approx((0.5, 0.0, 0.0))


def test_a_unique_gear_below_the_engage_threshold_engages_without_throttle():
    gears = _zero_gears()
    gears[2] = GEAR_ENGAGE - 0.1
    assert action_to_gear(gears) == 2
    assert pedals_from_action(_action(0.0, 0.0, gears)) == pytest.approx((0.0, 0.0, 0.0))


def test_a_stronger_brake_shuts_the_throttle():
    gears = [0.0, 0.6, 0.0, 0.0, 0.0]
    assert pedals_from_action(_action(0.7, 0.0, gears)) == pytest.approx((0.0, 0.7, 0.0))
    # equal is not higher, so the brake wins and the throttle stays shut
    assert pedals_from_action(_action(0.6, 0.0, gears)) == pytest.approx((0.0, 0.6, 0.0))


def test_the_parking_brake_beats_a_weak_throttle():
    weak = [0.0, 0.0, 0.0, GEAR_ENGAGE + 0.1, 0.0]  # 3rd gear at 40%
    assert action_to_gear(weak) == 3
    assert pedals_from_action(_action(0.0, 0.9, weak)) == pytest.approx((0.0, 0.0, 0.9))
    # an equal-or-stronger throttle releases the parking brake
    assert pedals_from_action(
        _action(0.0, 0.9, [0.0, 0.0, 0.0, 0.9, 0.0])
    ) == pytest.approx((0.9, 0.0, 0.0))


def test_the_parking_brake_can_take_over_without_neutralising_the_gear():
    gears = _zero_gears()
    gears[1] = GEAR_ENGAGE - 0.1
    assert action_to_gear(gears) == 1
    assert pedals_from_action(_action(0.0, 0.1, gears)) == pytest.approx((0.0, 0.0, 0.1))


def test_nothing_asked_means_nothing_applied():
    assert pedals_from_action(_action(0.0, 0.0, [0.0] * len(ALLOWED_GEARS))) == (0.0, 0.0, 0.0)


def test_out_of_bounds_pedals_are_clamped():
    # SB3 clips sampled actions, but the decoder is defensive anyway
    assert pedals_from_action(
        _action(-1.0, 2.0, [3.0] * len(ALLOWED_GEARS))
    ) == pytest.approx((1.0, 0.0, 0.0))


def test_steering_values_do_not_leak_into_the_pedals():
    action = _action(0.0, 0.0, [0.0] * len(ALLOWED_GEARS), steering=(1.0, 0.0))
    assert pedals_from_action(action) == (0.0, 0.0, 0.0)


def test_gear_to_action_carries_the_throttle():
    vec = gear_to_action(3, 0.75)
    assert vec.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.75, 0.0])
    assert action_to_gear(vec) == 3
    assert pedals_from_action(_action(0.0, 0.0, vec))[0] == pytest.approx(0.75)


def test_a_no_throttle_gear_is_not_neutral():
    vec = gear_to_action(2, 0.0)
    assert vec.tolist() == pytest.approx([0.0, 0.0, GEAR_MIN, 0.0, 0.0])
    assert vec[2] < GEAR_ENGAGE
    assert action_to_gear(vec) == 2
    assert pedals_from_action(_action(0.0, 0.0, vec)) == pytest.approx((0.0, 0.0, 0.0))


def test_neutral_is_all_zeros():
    assert gear_to_action(0, 1.0).tolist() == [0.0] * len(ALLOWED_GEARS)
    assert action_to_gear([GEAR_MIN * 0.5] * len(ALLOWED_GEARS)) == 0


def test_the_engage_threshold_is_three_tenths():
    below = _zero_gears()
    below[1] = GEAR_ENGAGE - 0.01
    at = _zero_gears()
    at[1] = GEAR_ENGAGE
    assert action_to_gear(below) == 1
    assert action_to_gear(at) == 1
    assert pedals_from_action(_action(0.0, 0.0, below)) == pytest.approx((0.0, 0.0, 0.0))
    assert pedals_from_action(_action(0.0, 0.0, at)) == pytest.approx((GEAR_ENGAGE, 0.0, 0.0))
