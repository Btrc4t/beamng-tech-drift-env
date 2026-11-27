"""The pedals: the gear channel is the throttle.

There is no throttle pedal in the action space. Each gear slot's [0, 1] value
is both the gear request and the throttle that gear is driven with, and the
brake and parking brake are their own pedals. These tests cover how the three
channels resolve into the pedals the env sends to the game, and how a recorded
gear round-trips through the encoding. No game needed.
"""
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    ALLOWED_GEARS,
    STEERING_AXES,
    action_to_gear,
    gear_to_action,
    pedals_from_action,
)


def _action(brake, parkingbrake, gears, steering=(0.0, 0.0)):
    """A full action vector: steering, brake, parking brake, gear values."""
    return np.concatenate([steering, [brake, parkingbrake], gears], dtype=np.float32)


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


def test_a_stronger_brake_shuts_the_throttle():
    gears = [0.0, 0.6, 0.0, 0.0, 0.0]
    assert pedals_from_action(_action(0.7, 0.0, gears)) == pytest.approx((0.0, 0.7, 0.0))
    # equal is not higher, so the brake wins and the throttle stays shut
    assert pedals_from_action(_action(0.6, 0.0, gears)) == pytest.approx((0.0, 0.6, 0.0))


def test_the_parking_brake_beats_a_weak_throttle():
    weak = [0.0, 0.0, 0.0, 0.4, 0.0]   # 3rd gear at 40%
    assert pedals_from_action(_action(0.0, 0.9, weak)) == pytest.approx((0.0, 0.0, 0.9))
    # an equal-or-stronger throttle releases the parking brake
    assert pedals_from_action(_action(0.0, 0.9, [0.0, 0.0, 0.0, 0.9, 0.0])) == pytest.approx((0.9, 0.0, 0.0))


def test_nothing_asked_means_nothing_applied():
    assert pedals_from_action(_action(0.0, 0.0, [0.0] * len(ALLOWED_GEARS))) == (0.0, 0.0, 0.0)


def test_out_of_bounds_pedals_are_clamped():
    # SB3 clips sampled actions, but the decoder is defensive anyway
    assert pedals_from_action(_action(-1.0, 2.0, [3.0] * len(ALLOWED_GEARS))) == pytest.approx((1.0, 0.0, 0.0))


def test_steering_values_do_not_leak_into_the_pedals():
    action = _action(0.0, 0.0, [0.0] * len(ALLOWED_GEARS), steering=(1.0, 0.0))
    assert pedals_from_action(action) == (0.0, 0.0, 0.0)


def test_gear_to_action_carries_the_throttle():
    vec = gear_to_action(3, 0.75)
    assert vec.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.75, 0.0])
    assert action_to_gear(vec) == 3
    assert pedals_from_action(_action(0.0, 0.0, vec))[0] == pytest.approx(0.75)


def test_an_engaged_gear_keeps_at_least_half_throttle():
    # the action space can't hold a gear with the throttle shut, so a recorded
    # coasting gear comes back as the minimum throttle that keeps it engaged
    assert gear_to_action(2, 0.0).tolist() == pytest.approx([0.0, 0.0, 0.5, 0.0, 0.0])
    assert action_to_gear(gear_to_action(2, 0.0)) == 2


def test_neutral_is_all_zeros():
    assert gear_to_action(0, 1.0).tolist() == [0.0] * len(ALLOWED_GEARS)
    assert action_to_gear([0.4] * len(ALLOWED_GEARS)) == 0


def test_the_engage_threshold_is_exactly_half():
    below = np.zeros(len(ALLOWED_GEARS), dtype=np.float32)
    below[1] = 0.49
    at = np.zeros(len(ALLOWED_GEARS), dtype=np.float32)
    at[1] = 0.5
    assert action_to_gear(below) == 0
    assert action_to_gear(at) == 1
