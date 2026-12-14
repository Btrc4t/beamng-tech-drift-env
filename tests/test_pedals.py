"""The pedals: the gear channel is the throttle.

There is no throttle pedal in the action space. Each gear slot's [0, 1] value is
a gear request; from GEAR_ENGAGE up to 1.0 that value is also the throttle, spread
over the whole pedal range, so GEAR_ENGAGE itself is no throttle and 1.0 is full.
Below GEAR_ENGAGE the gear can still be requested, but its throttle is shut,
leaving room for the brake or parking brake to take over. These tests cover how
the channels resolve into the pedals the env sends to the game, and how a
recorded gear round-trips through the encoding. No game needed.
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
    gear_value_to_throttle,
    pedals_from_action,
    throttle_to_gear_value,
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


def test_the_gear_band_stretches_to_the_full_throttle_range():
    action = _action(0.0, 0.0, [0.0, 0.0, 0.8, 0.0, 0.0])  # 2nd gear pushed to 80%
    throttle, brake, pb = pedals_from_action(action)
    assert (throttle, brake, pb) == pytest.approx((0.75, 0.0, 0.0))
    assert action_to_gear(action[STEERING_AXES + 2:]) == 2


def test_a_fully_pushed_gear_is_full_throttle():
    assert pedals_from_action(_action(0.0, 0.0, [0.0, 1.0, 0.0, 0.0, 0.0])) == pytest.approx((1.0, 0.0, 0.0))


def test_the_max_gear_is_the_throttle_when_it_engages():
    gears = [0.0, 0.0, 0.0, 0.5, 0.0]  # 3rd gear at 50%, so a quarter throttle
    assert action_to_gear(gears) == 3
    assert pedals_from_action(_action(0.0, 0.0, gears)) == pytest.approx((0.375, 0.0, 0.0))


def test_a_unique_gear_below_the_engage_threshold_engages_without_throttle():
    gears = _zero_gears()
    gears[2] = GEAR_ENGAGE - 0.1
    assert action_to_gear(gears) == 2
    assert pedals_from_action(_action(0.0, 0.0, gears)) == pytest.approx((0.0, 0.0, 0.0))


def test_a_stronger_brake_shuts_the_throttle():
    gears = [0.0, 0.6, 0.0, 0.0, 0.0]  # 1st gear at 80%, so a half throttle
    assert pedals_from_action(_action(0.7, 0.0, gears)) == pytest.approx((0.0, 0.7, 0.0))
    # a brake as strong as the throttle keeps the throttle shut
    assert pedals_from_action(_action(0.6, 0.0, gears)) == pytest.approx((0.0, 0.6, 0.0))
    # a stronger throttle gets through and releases the brake
    assert pedals_from_action(_action(0.3, 0.0, gears)) == pytest.approx((0.5, 0.0, 0.0))


def test_the_parking_brake_beats_a_weak_throttle():
    weak = [0.0, 0.0, 0.0, GEAR_ENGAGE + 0.1, 0.0]  # 3rd gear: an eighth throttle
    assert action_to_gear(weak) == 3
    assert pedals_from_action(_action(0.0, 0.9, weak)) == pytest.approx((0.0, 0.0, 0.9))
    # an equal-or-stronger throttle releases the parking brake
    assert pedals_from_action(
        _action(0.0, 0.9, [0.0, 0.0, 0.0, 1.0, 0.0])
    ) == pytest.approx((1.0, 0.0, 0.0))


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
        _action(-1.0, 2.0, [0.0, 3.0, 0.0, 0.0, 0.0])
    ) == pytest.approx((1.0, 0.0, 0.0))


def test_steering_values_do_not_leak_into_the_pedals():
    action = _action(0.0, 0.0, [0.0] * len(ALLOWED_GEARS), steering=(1.0, 0.0))
    assert pedals_from_action(action) == (0.0, 0.0, 0.0)


def test_gear_to_action_carries_the_throttle():
    vec = gear_to_action(3, 0.75)  # 0.75 throttle lands on 0.8 of the gear channel
    assert vec.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.8, 0.0])
    assert action_to_gear(vec) == 3
    assert pedals_from_action(_action(0.0, 0.0, vec))[0] == pytest.approx(0.75)


@pytest.mark.parametrize("throttle", [0.0, 0.05, 0.2, 0.5, 0.9, 1.0])
def test_every_throttle_round_trips_through_the_gear_band(throttle):
    """The whole pedal range is expressible, so a throttle read back from the
    game (the built-in AI's, for instance) survives encoding into an action."""
    value = throttle_to_gear_value(throttle)
    assert value <= 1.0
    assert gear_value_to_throttle(value) == pytest.approx(throttle)
    vec = gear_to_action(2, throttle)
    assert action_to_gear(vec) == 2
    assert pedals_from_action(_action(0.0, 0.0, vec))[0] == pytest.approx(throttle)


def test_a_no_throttle_gear_is_not_neutral():
    vec = gear_to_action(2, 0.0)
    assert vec.tolist() == pytest.approx([0.0, 0.0, GEAR_ENGAGE, 0.0, 0.0])
    assert vec[2] == pytest.approx(GEAR_ENGAGE)
    assert action_to_gear(vec) == 2
    assert pedals_from_action(_action(0.0, 0.0, vec)) == pytest.approx((0.0, 0.0, 0.0))


def test_neutral_is_all_zeros():
    assert gear_to_action(0, 1.0).tolist() == [0.0] * len(ALLOWED_GEARS)
    assert action_to_gear([GEAR_MIN * 0.5] * len(ALLOWED_GEARS)) == 0


def test_a_tied_gear_request_drives_nothing():
    """A saturated policy ties every gear at 1.0, and a tie selects no gear, so
    the throttle that rides on the gear channel is shut as well: the engine can
    not be revved with the gearbox in neutral."""
    saturated = _action(0.0, 0.0, [1.0] * len(ALLOWED_GEARS))
    assert action_to_gear(saturated[STEERING_AXES + 2:]) == 0
    assert pedals_from_action(saturated) == pytest.approx((0.0, 0.0, 0.0))
    # a tie between two gears is just as unselected as a tie between all of them
    tied = _action(0.0, 0.0, [0.0, 1.0, 1.0, 0.0, 0.0])
    assert action_to_gear(tied[STEERING_AXES + 2:]) == 0
    assert pedals_from_action(tied) == pytest.approx((0.0, 0.0, 0.0))


@pytest.mark.parametrize("brake,parkingbrake", [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)])
def test_a_tie_does_not_slip_a_throttle_past_the_pedals(brake, parkingbrake):
    # the parking brake and the brake are still read from their own channels; a
    # tied gear only means no drive, it does not silence the other pedals
    action = _action(brake, parkingbrake, [1.0] * len(ALLOWED_GEARS))
    throttle, applied_brake, applied_pb = pedals_from_action(action)
    assert throttle == 0.0
    assert (applied_brake, applied_pb) == pytest.approx((brake, parkingbrake))


@pytest.mark.parametrize("brake,parkingbrake", [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)])
def test_no_selected_gear_never_means_throttle(brake, parkingbrake):
    """Whatever the pedals ask for, a gear-less action cannot deliver throttle."""
    for gears in ([0.0] * len(ALLOWED_GEARS), [1.0] * len(ALLOWED_GEARS),
                  [GEAR_MIN * 0.5] * len(ALLOWED_GEARS)):
        action = _action(brake, parkingbrake, gears)
        assert action_to_gear(action[STEERING_AXES + 2:]) == 0
        assert pedals_from_action(action)[0] == 0.0


def test_the_engage_threshold_is_two_tenths():
    below = _zero_gears()
    below[1] = GEAR_ENGAGE - 0.01
    at = _zero_gears()
    at[1] = GEAR_ENGAGE
    assert action_to_gear(below) == 1
    assert action_to_gear(at) == 1
    assert pedals_from_action(_action(0.0, 0.0, below)) == pytest.approx((0.0, 0.0, 0.0))
    # the bottom of the engaged band is no throttle; the top of it is full
    assert pedals_from_action(_action(0.0, 0.0, at)) == pytest.approx((0.0, 0.0, 0.0))
    assert gear_value_to_throttle(GEAR_ENGAGE + 0.4) == pytest.approx(0.5)
