"""The steering action: one [0, 1] axis per direction.

Steering is two values, left and right. The larger one is the one applied, at
its own value, so the wheel lands at max(left, right) * lock towards the side of
the winning axis; a pair with no winner leaves it centred. The whole range
(-lock .. +lock) is reachable continuously.
"""
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    DEFAULT_STEERING_WHEEL_LOCK,
    STEERING_AXES,
    steering_action_from_position,
    steering_position_from_action,
    wheel_position_deg,
)
from beamng_tech_env.envs.base import make_action_space

LOCK = DEFAULT_STEERING_WHEEL_LOCK
N_GEARS = 5


def test_decode_takes_the_larger_of_the_two_axes():
    assert STEERING_AXES == 2
    # the larger axis is applied at its own value
    assert steering_position_from_action([0.8, 0.3]) == pytest.approx(-0.8 * LOCK)
    # right wins the same way
    assert steering_position_from_action([0.3, 0.8]) == pytest.approx(0.8 * LOCK)
    # full lock either way
    assert steering_position_from_action([1.0, 0.0]) == pytest.approx(-LOCK)
    assert steering_position_from_action([0.0, 1.0]) == pytest.approx(LOCK)
    # with no winner the pair commands no steering, however strong it is
    assert steering_position_from_action([0.0, 0.0]) == 0.0
    assert steering_position_from_action([0.4, 0.4]) == 0.0
    assert steering_position_from_action([1.0, 1.0]) == 0.0


def test_values_past_the_bounds_are_clamped_to_the_lock():
    """SB3 clips sampled actions to the space bounds, but the decoder is
    defensive anyway: an axis bigger than 1 still means full lock."""
    assert steering_position_from_action([2.0, 0.4]) == pytest.approx(-LOCK)
    assert steering_position_from_action([0.0, 3.0]) == pytest.approx(LOCK)
    # a policy that saturates both axes has no winner, so it lands centred
    # instead of ratcheting to one side, and the axis that does survive the
    # clipping still commands the full lock
    raw = np.array([1.2, 1.1, 1.0, 0.1])
    clipped = np.clip(raw, 0.0, 1.0)
    assert steering_position_from_action(clipped[:2]) == 0.0
    assert steering_position_from_action(clipped[2:]) == pytest.approx(-LOCK)


def test_the_decode_is_symmetric():
    for left, right in [(0.9, 0.2), (1.0, 0.0), (0.35, 0.65), (0.0, 1.0)]:
        assert steering_position_from_action([left, right]) == pytest.approx(
            -steering_position_from_action([right, left]))


def test_a_tie_between_the_axes_commands_no_steering():
    """Like an ambiguous gear selection, an exact tie has no winner, which is
    what keeps SB3's clipping from ratcheting the wheel to one extreme."""
    for value in (0.0, 0.25, 0.5, 1.0):
        assert steering_position_from_action([value, value]) == 0.0


def test_encode_puts_the_angle_on_the_winning_axis():
    assert steering_action_from_position(0.0) == pytest.approx([0.0, 0.0])
    assert steering_action_from_position(-LOCK) == pytest.approx([1.0, 0.0])
    assert steering_action_from_position(LOCK) == pytest.approx([0.0, 1.0])
    assert steering_action_from_position(-LOCK / 2) == pytest.approx([0.5, 0.0])
    assert steering_action_from_position(LOCK / 2) == pytest.approx([0.0, 0.5])
    # angles past the lock clamp to full lock
    assert steering_action_from_position(1000.0) == pytest.approx([0.0, 1.0])
    assert steering_action_from_position(-1000.0) == pytest.approx([1.0, 0.0])


def test_encode_decode_roundtrip_over_the_whole_range():
    for deg in np.linspace(-LOCK, LOCK, 201):
        action = steering_action_from_position(float(deg))
        assert action.shape == (STEERING_AXES,)
        assert 0.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0
        assert steering_position_from_action(action) == pytest.approx(float(deg))


def test_recorded_actions_decode_the_way_they_used_to():
    """Everything written to a dataset raises at most one steering axis, and for
    such a pair the max is the difference, so episodes recorded under the old
    rule still mean the same wheel angle and need no regeneration.
    """
    for deg in np.linspace(-LOCK, LOCK, 101):
        left, right = steering_action_from_position(float(deg))
        recorded = np.array([left, right], dtype=np.float32)
        assert steering_position_from_action(recorded) == pytest.approx(
            LOCK * (right - left))
        assert max(left, right) == abs(right - left)


def test_the_game_reports_the_wheel_angle_negated():
    """The electrics sensor stores the wheel angle opposite to the steering
    input the game applies (hydros.lua: ``steering = -inputPosition * lock``),
    so it has to be flipped back into the steering action's convention."""
    assert wheel_position_deg(450.0) == -450.0      # wheel turned left
    assert wheel_position_deg(-450.0) == 450.0     # wheel turned right
    assert wheel_position_deg(0.0) == 0.0
    assert wheel_position_deg(None) == 0.0
    # the wheel the game reports at +lock is a wheel turned to the left
    assert steering_action_from_position(wheel_position_deg(450.0)) == pytest.approx([1.0, 0.0])
    assert steering_position_from_action(steering_action_from_position(wheel_position_deg(450.0))) == -450.0


def test_action_space_is_two_steering_axes_then_pedals_then_gears():
    space = make_action_space()
    assert space.shape == (STEERING_AXES + 2 + N_GEARS,)
    assert space.low[:STEERING_AXES] == pytest.approx([0.0] * STEERING_AXES)
    assert space.high[:STEERING_AXES] == pytest.approx([1.0] * STEERING_AXES)
    assert space.low[STEERING_AXES:STEERING_AXES + 2] == pytest.approx([0.0, 0.0])
    assert space.high[STEERING_AXES:STEERING_AXES + 2] == pytest.approx([1.0, 1.0])
    assert space.low[STEERING_AXES + 2:] == pytest.approx([0.0] * N_GEARS)
    assert space.high[STEERING_AXES + 2:] == pytest.approx([1.0] * N_GEARS)
