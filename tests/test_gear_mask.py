"""Pure-math tests for the airspeed-based gear mask.

These tests do not launch BeamNG.drive; they only exercise ``gear_mask`` and
its interaction with ``action_to_gear``.
"""
import numpy as np

from beamng_tech_env.core.constants import (
    ALLOWED_GEARS,
    GEAR1_MAX_AIRSPEED_KPH,
    GEAR3_MIN_AIRSPEED_KPH,
    GEAR4_MIN_AIRSPEED_KPH,
    REVERSE_MASK_AIRSPEED_KPH,
    action_to_gear,
    gear_mask,
    gear_to_action,
)


def _allowed_gears(mask):
    """The absolute gears the mask leaves selectable."""
    return [g for g, m in zip(ALLOWED_GEARS, mask) if m]


def test_at_rest_reverse_and_1_to_2_allowed():
    # at or below REVERSE_MASK_AIRSPEED_KPH reverse is allowed, but 3rd and
    # 4th are masked (the car can't reach them at rest)
    assert _allowed_gears(gear_mask(0.0)) == [-1, 1, 2]


def test_at_reverse_threshold_reverse_still_allowed():
    # reverse is masked only *above* the threshold, so exactly at it it is
    # still selectable; 3rd/4th are masked below their thresholds
    mask = gear_mask(REVERSE_MASK_AIRSPEED_KPH)
    assert _allowed_gears(mask) == [-1, 1, 2]


def test_low_speed_selects_1_to_2():
    # above the reverse threshold but below the 3rd-gear threshold: only
    # 1st-2nd
    mask = gear_mask((REVERSE_MASK_AIRSPEED_KPH
                      + GEAR3_MIN_AIRSPEED_KPH) / 2.0)
    assert _allowed_gears(mask) == [1, 2]


def test_at_3rd_threshold_3rd_becomes_allowed():
    # 3rd is masked only *below* the threshold, so exactly at it it is
    # selectable; reverse and 4th are still masked
    mask = gear_mask(GEAR3_MIN_AIRSPEED_KPH)
    assert _allowed_gears(mask) == [1, 2, 3]


def test_mid_speed_selects_1_to_3():
    # above the 3rd-gear threshold but below the 4th-gear threshold: 1st-3rd
    mask = gear_mask((GEAR3_MIN_AIRSPEED_KPH
                      + GEAR4_MIN_AIRSPEED_KPH) / 2.0)
    assert _allowed_gears(mask) == [1, 2, 3]


def test_at_4th_threshold_4th_becomes_allowed():
    # 4th is masked only *below* the threshold, so exactly at it it is
    # selectable; 1st is masked only *above* GEAR1_MAX_AIRSPEED_KPH, so at
    # exactly the 4th threshold (== the 1st max) it is still selectable
    mask = gear_mask(GEAR4_MIN_AIRSPEED_KPH)
    assert _allowed_gears(mask) == [1, 2, 3, 4]


def test_high_speed_selects_2_to_4():
    # above GEAR1_MAX_AIRSPEED_KPH 1st is masked (too low a gear at speed),
    # leaving 2nd-4th
    mask = gear_mask(GEAR1_MAX_AIRSPEED_KPH + 10.0)
    assert _allowed_gears(mask) == [2, 3, 4]


def test_mask_shape_and_dtype():
    mask = gear_mask(20.0)
    assert mask.shape == (len(ALLOWED_GEARS),)
    assert mask.dtype == bool


def test_masked_reverse_falls_back_to_neutral():
    # the agent asks for reverse while it is masked: the masked vector is all
    # zeros, so the gear decodes to neutral
    vec = gear_to_action(-1) * gear_mask(20.0)
    assert action_to_gear(vec) == 0


def test_masked_1st_falls_back_to_neutral():
    vec = gear_to_action(1) * gear_mask(60.0)
    assert action_to_gear(vec) == 0


def test_masked_3rd_falls_back_to_neutral():
    vec = gear_to_action(3) * gear_mask(10.0)
    assert action_to_gear(vec) == 0


def test_masked_4th_falls_back_to_neutral():
    vec = gear_to_action(4) * gear_mask(20.0)
    assert action_to_gear(vec) == 0


def test_unmasked_gear_passes_through():
    # a gear the mask leaves allowed is selected unchanged
    for airspeed in (0.0, 10.0, 20.0, 60.0):
        for gear in _allowed_gears(gear_mask(airspeed)):
            vec = gear_to_action(gear) * gear_mask(airspeed)
            assert action_to_gear(vec) == gear


def test_a_tie_selects_neutral():
    # SB3 clips continuous actions to the action bounds, so a saturated policy
    # ties several gears at 1.0; the first index would then always mean reverse
    assert action_to_gear(np.ones(len(ALLOWED_GEARS))) == 0
    tied = np.zeros(len(ALLOWED_GEARS), dtype=np.float32)
    tied[0] = tied[1] = 1.0
    assert action_to_gear(tied) == 0
    tied[2] = 1.5
    assert action_to_gear(tied) == 2


def test_mask_zeros_the_masked_slots():
    # multiplying a full gear vector by the mask zeroes exactly the masked
    # slots (at 20 kph: reverse and 4th are masked; 1st and 3rd are allowed)
    vec = np.ones(len(ALLOWED_GEARS), dtype=np.float32)
    masked = vec * gear_mask(20.0)
    assert masked.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]
