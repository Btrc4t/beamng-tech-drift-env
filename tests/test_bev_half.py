"""Tests for the cut BEV observation (wrappers.BEVCropWrapper).

Game-free: the wrapper only cuts the image the policy reads, so a stand-in env
with a known grid is enough to check which rows and columns survive, that the
space the wrapper reports matches what it hands out, and that the cut leaves SB3's
CNN seeing an image. The env itself still renders the whole BEV, so nothing here
depends on the LiDAR.
"""
import gymnasium as gym
import numpy as np

from beamng_tech_env.core.constants import (
    BEV_HALF,
    BEV_N,
    BEV_QUARTER,
    BEV_ROAD_LEVEL,
    BEV_SIDE_CUT,
    N_REAR_BEAMS,
)
from beamng_tech_env.envs.base import make_observation_space
from beamng_tech_env.wrappers import (
    BeamsWrapper,
    BEVCropWrapper,
    HalfBEVWrapper,
    QuarterBEVWrapper,
    bev_crop_space,
    bev_half_space,
    crop_bev,
)


class _GridEnv(gym.Env):
    """A do-nothing env whose BEV marks every cell with its own row or column
    index, so the kept part of the grid is readable straight off the numbers."""

    def __init__(self, mark="row"):
        self.mark = mark
        self.observation_space = make_observation_space()
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

    def _bev(self):
        if self.mark == "row":
            return np.tile(np.arange(BEV_N, dtype=np.uint8)[:, None], (1, BEV_N))
        return np.tile(np.arange(BEV_N, dtype=np.uint8)[None, :], (BEV_N, 1))

    def reset(self, seed=None, options=None):
        obs = {key: space.sample() for key, space in self.observation_space.spaces.items()}
        obs["bev"] = self._bev()[None]
        return obs, {}

    def step(self, action):
        obs, _ = self.reset()
        return obs, 0.0, False, False, {}


def test_half_space_cuts_only_the_image():
    base = make_observation_space()
    half = bev_half_space(base)

    assert half.spaces["bev"].shape == (1, BEV_HALF, BEV_N)
    assert half.spaces["bev"].dtype == np.uint8
    # the cut drops image rows behind the car, so it gains the rear arc of the
    # beams to make up for them
    assert set(half.spaces) == set(base.spaces) | {"rear_beams"}
    assert half.spaces["rear_beams"].shape == (N_REAR_BEAMS,)
    for key, space in base.spaces.items():
        if key != "bev":
            assert half.spaces[key] == space
    # asking for no cut gives the space back untouched
    assert bev_half_space(base, half=False) is base
    assert bev_crop_space(base, "full") is base


def test_quarter_space_cuts_the_rows_and_both_sides():
    quarter = bev_crop_space(make_observation_space(), "quarter")

    assert quarter.spaces["bev"].shape == (1, BEV_HALF, BEV_QUARTER)
    assert BEV_QUARTER == BEV_N - 2 * BEV_SIDE_CUT
    assert quarter.spaces["bev"].low.min() == 0 and quarter.spaces["bev"].high.max() == 255


def test_no_image_channel_is_left_alone():
    space = gym.spaces.Dict({"beams": gym.spaces.Box(0.0, 1.0, shape=(20,),
                                                    dtype=np.float32)})
    assert bev_half_space(space) is space
    assert bev_crop_space(space, "quarter") is space


def test_wrapper_keeps_the_top_half():
    env = HalfBEVWrapper(_GridEnv())
    obs, _ = env.reset()

    assert obs["bev"].shape == (1, BEV_HALF, BEV_N)
    np.testing.assert_array_equal(obs["bev"][0], np.arange(BEV_HALF)[:, None]
                                  * np.ones(BEV_N, dtype=np.uint8))
    # the row the car sits on (the horizon row) is the last one of the half grid
    assert obs["bev"][0, BEV_HALF - 1, 0] == BEV_N // 2 - 1
    assert env.observation_space.spaces["bev"].contains(obs["bev"])
    # still a uint8 0..255 image, which is what SB3 runs its CNN over
    image = env.observation_space.spaces["bev"]
    assert image.dtype == np.uint8
    assert np.all(image.low == 0) and np.all(image.high == 255)


def test_quarter_wrapper_keeps_the_top_centre_square():
    rows = QuarterBEVWrapper(_GridEnv())
    cols = QuarterBEVWrapper(_GridEnv(mark="col"))
    row_obs, _ = rows.reset()
    col_obs, _ = cols.reset()

    assert row_obs["bev"].shape == (1, BEV_HALF, BEV_QUARTER)
    # the kept rows are the forward half, in order
    np.testing.assert_array_equal(row_obs["bev"][0], np.arange(BEV_HALF)[:, None]
                                  * np.ones(BEV_QUARTER, dtype=np.uint8))
    # the kept columns are the middle ones: the sides behind BEV_SIDE_CUT are gone
    np.testing.assert_array_equal(col_obs["bev"][0],
                                  np.tile(np.arange(BEV_SIDE_CUT, BEV_N - BEV_SIDE_CUT),
                                         (BEV_HALF, 1)))
    assert rows.observation_space.spaces["bev"].contains(row_obs["bev"])
    assert rows.crop == "quarter"


def test_cropping_a_grid_of_any_size_cuts_it_the_same_way():
    grid = np.arange(8 * 8, dtype=np.uint8).reshape(1, 8, 8)
    np.testing.assert_array_equal(crop_bev(grid, "full"), grid)
    assert crop_bev(grid, "half").shape == (1, 4, 8)
    assert crop_bev(grid, "quarter").shape == (1, 4, 4)
    np.testing.assert_array_equal(crop_bev(grid, "quarter")[0], grid[0][:4, 2:6])
    # stacked frames of a grid are cut the same way
    assert crop_bev(np.stack([grid, grid]), "quarter").shape == (2, 1, 4, 4)


def test_wrapper_space_matches_the_observation():
    env = HalfBEVWrapper(_GridEnv())
    obs, _ = env.reset()
    for key, value in obs.items():
        assert env.observation_space.spaces[key].contains(value), key


def test_beams_are_cut_nothing_since_they_come_from_the_full_grid():
    # a beams observation has no image to cut: the wrapper passes it through and
    # the beams still sweep the whole circle, computed on the env's full BEV
    for crop in ("half", "quarter"):
        env = BEVCropWrapper(BeamsWrapper(_GridEnv()), crop)
        obs, _ = env.reset()

        assert "bev" not in obs
        assert obs["beams"].shape == (20,)
        assert "rear_beams" not in obs
        assert env.observation_space == BeamsWrapper(_GridEnv()).observation_space


def test_a_cut_observation_keeps_the_beams_pointing_behind_the_car():
    """The rows a cut drops are the ones behind the car, so the rear arc of the
    beams is carried as a channel of its own, measured on the grid the env made."""
    for wrapper in (HalfBEVWrapper, QuarterBEVWrapper):
        env = wrapper(_GridEnv())
        obs, _ = env.reset()

        assert obs["rear_beams"].shape == (N_REAR_BEAMS,)
        assert env.observation_space.spaces["rear_beams"].contains(obs["rear_beams"])

    # nothing behind the car in an empty grid: every rear bearing reads full range
    class _FlatEnv(_GridEnv):
        def _bev(self):
            return np.full((BEV_N, BEV_N), BEV_ROAD_LEVEL, dtype=np.uint8)

    assert np.all(HalfBEVWrapper(_FlatEnv()).reset()[0]["rear_beams"] == 1.0)

    # a wall spanning everything behind the car is invisible to the cut image and
    # still on every rear beam of the cut observation
    class _WallBehindEnv(_FlatEnv):
        def _bev(self):
            grid = np.full((BEV_N, BEV_N), BEV_ROAD_LEVEL, dtype=np.uint8)
            grid[BEV_N // 2 + 2:, :] = 200
            return grid

    obs, _ = HalfBEVWrapper(_WallBehindEnv()).reset()
    assert obs["bev"].shape == (1, BEV_HALF, BEV_N)
    assert np.all(obs["rear_beams"] < 1.0)


def test_step_and_reset_agree_with_the_space():
    env = HalfBEVWrapper(_GridEnv())
    env.reset()
    obs, _reward, _done, _trunc, _info = env.step(np.zeros(3, dtype=np.float32))
    assert obs["bev"].shape == (1, BEV_HALF, BEV_N)

    env = QuarterBEVWrapper(_GridEnv())
    env.reset()
    obs, _reward, _done, _trunc, _info = env.step(np.zeros(3, dtype=np.float32))
    assert obs["bev"].shape == (1, BEV_HALF, BEV_QUARTER)
