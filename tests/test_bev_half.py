"""Tests for the forward-half BEV observation (wrappers.HalfBEVWrapper).

Game-free: the wrapper only cuts the image the policy reads, so a stand-in env
with a known grid is enough to check which rows survive, that the space the
wrapper reports matches what it hands out, and that the cut leaves SB3's CNN
seeing an image. The env itself still renders the whole BEV, so nothing here
depends on the LiDAR.
"""
import gymnasium as gym
import numpy as np

from beamng_tech_env.core.constants import BEV_HALF, BEV_N
from beamng_tech_env.envs.base import make_observation_space
from beamng_tech_env.wrappers import BeamsWrapper, HalfBEVWrapper, bev_half_space


class _GridEnv(gym.Env):
    """A do-nothing env whose BEV marks every row with its own index, so the
    kept half is readable straight off the numbers."""

    def __init__(self):
        self.observation_space = make_observation_space()
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

    def _bev(self):
        return np.tile(np.arange(BEV_N, dtype=np.uint8)[:, None], (1, BEV_N))[None]

    def reset(self, seed=None, options=None):
        obs = {key: space.sample() for key, space in self.observation_space.spaces.items()}
        obs["bev"] = self._bev()
        return obs, {}

    def step(self, action):
        obs, _ = self.reset()
        return obs, 0.0, False, False, {}


def test_half_space_cuts_only_the_image():
    base = make_observation_space()
    half = bev_half_space(base)

    assert half.spaces["bev"].shape == (1, BEV_HALF, BEV_N)
    assert half.spaces["bev"].dtype == np.uint8
    assert set(half.spaces) == set(base.spaces)
    for key, space in base.spaces.items():
        if key != "bev":
            assert half.spaces[key] == space
    # asking for no cut gives the space back untouched
    assert bev_half_space(base, half=False) is base


def test_no_image_channel_is_left_alone():
    space = gym.spaces.Dict({"beams": gym.spaces.Box(0.0, 1.0, shape=(20,),
                                                    dtype=np.float32)})
    assert bev_half_space(space) is space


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


def test_wrapper_space_matches_the_observation():
    env = HalfBEVWrapper(_GridEnv())
    obs, _ = env.reset()
    for key, value in obs.items():
        assert env.observation_space.spaces[key].contains(value), key


def test_beams_are_cut_nothing_since_they_come_from_the_full_grid():
    # a beams observation has no image to cut: the wrapper passes it through and
    # the beams still sweep the whole circle, computed on the env's full BEV
    env = HalfBEVWrapper(BeamsWrapper(_GridEnv()))
    obs, _ = env.reset()

    assert "bev" not in obs
    assert obs["beams"].shape == (20,)
    assert env.observation_space == BeamsWrapper(_GridEnv()).observation_space


def test_step_and_reset_agree_with_the_space():
    env = HalfBEVWrapper(_GridEnv())
    env.reset()
    obs, _reward, _done, _trunc, _info = env.step(np.zeros(3, dtype=np.float32))
    assert obs["bev"].shape == (1, BEV_HALF, BEV_N)
