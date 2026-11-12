"""Tests for the route observation channels (wrappers.RouteObsWrapper).

Game-free: the rig's route queries are stubbed, so the normalization
(next / 50 m, attack angle and turn windows / 180 deg, NaN -> 0) and the
wrapper's pass-through / neutral behaviour are checked directly.
"""
import gymnasium as gym
import numpy as np

from beamng_tech_env.core.constants import BEV_N
from beamng_tech_env.wrappers import (
    RouteObsWrapper,
    neutral_route_obs,
    route_obs,
    route_obs_space,
)


class _FakeRig:
    """Stands in for VehicleRig: the three route queries return canned
    values (see the rig's docstrings for their raw units: metres, degrees)."""

    def __init__(self, delta, angle, windows):
        self._delta = delta
        self._angle = angle
        self._windows = windows

    def next_waypoint_delta(self, normalize=True):
        return self._delta

    def route_attack_angle(self):
        return self._angle

    def route_turn_windows(self, normalize=True):
        return self._windows


class _FakeEnv(gym.Env):
    """A Dict-obs env (a road-level BEV + one scalar) with an optional rig."""

    def __init__(self, rig=None):
        self.observation_space = gym.spaces.Dict({
            "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
        })
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.rig = rig
        self._obs = {"rpm": np.array([0.5], np.float32),
                     "bev": np.full((1, BEV_N, BEV_N), 128, np.uint8)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self._obs, {}

    def step(self, action):
        return self._obs, 0.0, True, False, {}


def test_route_obs_space_layout():
    space = route_obs_space(_FakeEnv().observation_space)
    assert set(space.spaces) == {"rpm", "bev", "next", "attack", "turns"}
    assert space.spaces["next"].shape == (3,)
    assert space.spaces["attack"].shape == (1,)
    assert space.spaces["turns"].shape == (3,)
    for key in ("next", "attack", "turns"):
        assert space.spaces[key].dtype == np.float32
        assert (space.spaces[key].low == -1.0).all()
        assert (space.spaces[key].high == 1.0).all()


def test_route_obs_normalization():
    rig = _FakeRig(delta=[25.0, -50.0, 10.0], angle=90.0,
                   windows=[45.0, -90.0, 180.0])
    obs = route_obs(rig)
    # the delta is divided by the 50 m constant; the angle and the turn
    # windows by 180 deg
    np.testing.assert_allclose(obs["next"], [0.5, -1.0, 0.2])
    np.testing.assert_allclose(obs["attack"], [0.5])
    np.testing.assert_allclose(obs["turns"], [0.25, -0.5, 1.0])
    for key in ("next", "attack", "turns"):
        assert obs[key].dtype == np.float32


def test_route_obs_clips_and_nan_to_zero():
    rig = _FakeRig(delta=[200.0, -200.0, 0.0], angle=float("nan"),
                   windows=[0.0, 0.0, 0.0])
    obs = route_obs(rig)
    np.testing.assert_allclose(obs["next"], [1.0, -1.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [0.0])
    # no route: the rig's neutral values (NaN delta/angle, zero windows)
    rig = _FakeRig(delta=[float("nan")] * 3, angle=float("nan"),
                   windows=[0.0, 0.0, 0.0])
    obs = route_obs(rig)
    np.testing.assert_allclose(obs["next"], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [0.0])
    np.testing.assert_allclose(obs["turns"], [0.0, 0.0, 0.0])


def test_neutral_route_obs():
    obs = neutral_route_obs()
    assert set(obs) == {"next", "attack", "turns"}
    for key in ("next", "attack", "turns"):
        assert obs[key].dtype == np.float32
        assert (obs[key] == 0.0).all()


def test_wrapper_adds_route_obs():
    env = RouteObsWrapper(_FakeEnv(rig=_FakeRig(
        [5.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0])))
    obs, info = env.reset()
    assert set(obs) == {"rpm", "bev", "next", "attack", "turns"}
    np.testing.assert_allclose(obs["next"], [0.1, 0.0, 0.0])
    # the obs still satisfies the wrapped space
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert set(obs) == {"rpm", "bev", "next", "attack", "turns"}
    assert terminated


def test_wrapper_passes_through_existing():
    # the remote client: the game's host already computed the channels
    env = RouteObsWrapper(_FakeEnv())
    env.env._obs = dict(env.env._obs,
                        next=np.array([0.5, 0.0, 0.0], np.float32),
                        attack=np.array([0.25], np.float32),
                        turns=np.array([0.0, 0.5, 0.0], np.float32))
    obs, info = env.reset()
    np.testing.assert_allclose(obs["next"], [0.5, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [0.25])
    np.testing.assert_allclose(obs["turns"], [0.0, 0.5, 0.0])


def test_wrapper_neutral_without_rig():
    env = RouteObsWrapper(_FakeEnv())
    obs, info = env.reset()
    np.testing.assert_allclose(obs["next"], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [0.0])
    np.testing.assert_allclose(obs["turns"], [0.0, 0.0, 0.0])


def test_wrapper_unwraps_to_find_rig():
    # gym.make wraps the env (OrderEnforcing), which does not proxy
    # attributes: the wrapper must unwrap to reach the live env's rig, or the
    # channels silently fall back to neutral (the recorded-data bug)
    from gymnasium.wrappers import OrderEnforcing
    inner = _FakeEnv(rig=_FakeRig([5.0, 0.0, 0.0], 90.0, [45.0, 0.0, 0.0]))
    env = RouteObsWrapper(OrderEnforcing(inner))
    obs, info = env.reset()
    np.testing.assert_allclose(obs["next"], [0.1, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [0.5])
    np.testing.assert_allclose(obs["turns"], [0.25, 0.0, 0.0])


def test_wrapper_combined_with_beams():
    # the legacy beams observation and the route channels compose: the
    # beams swap the BEV, the route channels pass through
    from beamng_tech_env.wrappers import BeamsWrapper
    inner = _FakeEnv(rig=_FakeRig([10.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0]))
    env = BeamsWrapper(RouteObsWrapper(inner))
    obs, info = env.reset()
    assert set(obs) == {"rpm", "beams", "next", "attack", "turns"}
    assert "bev" not in obs
    np.testing.assert_allclose(obs["next"], [0.2, 0.0, 0.0])
    assert env.observation_space.contains(obs)
