"""Tests for the route observation channels (wrappers.RouteObsWrapper).

Game-free: the rig carries a real core.roads.Route and a canned pose, so the
channels come from the same route math the live env and the offline
regeneration use; the normalization (next / 50 m, attack angle and turn windows
/ 180 deg, NaN -> 0) and the wrapper's pass-through / neutral behaviour are
checked directly.
"""
import types

import gymnasium as gym
import numpy as np

from beamng_tech_env.core.constants import BEV_N
from beamng_tech_env.core.roads import Route
from beamng_tech_env.wrappers import (
    RouteObsWrapper,
    neutral_route_obs,
    route_channels,
    route_obs,
    route_obs_space,
)


def _straight_route():
    """A route running along +x with a gate every 10 m (30 gates, 300 m)."""
    pts = np.array([[x, 0.0, 0.0] for x in range(0, 301, 10)])
    return Route.from_geometry(None, pts)


def _sparse_route():
    """The same 300 m straight route with only three gates, 100 m apart, so the
    delta to the next one is past the NEXT_DELTA_MAX clip."""
    pts = np.array([[x, 0.0, 0.0] for x in range(0, 301, 10)])
    return Route.from_geometry(None, pts,
                               [[100.0, 0.0, 0.0], [200.0, 0.0, 0.0],
                                [300.0, 0.0, 0.0]],
                               [100.0, 200.0, 300.0])


def _curve_route():
    """A route that turns left 30 deg at every gate, so the three turn windows
    have known sums (60, 90 and 30 deg)."""
    pts = [(0.0, 0.0, 0.0)]
    for deg in range(0, 180, 30):
        th = np.radians(deg)
        pts.append((pts[-1][0] + 10 * np.cos(th), pts[-1][1] + 10 * np.sin(th),
                    0.0))
    pts = np.array(pts)
    return Route.from_geometry(None, pts, pts, 10.0 * np.arange(len(pts)))


def _assert_neutral(obs):
    """The channels an env with no route reads: all zeros."""
    for key in ("next", "attack", "turns"):
        np.testing.assert_allclose(obs[key], neutral_route_obs()[key])


class _FakeRig:
    """Stands in for VehicleRig: a real route and a canned vehicle state (see
    the rig's route queries for the raw units: metres, degrees)."""

    def __init__(self, route, pos, fwd):
        self._route = route
        self.vehicle = types.SimpleNamespace(state={"pos": pos, "dir": fwd})

    @property
    def route(self):
        return self._route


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


def test_route_channels_scaling():
    # the gate 10 m ahead of a car heading +x: 10 / 50 = 0.2; the car heading
    # 30 deg left of the route: 30 / 180; the turn windows (60, 90, 30 deg)
    obs = route_channels(_curve_route(), [0.0, 0.0, 0.0],
                        [np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0])
    np.testing.assert_allclose(obs["next"], [0.2, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [1.0 / 6.0])
    np.testing.assert_allclose(obs["turns"], [1.0 / 3.0, 0.5, 1.0 / 6.0])
    for key in ("next", "attack", "turns"):
        assert obs[key].dtype == np.float32


def test_route_channels_clips_and_reads_nan_as_zero():
    # a gate 100 m away is beyond the 50 m normalization: clipped to 1
    obs = route_channels(_sparse_route(), [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(obs["next"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [0.0])
    # at the route end there is no gate ahead: the delta is NaN and reads 0
    obs = route_channels(_straight_route(), [300.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(obs["next"], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(obs["turns"], [0.0, 0.0, 0.0])
    # no route at all: the neutral channels
    _assert_neutral(route_channels(None, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))


def test_route_obs_uses_the_rigs_route_and_pose():
    rig = _FakeRig(_straight_route(), [5.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    obs = route_obs(rig)
    np.testing.assert_allclose(obs["next"], [0.1, 0.0, 0.0])
    # facing 90 deg left of the route: half of the 180 deg scale
    np.testing.assert_allclose(obs["attack"], [0.5])
    np.testing.assert_allclose(obs["turns"], [0.0, 0.0, 0.0])
    # a rig with no route, or no vehicle, reads neutral
    _assert_neutral(route_obs(_FakeRig(None, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])))
    _assert_neutral(route_obs(types.SimpleNamespace(route=_straight_route())))


def test_wrapper_adds_route_obs():
    env = RouteObsWrapper(_FakeEnv(rig=_FakeRig(
        _straight_route(), [5.0, 0.0, 0.0], [1.0, 0.0, 0.0])))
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
    inner = _FakeEnv(rig=_FakeRig(
        _curve_route(), [0.0, 0.0, 0.0],
        [np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0]))
    env = RouteObsWrapper(OrderEnforcing(inner))
    obs, info = env.reset()
    np.testing.assert_allclose(obs["next"], [0.2, 0.0, 0.0])
    np.testing.assert_allclose(obs["attack"], [1.0 / 6.0])
    np.testing.assert_allclose(obs["turns"], [1.0 / 3.0, 0.5, 1.0 / 6.0])


def test_wrapper_combined_with_beams():
    # the legacy beams observation and the route channels compose: the
    # beams swap the BEV, the route channels pass through
    from beamng_tech_env.wrappers import BeamsWrapper
    inner = _FakeEnv(rig=_FakeRig(_straight_route(), [5.0, 0.0, 0.0],
                                 [1.0, 0.0, 0.0]))
    env = BeamsWrapper(RouteObsWrapper(inner))
    obs, info = env.reset()
    assert set(obs) == {"rpm", "beams", "next", "attack", "turns"}
    assert "bev" not in obs
    np.testing.assert_allclose(obs["next"], [0.1, 0.0, 0.0])
    assert env.observation_space.contains(obs)
