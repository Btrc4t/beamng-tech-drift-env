"""Tests for the route observation channels (wrappers.RouteObsWrapper).

Game-free: the rig carries a real core.roads.Route and a canned pose, so the
channels come from the same route math the live env and the offline
regeneration use; the normalization (the attack angle and the turn of the
stretch ahead / 180 deg, the speed delta over the route's own target speed
times SPEED_TOLERANCE, NaN -> 0) and the wrapper's pass-through / neutral
behaviour are checked directly.
"""
import math
import types

import gymnasium as gym
import numpy as np

from beamng_tech_env.core.constants import BEV_N, SPEED_TOLERANCE, TURN_AHEAD_M
from beamng_tech_env.core.roads import Route
from beamng_tech_env.wrappers import (
    RouteObsWrapper,
    _speed_channel,
    neutral_route_obs,
    route_channels,
    route_obs,
    route_obs_space,
)

ROUTE_KEYS = {"attack", "turn", "speed"}


def _straight_route():
    """A route running along +x with a gate every 10 m (30 gates, 300 m)."""
    pts = np.array([[x, 0.0, 0.0] for x in range(0, 301, 10)])
    return Route.from_geometry(None, pts)


def _arc_route(radius, angle_deg, steps=400):
    """A circular arc of ``radius`` metres turning ``angle_deg`` degrees to the
    left, so the turn of any stretch of it is known exactly."""
    th = math.radians(angle_deg)
    t = np.linspace(0.0, th, steps)
    return Route.from_geometry(
        None, np.column_stack([radius * np.sin(t), radius * (1.0 - np.cos(t)),
                              np.zeros(steps)]))


def _assert_neutral(obs):
    """The channels an env with no route reads: all zeros."""
    for key in ROUTE_KEYS:
        np.testing.assert_allclose(obs[key], neutral_route_obs()[key])


class _FakeRig:
    """Stands in for VehicleRig: a real route and a canned vehicle state (see
    the rig's route queries for the raw units: metres, degrees, m/s)."""

    def __init__(self, route, pos, fwd, vel=None, ideal_speed=None):
        self._route = route
        self.vehicle = types.SimpleNamespace(state={"pos": pos, "dir": fwd,
                                                    "vel": vel or [0.0, 0.0, 0.0]})
        if ideal_speed is not None:
            self.ideal_speed = lambda speed_kph=None, s=None: ideal_speed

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
    assert set(space.spaces) == {"rpm", "bev", "attack", "turn", "speed"}
    for key in ROUTE_KEYS:
        assert space.spaces[key].shape == (1,)
        assert space.spaces[key].dtype == np.float32
        assert (space.spaces[key].low == -1.0).all()
        assert (space.spaces[key].high == 1.0).all()


def test_route_channels_scaling():
    # attack: a car heading 30 deg left of the line it is meant to drive
    obs = route_channels(_straight_route(), [50.0, 0.0, 0.0],
                         [np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0],
                         s=50.0, airspeed=90.0, ideal_speed=90.0)
    np.testing.assert_allclose(obs["attack"], [1.0 / 6.0])
    np.testing.assert_allclose(obs["turn"], [0.0])
    np.testing.assert_allclose(obs["speed"], [0.0])
    for key in ROUTE_KEYS:
        assert obs[key].dtype == np.float32
        assert obs[key].shape == (1,)
    # turn: the whole 10 m span read at the one radius fitted in it
    route = _arc_route(20.0, 90.0)
    obs = route_channels(route, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], s=0.0)
    np.testing.assert_allclose(
        obs["turn"], [math.degrees(TURN_AHEAD_M / 20.0) / 180.0])
    # the bend the other way is negative
    mirrored = Route.from_geometry(
        None, np.column_stack([route.centerline[:, 0], -route.centerline[:, 1],
                              route.centerline[:, 2]]))
    obs = route_channels(mirrored, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], s=0.0)
    np.testing.assert_allclose(obs["turn"],
                               [-math.degrees(TURN_AHEAD_M / 20.0) / 180.0])
    # no route at all: the neutral channels
    _assert_neutral(route_channels(None, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))


def test_speed_channel_is_the_delta_over_the_target_speed():
    """The channel's scale is the route's own target speed times the reward's
    tolerance, so it hits its limit exactly where the speed reward for the
    mismatch is, whichever way the car is off it."""
    ideal = 60.0
    np.testing.assert_allclose(_speed_channel(ideal, ideal), [0.0])
    np.testing.assert_allclose(
        _speed_channel(ideal + ideal * SPEED_TOLERANCE, ideal), [1.0])
    np.testing.assert_allclose(
        _speed_channel(ideal - ideal * SPEED_TOLERANCE, ideal), [-1.0])
    # halfway to the limit is halfway up the channel, and a car that is not
    # moving at all is as far off as the channel can say
    np.testing.assert_allclose(_speed_channel(75.0, ideal), [0.5])
    np.testing.assert_allclose(_speed_channel(0.0, ideal), [-1.0])
    # a pose with no target speed to match reads neutral
    np.testing.assert_allclose(_speed_channel(50.0, None), [0.0])
    np.testing.assert_allclose(_speed_channel(50.0, float("nan")), [0.0])
    np.testing.assert_allclose(_speed_channel(50.0, 0.0), [0.0])
    assert _speed_channel(60.0, 60.0).dtype == np.float32


def test_route_channels_read_the_target_speed_off_the_route_when_not_given():
    # on a straight the route asks for the ceiling, so a car at that speed
    # matches it and a slower one reads negative
    obs = route_channels(_straight_route(), [50.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                        s=50.0, airspeed=90.0)
    np.testing.assert_allclose(obs["speed"], [0.0])
    obs = route_channels(_straight_route(), [50.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                        s=50.0, airspeed=45.0)
    assert obs["speed"][0] < 0.0
    # in a tight bend the target is low, so the same speed is read as too fast
    obs = route_channels(_arc_route(10.0, 90.0), [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                        s=5.0, airspeed=90.0)
    np.testing.assert_allclose(obs["speed"], [1.0])


def test_route_obs_uses_the_rigs_route_and_pose():
    # 25 m/s is 90 kph, the speed a straight route asks for: a match reads 0
    rig = _FakeRig(_straight_route(), [5.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                   vel=[25.0, 0.0, 0.0])
    obs = route_obs(rig)
    np.testing.assert_allclose(obs["attack"], [0.5])
    np.testing.assert_allclose(obs["turn"], [0.0])
    np.testing.assert_allclose(obs["speed"], [0.0])
    # a rig that already knows this step's target speed uses it
    rig = _FakeRig(_straight_route(), [5.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                   vel=[10.0, 0.0, 0.0], ideal_speed=72.0)
    np.testing.assert_allclose(route_obs(rig)["speed"],
                               [(36.0 - 72.0) / (72.0 * SPEED_TOLERANCE)])
    # a rig with no route, or no vehicle, reads neutral
    _assert_neutral(route_obs(_FakeRig(None, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])))
    _assert_neutral(route_obs(types.SimpleNamespace(route=_straight_route())))


def test_wrapper_adds_route_obs():
    env = RouteObsWrapper(_FakeEnv(rig=_FakeRig(
        _arc_route(20.0, 90.0), [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])))
    obs, info = env.reset()
    assert set(obs) == {"rpm", "bev", "attack", "turn", "speed"}
    assert obs["turn"][0] > 0.0
    # the obs still satisfies the wrapped space
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert set(obs) == {"rpm", "bev", "attack", "turn", "speed"}
    assert terminated


def test_wrapper_passes_through_existing():
    # the remote client: the game's host already computed the channels
    env = RouteObsWrapper(_FakeEnv())
    env.env._obs = dict(env.env._obs,
                        attack=np.array([0.25], np.float32),
                        turn=np.array([-0.5], np.float32),
                        speed=np.array([0.75], np.float32))
    obs, info = env.reset()
    np.testing.assert_allclose(obs["attack"], [0.25])
    np.testing.assert_allclose(obs["turn"], [-0.5])
    np.testing.assert_allclose(obs["speed"], [0.75])


def test_wrapper_neutral_without_rig():
    env = RouteObsWrapper(_FakeEnv())
    obs, info = env.reset()
    _assert_neutral(obs)


def test_wrapper_unwraps_to_find_rig():
    # gym.make wraps the env (OrderEnforcing), which does not proxy
    # attributes: the wrapper must unwrap to reach the live env's rig, or the
    # channels silently fall back to neutral (the recorded-data bug)
    from gymnasium.wrappers import OrderEnforcing
    inner = _FakeEnv(rig=_FakeRig(
        _straight_route(), [5.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    env = RouteObsWrapper(OrderEnforcing(inner))
    obs, info = env.reset()
    np.testing.assert_allclose(obs["attack"], [0.5])
    np.testing.assert_allclose(obs["turn"], [0.0])


def test_wrapper_combined_with_beams():
    # the legacy beams observation and the route channels compose: the
    # beams swap the BEV, the route channels pass through
    from beamng_tech_env.wrappers import BeamsWrapper
    inner = _FakeEnv(rig=_FakeRig(_straight_route(), [5.0, 0.0, 0.0],
                                 [1.0, 0.0, 0.0]))
    env = BeamsWrapper(RouteObsWrapper(inner))
    obs, info = env.reset()
    assert set(obs) == {"rpm", "beams", "attack", "turn", "speed"}
    assert "bev" not in obs
    assert env.observation_space.contains(obs)
