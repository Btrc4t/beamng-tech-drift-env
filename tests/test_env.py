"""Gymnasium API tests for BeamNGTechEnv.

The env launches BeamNG.drive itself (``beamng.open()`` in ``_first_time_setup``),
so no manual game start is needed. These tests share one game instance for the
whole session (see the ``env`` fixture in ``conftest.py``) and each call
``env.reset()`` for a clean state.
"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import beamng_tech_env  # noqa: F401  (registers the env id)
from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    BEV_N,
    ROUTE_SKIP_WAYPOINTS,
    STEERING_AXES,
    gear_to_action,
)

pytestmark = pytest.mark.game


def validate_obs(env, obs):
    assert isinstance(obs, dict), f"observation must be a dict, got {type(obs)}"
    for key, space in env.observation_space.items():
        assert key in obs, f"missing observation key: {key}"
        val = obs[key]
        assert val.shape == space.shape, f"{key}: shape {val.shape} != expected {space.shape}"
        assert val.dtype == space.dtype, f"{key}: dtype {val.dtype} != expected {space.dtype}"
        assert space.contains(val), f"{key}: value outside declared space"
    extra = set(obs) - set(env.observation_space)
    assert not extra, f"unexpected observation keys: {extra}"


def test_conformance(env):
    """Official Gymnasium API conformance check."""
    check_env(env, skip_render_check=True)


def test_smoke(env, n_steps=30):
    """Reset + N steps, validating every observation against its space."""
    obs, info = env.reset(seed=0)
    validate_obs(env, obs)

    total_reward = 0.0
    for i in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        validate_obs(env, obs)
        assert isinstance(reward, (float, np.floating)), f"reward not float: {type(reward)}"
        assert isinstance(terminated, (bool, np.bool_)), f"terminated not bool: {type(terminated)}"
        assert isinstance(truncated, (bool, np.bool_)), f"truncated not bool: {type(truncated)}"
        total_reward += float(reward)
        if terminated or truncated:
            break
    # reaching this point without raising is the pass condition


def test_car_is_handed_over_unbraked(env):
    """The reset releases the handbrake a tcom spawn comes in with.

    The parking brake only shows up in the electrics once a physics tick has
    run, so the release is checked after the reset's own ticks. An agent
    handed a braked car has to spend its first steps undoing it, and an agent
    that starts with no input then looks parked to the reward window.
    """
    env.reset(seed=0)
    e = env.unwrapped
    e.rig.poll_sensors()
    brake = float(e.ego.sensors["electrics"].get("parkingbrake", 0.0))
    assert brake <= 0.0, f"car handed over with the parking brake at {brake}"


def test_debug_window(env, n_steps=10):
    """The live debug window wraps the env and streams frames without slowing
    the loop. Only the window is closed (the shared game env stays alive for
    the rest of the session)."""
    from beamng_tech_env.debug import DebugWindowWrapper
    wrapped = DebugWindowWrapper(env)
    try:
        obs, _ = wrapped.reset(seed=0)
        assert obs["bev"].shape == (1, BEV_N, BEV_N)
        for _ in range(n_steps):
            obs, _, term, trunc, _ = wrapped.step(env.action_space.sample())
            if term or trunc:
                break
        assert obs["bev"].shape == (1, BEV_N, BEV_N)
    finally:
        wrapped.window.close()


def test_debug_window_with_the_road_as_geometry(env, n_steps=10):
    """In `--road-3d` the window stays 3D and the env builds no raster at all.

    The observation carries no BEV, the rig never bins a LiDAR cloud onto a grid,
    and every frame still carries a 3D road view - an episode whose route the
    planner could not find shows the car on empty sky rather than the top-down
    grid the policy is not handed."""
    from beamng_tech_env.debug import DebugWindowWrapper
    from beamng_tech_env.wrappers import Road3DWrapper
    inner = env.unwrapped
    space = inner.observation_space
    # the rig is shared with the rest of the session, and a frame another test
    # rendered would otherwise still be sitting in it
    inner.rig._last_bev = None
    wrapped = DebugWindowWrapper(Road3DWrapper(env))
    try:
        obs, _ = wrapped.reset(seed=0)
        assert "bev" not in obs
        assert "road_front" in obs and "road_back" in obs
        for _ in range(n_steps):
            obs, _, term, trunc, _ = wrapped.step(env.action_space.sample())
            if term or trunc:
                break
        extras = wrapped._extras(obs)
        assert extras[0] is None, "the BEV grid was still built in 3D mode"
        assert extras[1] is None, "the road outlines were still rasterized"
        assert extras[11] is not None, "the frame lost its 3D road view"
        assert inner.rig._last_bev is None, "the rig still rendered a BEV"
    finally:
        wrapped.window.close()
        # the game env is shared across the session: put the raster and the key
        # it was declared under back
        inner.rig.bev_needed = True
        inner.observation_space = space


def test_diagnose(env):
    """Every observation key must be present and inside its declared space."""
    obs, info = env.reset(seed=0)
    validate_obs(env, obs)


def test_ai_mode(ai_env, n_steps=200):
    """Synthetic mode: the game's built-in AI drives the spawned vehicle.

    The env's ``ai_mode`` is set on the vehicle at reset (beamngpy's
    ``Vehicle.ai``), so the env sends no tcom Control: the game runs freely at
    real time and the AI steers/throttles/shifts on its own. We step with a
    dummy zero action only to advance and pace the loop, and the applied
    action is read back from the electrics sensor each step.
    """
    obs, info = ai_env.reset(seed=0)
    validate_obs(ai_env, obs)

    # the AI is handed the car at the end of the reset, so the episode starts
    # parked: a car already rolling at the first observation means the AI took
    # over while the reset was still setting the car up
    assert obs["airspeed"] < 0.02, (
        f"the AI started driving before the reset finished "
        f"({obs['airspeed'] * AIRSPEED_MAX_KPH:.1f} kph at the spawn)"
    )

    start = np.asarray(ai_env.unwrapped.ego.state["pos"], float)
    max_applied = 0.0
    for _ in range(n_steps):
        action = np.zeros(ai_env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = ai_env.step(action)
        validate_obs(ai_env, obs)
        assert "applied_action" in info, "AI mode must read back the applied action"
        max_applied = max(max_applied, float(np.max(np.abs(info["applied_action"]))))
        if terminated or truncated:
            break
    end = np.asarray(ai_env.unwrapped.ego.state["pos"], float)
    distance = float(np.linalg.norm(end - start))
    # the built-in AI cannot shift a manual gearbox, so the env has to keep the
    # car on arcade for the AI to drive at all
    behavior = ai_env.unwrapped._gearbox_behavior()
    assert behavior == "arcade", f"the gearbox reverted to {behavior}"
    # the env sent no tcom Control, so a moving car proves the built-in AI
    # took over (and a non-zero applied action that it actually drove)
    assert distance > 5.0, f"the AI did not drive the car (moved {distance:.1f} m)"
    assert max_applied > 0.0, "the AI never applied any control input"


def test_human_resume_pose(human_env):
    """Human mode: the pose where an episode ends (crash or termination) is
    saved and used as the route's start on the next reset, so the driver
    resumes collecting from where they left off instead of being dropped on a
    fresh pin of the road network. The route start skip (ROUTE_SKIP_WAYPOINTS)
    then treats the first N waypoints of that route as already passed: the car
    spawns at the (N+1)th waypoint (the route's new start), not at the saved
    pose."""
    env = human_env.unwrapped
    env._resume_pose = None  # start from a clean slate
    obs, info = env.reset(seed=0)
    # no saved end pose: the reset drops the car on a pin of the road network
    assert info["spawn"] != "resume"

    # save the current pose (as an episode end would), then reset: the route
    # is planned from the saved pose (not a fresh pin, which is somewhere else)
    # and the car spawns at its (N+1)th waypoint (the route start skip)
    env._save_resume_pose()
    saved_pos, _ = env._resume_pose
    obs, info = env.reset(seed=0)
    assert info["spawn"] == "resume"
    start = np.asarray(env.ego.state["pos"], float)
    route = env.rig.route
    assert route is not None
    # the spawn is on the (skipped) route's start
    wp0 = np.asarray(route.waypoints[0], float)
    assert np.linalg.norm(start - wp0) < 5.0, \
        f"resumed at {start}, expected the route start {wp0}"
    # ... which is at most N x 10 m along the route from the saved pose
    assert np.linalg.norm(start - np.asarray(saved_pos, float)) <= \
        ROUTE_SKIP_WAYPOINTS * 10.0 + 10.0, \
        f"resumed at {start}, expected near {saved_pos}"


def test_steering_observation_matches_the_command(env):
    """The steering position the env commands and the wheel it observes agree.

    Steering is an absolute wheel position, so the angle the steering axes net
    to and the observed wheel have to share a sign convention. The game stores the
    wheel angle in the electrics sensor negated relative to the steering input
    it applies, and the env flips it back (see constants.wheel_position_deg);
    without the flip the gauge and the observation read the mirror of what the
    car is actually doing.

    The partial commands matter as much as the full ones: the game's own virtual
    steering wheel reads the steering input as a torque on a simulated wheel,
    which winds the wheel up to full lock whatever ratio is sent, so a wheel that
    only ever reaches full lock still passes the full-lock case.
    """
    for axis, ratio in ((1, 1.0), (0, 0.3), (1, 0.3), (0, 1.0)):
        env.reset(seed=0)
        lock = env.unwrapped._steering_wheel_lock
        expected = lock * ratio * (-1 if axis == 0 else 1)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        action[axis] = ratio
        action[STEERING_AXES + 2:] = gear_to_action(1, 0.4)  # 1st gear, a little throttle
        obs = None
        for _ in range(20):
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        assert obs is not None
        observed = float(obs["steering"][0]) * lock
        assert observed * expected > 0, (
            f"steering axis {axis} commands {expected:+.0f} deg but the wheel reads "
            f"{observed:+.0f} deg")
        # the wheel hydro takes a few ticks to settle and the steering flexes a
        # little, so only the side and the rough magnitude are checked
        assert abs(observed - expected) < 0.3 * lock, (
            f"steering commands {expected:+.0f} deg but the wheel sits at "
            f"{observed:+.0f} deg")
