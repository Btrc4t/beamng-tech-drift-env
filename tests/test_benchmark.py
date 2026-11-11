"""End-to-end benchmark of the single-vehicle environment, as pytest tests.

Each test drives the real game (the shared session instance from
``conftest.py``) and asserts a meaningful property of one benchmark section.
Together they exercise the full pipeline: reset -> step -> sensors ->
observation -> reward -> drift parity. The standalone tool
``benchmark_single.py`` prints the same numbers without the assertions.
"""
import time

import pytest

from beamng_tech_env.core.constants import BEV_ROAD_LEVEL, DRIFT_CARS_6SPEED
from benchmark_single import (
    attack_angle_cost,
    check_determinism,
    drift_parity,
    headline_fps,
    phase_breakdown,
    profile_obs,
    waypoint_cost,
)

pytestmark = pytest.mark.game


def _reset(env):
    # Pin the bx drift car (the scripted drift schedule is tuned for it) and
    # let the sensors warm up, mirroring benchmark_single.main().
    env.reset(seed=0, options={"car": DRIFT_CARS_6SPEED[0]})
    time.sleep(2)


def test_headline(env):
    """The pipelined step() must produce a positive, finite step rate."""
    _reset(env)
    fps, ms = headline_fps(env)
    assert fps > 0, f"non-positive FPS: {fps}"
    assert ms > 0, f"non-positive ms/step: {ms}"


def test_phase_breakdown(env):
    """Every phase must run, and the stale-read fallback must rarely trigger."""
    _reset(env)
    phase, total_ms, repolls = phase_breakdown(env)
    assert total_ms > 0, f"non-positive total ms/step: {total_ms}"
    assert all(t >= 0 for t in phase.values()), f"negative phase time: {phase}"
    # the batched step should not fall back to a re-poll on most steps
    assert repolls < 50, f"too many stale repolls: {repolls}"


def test_obs_profile(env):
    """The obs pipeline components must each run, and the nested component
    times must fit inside the total get_obs time (they are called from it)."""
    _reset(env)
    per_step_ms, wall_ms, fps = profile_obs(env)
    assert per_step_ms["get_obs"] > 0, "get_obs did not run"
    assert wall_ms > 0 and fps > 0, f"non-positive wall/FPS: {wall_ms} ms, {fps}"
    # the leaf components are all called (directly or transitively) from
    # get_obs, so their combined time must not exceed the get_obs time
    leaves = ("bev_up", "bev_rot", "lidar_poll", "remove_road",
              "lidar_bev", "bev_to_obs", "road_bev", "read_ffb")
    leaf_sum = sum(per_step_ms[k] for k in leaves)
    assert leaf_sum <= per_step_ms["get_obs"] * 1.1 + 1e-6, (
        f"components exceed get_obs: {leaf_sum:.2f} > {per_step_ms['get_obs']:.2f} ms"
    )


def test_waypoint_cost(env):
    """The debug window's route-waypoint query must run, and the filter must
    keep only the next ~100 m of the route (a small, bounded point count -
    not the whole route, which would be hundreds of gates)."""
    _reset(env)
    ms, avg_points = waypoint_cost(env)
    assert ms > 0, f"non-positive ms/step: {ms}"
    assert avg_points <= 30, (
        f"too many points (the next-100 m filter is not working): {avg_points}"
    )


def test_attack_angle_cost(env):
    """The debug window's attack-angle query is pure in-memory math (route
    tangent + heading): it must run, and stay well under 1 ms/step."""
    _reset(env)
    ms = attack_angle_cost(env)
    assert ms > 0, f"non-positive ms/step: {ms}"
    assert ms < 1.0, f"attack angle too slow: {ms} ms/step"


def test_determinism(env):
    """step(1) must advance exactly 50 ms of sim time (deterministic physics)."""
    _reset(env)
    worst = check_determinism(env)
    assert worst < 1e-4, (
        f"sim time did not advance exactly 50 ms/step: worst |dt-50ms| = {worst * 1000:.3f} ms"
    )


def test_lidar(env):
    """The LiDAR must return points and the BEV grid must have filled cells."""
    _reset(env)
    raw = env.unwrapped
    pc = raw._poll_lidar_points()
    bev = raw._get_obs()["bev"]
    n_cells = int((bev != BEV_ROAD_LEVEL).sum())
    assert pc.shape[0] > 0, "LiDAR returned no points"
    assert n_cells > 0, "BEV grid has no filled cells"


def test_drift_parity(env):
    """drift_from_state must broadly agree with the game's Lua drift telemetry."""
    _reset(env)
    metrics = drift_parity(env)
    assert metrics["moving"] > 0, "car never moved during the scripted drift"
    assert metrics["agreement"] > 50.0, (
        f"drift telemetry diverges from the game: {metrics['agreement']:.1f}% agreement"
    )
