"""Tests for the shared env bookkeeping (no game needed).

The base env is constructed directly with a fake ego (sensors + state), so
the reward-state logic - in particular the spawn damage check that
invalidates the saved spawn point - runs without launching BeamNG.drive.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    ALIGN_REWARD_MAX_DELTA,
    ALIGN_REWARD_RATE,
    BEV_N,
    CHECKPOINT_DAMAGE,
    DAMAGE_HIT_DELTA,
    OFFROAD_REWARD_MULT,
    SPAWN_DAMAGE_STEPS,
)
from beamng_tech_env.envs.base import BeamNGBaseEnv


def _fake_ego(damage=0.0, pos=(0.0, 0.0, 5.0)):
    """A stand-in for the ego vehicle: a State sensor snapshot and the
    Damage sensor, the only two things _update_reward_state reads."""
    return SimpleNamespace(
        state={
            "pos": list(pos),
            "vel": [0.0, 0.0, 0.0],
            "dir": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "time": 0.0,
        },
        sensors={"damage": {"damage": damage}},
    )


def test_spawn_damage_invalidates_checkpoint():
    """Damage within the first SPAWN_DAMAGE_STEPS steps of an episode
    invalidates the saved spawn point (the car hit something right after
    spawning), so the next reset picks a waypoint instead of respawning
    at the bad pose."""
    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        env._checkpoint = ((1.0, 2.0, 5.0), (1.0, 0.0, 0.0, 0.0))
        # step 1: undamaged, the checkpoint is re-saved at the current pose
        env._update_reward_state()
        assert env._checkpoint is not None
        # step 2: damage (>= CHECKPOINT_DAMAGE, so the checkpoint would
        # otherwise persist at the spawn pose) -> invalidated
        env.ego.sensors["damage"]["damage"] = CHECKPOINT_DAMAGE + 0.5
        env._update_reward_state()
        assert env._checkpoint is None
    finally:
        env.close()


def test_spawn_damage_at_window_edge_invalidates():
    """The window is inclusive: damage at exactly step SPAWN_DAMAGE_STEPS
    still invalidates the saved spawn point."""
    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        env._checkpoint = ((1.0, 2.0, 5.0), (1.0, 0.0, 0.0, 0.0))
        for _ in range(SPAWN_DAMAGE_STEPS - 1):
            env._update_reward_state()
        assert env._checkpoint is not None
        env.ego.sensors["damage"]["damage"] = CHECKPOINT_DAMAGE + 0.5
        env._update_reward_state()
        assert env._checkpoint is None
    finally:
        env.close()


def test_damage_after_spawn_window_keeps_checkpoint():
    """Damage past the first SPAWN_DAMAGE_STEPS steps is a normal mid-episode
    hit, not a bad spawn: the saved spawn point (the last undamaged pose)
    is kept."""
    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        env._checkpoint = None
        for _ in range(SPAWN_DAMAGE_STEPS):
            env._update_reward_state()   # undamaged: re-saved every step
        assert env._checkpoint is not None
        saved = env._checkpoint
        env.ego.sensors["damage"]["damage"] = CHECKPOINT_DAMAGE + 0.5
        env._update_reward_state()       # step SPAWN_DAMAGE_STEPS + 1
        assert env._checkpoint == saved
    finally:
        env.close()


def test_spawn_damage_counter_resets_on_finish_reset():
    """_finish_reset anchors the new episode: the step counter starts at 0,
    so the spawn window applies to the fresh spawn."""
    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        for _ in range(SPAWN_DAMAGE_STEPS):
            env._update_reward_state()
        assert env._steps_since_reset == SPAWN_DAMAGE_STEPS
        # _finish_reset builds the reset observation via the rig; the bare
        # rig has no sensors, so stub it
        env.rig.get_obs = lambda: {"bev": np.zeros((1, BEV_N, BEV_N),
                                                   np.uint8)}
        env._finish_reset()
        assert env._steps_since_reset == 0
    finally:
        env.close()


def test_checkpoint_saved_unflipped():
    """The checkpoint stores the pose as-is: the reset re-orients it to face
    the second route waypoint (the route is only known at reset time, see
    BeamNGTechEnv._orient_to_route)."""
    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        env._checkpoint = None
        env._update_reward_state()
        assert env._checkpoint is not None
        pos, quat = env._checkpoint
        assert pos == tuple(env.ego.state["pos"])
        assert quat == tuple(env.ego.state["rotation"])
    finally:
        env.close()


def test_off_route_pose_is_not_a_resume_point():
    """A pose off the route is dropped as the respawn pose: the next episode
    would end at its first step for the same reason, so reset falls back to a
    waypoint spawn instead."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]))
        env._checkpoint = None
        env._resume_pose = None

        env.ego = _fake_ego(pos=(50.0, 40.0, 5.0))  # 40 m off the route
        env.rig.vehicle = env.ego
        env._update_reward_state()
        assert env._off_route() is True
        assert env._checkpoint is None
        assert env._resume_pose is None

        env.ego = _fake_ego(pos=(50.0, 2.0, 5.0))  # back on the route
        env.rig.vehicle = env.ego
        env._update_reward_state()
        assert env._off_route() is False
        assert env._checkpoint is not None
    finally:
        env.close()


def _drift_state(angle_deg, kph=50.0, time=0.0, pos=(0.0, 0.0, 0.5)):
    """A State snapshot drifting ``angle_deg`` off the heading: the heading is
    +X and the velocity is rotated by the angle, so drift_from_state reports it."""
    th = np.deg2rad(angle_deg)
    v = kph / 3.6
    return {"pos": list(pos),
            "vel": [v * np.cos(th), v * np.sin(th), 0.0],
            "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
            "rotation": [1.0, 0.0, 0.0, 0.0], "time": time}


def test_bev_rotation_freezes_on_a_damaged_step():
    """The BEV grid rotation (the travel-direction alignment) comes from the
    previous step on a step that registers damage: the crash pose has no
    reliable travel direction, so the grid - and the road rasterized on the
    same axes - would otherwise swing around the hit."""
    env = BeamNGBaseEnv()
    try:
        ego = SimpleNamespace(state=_drift_state(30.0),
                              sensors={"damage": {"damage": 0.0},
                                       "electrics": {"gear": 3}})
        env.rig.vehicle = ego
        assert env.rig._bev_rotation_angle() == pytest.approx(30.0)
        # the same step twice: the cached rotation, not a re-derivation
        assert env.rig._bev_rotation_angle() == pytest.approx(30.0)
        # the hit: the pose says a 150 deg spin, the damage total jumped
        ego.state = _drift_state(150.0, time=1.0)
        ego.sensors["damage"]["damage"] = DAMAGE_HIT_DELTA
        assert env.rig._bev_rotation_angle() == pytest.approx(30.0)
        # the grid axes use the same frozen rotation
        _pos, fwd, _left = env.rig.bev_pose()
        assert np.allclose(fwd, [np.cos(np.deg2rad(30.0)),
                                 np.sin(np.deg2rad(30.0)), 0.0])
        # a scratch below the hit threshold is not a crash: the angle is re-derived
        ego.state = _drift_state(120.0, time=2.0)
        ego.sensors["damage"]["damage"] += DAMAGE_HIT_DELTA / 2
        assert env.rig._bev_rotation_angle() == pytest.approx(120.0)
        # the step after the hit (no new damage): the pose is trusted again
        ego.state = _drift_state(20.0, time=3.0)
        assert env.rig._bev_rotation_angle() == pytest.approx(20.0)
    finally:
        env.close()


def test_bev_rotation_stays_frozen_across_chained_hits():
    """Consecutive hit steps chain: each one reuses the previous step's
    rotation, which is itself the frozen one, so the grid holds the last
    pre-crash alignment while the car keeps grinding. The freeze ends at the
    first step that registers no new damage."""
    env = BeamNGBaseEnv()
    try:
        ego = SimpleNamespace(state=_drift_state(30.0),
                              sensors={"damage": {"damage": 0.0},
                                       "electrics": {"gear": 3}})
        env.rig.vehicle = ego
        assert env.rig._bev_rotation_angle() == pytest.approx(30.0)
        total = 0.0
        for i, angle in enumerate((140.0, 160.0, 175.0), start=1):
            total += DAMAGE_HIT_DELTA
            ego.state = _drift_state(angle, time=float(i))
            ego.sensors["damage"]["damage"] = total
            assert env.rig._bev_rotation_angle() == pytest.approx(30.0)
        # the spin settles without a new hit: the grid re-aligns to the pose
        ego.state = _drift_state(120.0, time=4.0)
        assert env.rig._bev_rotation_angle() == pytest.approx(120.0)
    finally:
        env.close()


def test_bev_rotation_follows_the_pose_when_the_state_time_is_frozen():
    """Playing a replay drives the pose from the .rpl while the replayed
    vehicle's State time stays frozen at the moment playback attached, so the
    per-step caches key on the pose as well as the time: keyed on the time alone,
    the BEV's travel-direction rotation would keep the spawn step's angle (0,
    the car is at rest) for the whole episode and the regenerated grid would
    never follow the drift."""
    env = BeamNGBaseEnv()
    try:
        ego = SimpleNamespace(state=_drift_state(0.0, time=5.0),
                              sensors={"damage": {"damage": 0.0},
                                       "electrics": {"gear": 3}})
        env.rig.vehicle = ego
        assert env.rig._bev_rotation_angle() == pytest.approx(0.0)
        # the same frozen time, a new pose: the rotation re-derives from the pose
        ego.state = _drift_state(30.0, time=5.0, pos=(10.0, 0.0, 0.5))
        assert env.rig._bev_rotation_angle() == pytest.approx(30.0)
        # the road grid and the route geometry use the same axes
        _pos, fwd, _left = env.rig.bev_pose()
        assert np.allclose(fwd, [np.cos(np.deg2rad(30.0)),
                                 np.sin(np.deg2rad(30.0)), 0.0])
    finally:
        env.close()


def test_replay_state_carries_the_rpl_time():
    """The .rpl's recorded time is copied into the State sensor along with the
    pose, so the rig's per-step caches see a fresh key each step instead of
    freezing at the spawn step."""
    from beamng_tech_env.envs.replay_env import BeamNGReplayEnv

    env = BeamNGReplayEnv()
    try:
        env.ego = SimpleNamespace(sensors={"state": {"time": 12.0}})
        env._rpl = SimpleNamespace(
            state_at=lambda secs: {"pos": [1.0, 2.0, 0.5], "vel": [10.0, 0.0, 0.0],
                                   "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                                   "time": secs},
            electrics_at=lambda secs: None)
        env._apply_rpl_state(3.0)
        st = env.ego.sensors["state"]
        assert st["time"] == 3.0
        assert st["pos"] == [1.0, 2.0, 0.5]
    finally:
        env.close()


def test_orient_to_route_faces_the_route_start_direction():
    """A spawn is re-oriented along the route's first stretch of centerline (the
    car sits on the route's first point - the route starts at the spawn): the
    returned quaternion is in the add_vehicle convention (rows [left, back, up],
    forward = -row 1), so its forward axis (rpl.quat_to_axes) points along the
    route, whatever the spawn's own orientation was. The route's gates include
    every planned graph node, so the second one can sit within a metre of the
    spawn and its direction is noise - the centerline decides. A missing route,
    or one with no usable start stretch, keeps the pose as-is."""
    from test_roads import _navigraph_data, _planned_route

    from beamng_tech_env.core.roads import Navigraph, Route
    from beamng_tech_env.core.rpl import quat_to_axes
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    s = 0.5 ** 0.5
    pose_a = (0.0, 0.0, -s, s)
    pose_b = (0.0, 0.0, s, s)
    env = BeamNGTechEnv()
    try:
        env.rig.set_route(route)
        # the route runs back to node A first, so its first 10 m point -X from
        # the spawn (the second gate is there too)
        assert np.allclose(route.start_direction(), [-1.0, 0.0, 0.0], atol=1e-6)
        for pose in (pose_a, pose_b):
            q = env._orient_to_route((10, 0, 0), pose)
            assert q != pose
            fwd, _, _ = quat_to_axes(q)
            assert np.allclose(fwd, [-1.0, 0.0, 0.0], atol=1e-6)
        # a gate a few decimetres off the spawn does not decide the heading
        route = Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0), (50.0, 50.0, 0.0)],
            [(0.0, 0.0, 0.0), (0.4, -0.3, 0.0), (50.0, 0.0, 0.0),
             (50.0, 50.0, 0.0)], [0.0, 0.5, 50.0, 100.0])
        env.rig.set_route(route)
        assert np.linalg.norm(route.waypoints[1] - route.waypoints[0]) < 1.0
        q = env._orient_to_route((0.0, 0.0, 0.0), pose_b)
        fwd, _, _ = quat_to_axes(q)
        assert np.allclose(fwd, [1.0, 0.0, 0.0], atol=1e-6)
        # no route: nothing to face, the pose is kept as-is
        env.rig.set_route(None)
        assert env._orient_to_route((10, 0, 0), pose_b) == pose_b
        # a centerline with no stretch (both points the same) is unusable too
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]))
        assert env._orient_to_route((0, 0, 0), pose_b) == pose_b
    finally:
        env.close()


def _long_route():
    """A 1 km straight route (10 x 100 m segments) with > 31 waypoints: long
    enough for the route start skip (ROUTE_SKIP_WAYPOINTS). The start and end
    are at graph nodes and the route never doubles back, so the skip leaves it
    whole."""
    from test_roads import _navigraph_data

    from beamng_tech_env.core.roads import Navigraph, Route
    segs = [((100.0 * i, 0.0, 0.0), (100.0 * (i + 1), 0.0, 0.0), 3.5,
             f"N{i}", f"N{i + 1}") for i in range(10)]
    nav = Navigraph(_navigraph_data(segs))
    return Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(100.0 * i, 0.0, 0.0) for i in range(11)],
                             (1000.0, 0.0, 0.0))


def _very_long_route():
    """A 6 km straight route: long enough that the random start skip has room
    to cut anywhere in its ROUTE_SKIP_WAYPOINTS budget."""
    from test_roads import _navigraph_data

    from beamng_tech_env.core.roads import Navigraph, Route
    segs = [((100.0 * i, 0.0, 0.0), (100.0 * (i + 1), 0.0, 0.0), 3.5,
             f"N{i}", f"N{i + 1}") for i in range(60)]
    nav = Navigraph(_navigraph_data(segs))
    return Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(100.0 * i, 0.0, 0.0) for i in range(61)],
                             (6000.0, 0.0, 0.0))


def test_apply_route_skip_skips_a_random_number_of_waypoints():
    """A long route that never doubles back is still cut, at a waypoint drawn
    at random: the skip count differs between seeds, stays within the
    ROUTE_SKIP_WAYPOINTS cap, and the tail it leaves is always longer than
    ROUTE_MIN_LENGTH, so a full episode cannot run to the route end."""
    from beamng_tech_env.core.constants import (
        ROUTE_MIN_LENGTH,
        ROUTE_SKIP_WAYPOINTS,
    )
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    route = _very_long_route()
    counts = set()
    for seed in range(8):
        env = BeamNGTechEnv()
        try:
            env.np_random = np.random.default_rng(seed)
            env.rig.set_route(route)
            spawn, skipped = env._apply_route_skip((0.0, 0.0, 0.0))
            assert skipped, f"seed {seed} skipped nothing"
            cut = env._route_skip_count
            assert 0 < cut <= ROUTE_SKIP_WAYPOINTS, cut
            tail = env.rig.route
            assert tail.length >= ROUTE_MIN_LENGTH, tail.length
            assert np.allclose(np.asarray(spawn, float),
                               tail.waypoints[0], atol=1e-6)
            counts.add(cut)
        finally:
            env.close()
    assert len(counts) > 1, f"every seed skipped the same number: {counts}"


def test_apply_route_skip_refuses_a_cut_below_the_minimum_length():
    """A route with no room for a cut that keeps the tail long enough is driven
    whole: the random skip never trades the minimum route length for a spawn
    further down the road."""
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    route = _long_route()   # 1 km: every cut leaves a tail shorter than 1.8 km
    env = BeamNGTechEnv()
    try:
        env.np_random = np.random.default_rng(3)
        env.rig.set_route(route)
        spawn, skipped = env._apply_route_skip((0.0, 0.0, 0.0))
        assert not skipped
        assert spawn == (0.0, 0.0, 0.0)
        assert env.rig.route is route
    finally:
        env.close()


def test_apply_route_skip_leaves_a_forward_route_whole():
    """_apply_route_skip only cuts a route that doubles back: a straight route
    with no sharp turn and no return to its own start is driven whole, the
    spawn stays at the waypoint and the rig keeps the route as planned. A
    missing route or a route too short to skip is kept whole too."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    route = _long_route()
    env = BeamNGTechEnv()
    try:
        # no route: the spawn is unchanged
        assert env._apply_route_skip((10.0, 0.0, 0.0)) == \
            ((10.0, 0.0, 0.0), False)
        env.rig.set_route(route)
        spawn, skipped = env._apply_route_skip((0.0, 0.0, 0.0))
        assert not skipped
        assert spawn == (0.0, 0.0, 0.0)
        assert env.rig.route is route
        # a route with fewer than three waypoints is too short to skip
        env.rig.set_route(Route.from_points(
            route._nav, (0.0, 0.0, 0.0), [(0.0, 0.0, 0.0)], (0.0, 0.0, 0.0)))
        assert env._apply_route_skip((0.0, 0.0, 0.0)) == \
            ((0.0, 0.0, 0.0), False)
    finally:
        env.close()


def test_route_doubles_detects_a_u_turn():
    """_route_doubles is True where a waypoint sits within ROUTE_DOUBLE_DIST
    metres of an earlier waypoint it is not directly connected to (at least
    ROUTE_DOUBLE_MIN_GAP in between) and the two stretches point more than
    ROUTE_SKIP_TURN_ANGLE apart. Ordinary gate spacing is not a doubling, a
    route that keeps going forward - even one that loops around a block and
    passes within 20 m of its own path at a right angle - is not either, and the
    last waypoint has no outgoing stretch to compare."""
    from beamng_tech_env.core.constants import (
        ROUTE_DOUBLE_DIST,
        ROUTE_DOUBLE_MIN_GAP,
        ROUTE_SKIP_TURN_ANGLE,
    )
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv()
    args = (ROUTE_DOUBLE_DIST, ROUTE_SKIP_TURN_ANGLE, ROUTE_DOUBLE_MIN_GAP)

    # out 30 m, a hairpin, back 30 m, then off the other way
    back = np.array([(0.0, 0.0, 0.0), (-10.0, 0.0, 0.0), (-20.0, 0.0, 0.0),
                     (-30.0, 0.0, 0.0), (-20.0, 0.0, 0.0), (-10.0, 0.0, 0.0),
                     (0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)])
    assert not env._route_doubles(back, 1, *args)   # nothing is that far back yet
    assert not env._route_doubles(back, 3, *args)   # the hairpin: the turn, not a return
    assert env._route_doubles(back, 4, *args)       # level with the outward stretch
    assert env._route_doubles(back, 6, *args)       # back at the waypoint it started at
    assert env._route_doubles(back, 7, *args)
    assert not env._route_doubles(back, 8, *args)   # no stretch leaves it

    # a straight route never doubles
    straight = np.array([(10.0 * i, 0.0, 0.0) for i in range(9)])
    assert not any(env._route_doubles(straight, i, *args) for i in range(1, 8))

    # a loop around a 30 m block: waypoint 15 lands on a spot the route ran
    # through, but it crosses it at a right angle rather than turning back
    loop = np.array([(0.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 20.0, 0.0),
                     (0.0, 30.0, 0.0), (0.0, 40.0, 0.0), (0.0, 50.0, 0.0),
                     (0.0, 60.0, 0.0), (10.0, 60.0, 0.0), (20.0, 60.0, 0.0),
                     (30.0, 60.0, 0.0), (30.0, 50.0, 0.0), (30.0, 40.0, 0.0),
                     (30.0, 30.0, 0.0), (20.0, 30.0, 0.0), (10.0, 30.0, 0.0),
                     (0.0, 30.0, 0.0), (-10.0, 30.0, 0.0), (-10.0, 20.0, 0.0),
                     (-10.0, 10.0, 0.0)])
    assert np.linalg.norm(loop[15] - loop[3]) <= ROUTE_DOUBLE_DIST
    assert env._segment_angle(loop, 15, 3) == 90.0
    assert not env._route_doubles(loop, 15, *args)



def test_apply_route_skip_cuts_a_tail_that_doubles_back_again():
    """A route can double back more than once: after the cut at the end of the
    first doubled-back stretch the tail can run back over ground it covered
    again, so _apply_route_skip re-checks the tail and cuts it too, stopping
    when the rest of the route runs forward from the spawn. Every turn here is
    under ROUTE_SKIP_TURN_ANGLE, so the cuts come from retracing ground the
    route already covered heading the other way."""
    from beamng_tech_env.core.constants import ROUTE_SKIP_TURN_ANGLE
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.core.rpl import quat_to_axes
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    # 36 m backwards, a hairpin, 48 m forwards, a hairpin, 36 m backwards
    # again, then off to the goal
    pts = [(0.0, 0.0, 0.0), (-12.0, 0.0, 0.0), (-24.0, 0.0, 0.0),
           (-36.0, 0.0, 0.0), (-41.2, 3.0, 0.0), (-41.2, 9.0, 0.0),
           (-36.0, 12.0, 0.0), (-24.0, 12.0, 0.0), (-12.0, 12.0, 0.0),
           (0.0, 12.0, 0.0), (12.0, 12.0, 0.0), (24.0, 12.0, 0.0),
           (28.8, 9.0, 0.0), (28.8, 3.0, 0.0), (24.0, 0.0, 0.0),
           (12.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-12.0, 0.0, 0.0),
           (-24.0, 0.0, 0.0), (-30.0, -6.0, 0.0), (-36.0, -12.0, 0.0)]
    route = Route.from_points(None, pts[0], pts, pts[-1])
    env = BeamNGTechEnv()
    try:
        env.rig.set_route(route)
        first = env._leading_detour(route, 29)
        assert first is not None
        # the first cut is a retrace, not a sharp turn
        assert env._differential_angle(route.waypoints, first) <= ROUTE_SKIP_TURN_ANGLE
        spawn, skipped = env._apply_route_skip(pts[0])
        tail = env.rig.route
        assert skipped
        assert np.allclose(tail.waypoints[0], spawn, atol=1e-6)
        # the second leg's retrace is cut as well: nothing left doubles back
        assert env._leading_detour(tail, 29) is None
        assert tail.length < route.length
        q = env._orient_to_route(spawn, (0.0, 0.0, 0.0, 1.0))
        fwd, _, _ = quat_to_axes(q)
        assert np.allclose(fwd, tail.start_direction(), atol=1e-6)
        assert np.dot(fwd, np.asarray(pts[-1], float) - np.asarray(spawn, float)) > 0
    finally:
        env.close()


def test_apply_route_skip_cuts_a_route_that_returns_to_the_spawn():
    """_apply_route_skip cuts where the route's opening stretch ends - the
    first waypoint that either turns sharply or brings the route back over
    ground it already covered - and the re-orientation then faces the tail's
    first stretch of centerline: the car never starts facing back along its own
    route."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.core.rpl import quat_to_axes
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv()
    try:
        # out 60 m backwards, a wide loop back to the spawn, then off to the
        # goal, with every turn spread over waypoints so none exceeds 90 deg
        pts = [(0.0, 0.0, 0.0), (-20.0, 0.0, 0.0), (-40.0, 0.0, 0.0),
               (-60.0, 0.0, 0.0), (-60.0, 20.0, 0.0), (-50.0, 35.0, 0.0),
               (-35.0, 45.0, 0.0), (-20.0, 45.0, 0.0), (-15.0, 30.0, 0.0),
               (-10.0, 15.0, 0.0), (0.0, 0.0, 0.0), (20.0, 0.0, 0.0),
               (40.0, 0.0, 0.0)]
        route = Route.from_points(None, pts[0], pts, pts[-1])
        env.rig.set_route(route)
        spawn, skipped = env._apply_route_skip(pts[0])
        assert skipped
        tail = env.rig.route
        assert np.allclose(tail.waypoints[0], spawn, atol=1e-6)
        q = env._orient_to_route(spawn, (0.0, 0.0, 0.0, 1.0))
        fwd, _, _ = quat_to_axes(q)
        assert np.allclose(fwd, tail.start_direction(), atol=1e-6)
        # the cut is where the route starts heading back over ground it already
        # covered, just before it reaches the spawn again, so the car begins near
        # the point its route started at rather than deep down the road
        assert np.linalg.norm(np.asarray(spawn, float)
                              - np.asarray(pts[0], float)) < 25.0
        assert tail.length < route.length
        # the car faces the way the tail goes, not back toward the spawn
        assert np.dot(tail.start_direction(),
                      np.asarray(pts[-1], float) - np.asarray(spawn, float)) > 0
    finally:
        env.close()


def test_apply_route_skip_stops_at_sharp_turn():
    """_apply_route_skip cuts at the first sharp turn (the differential
    waypoint angle over ROUTE_SKIP_TURN_ANGLE), not the ROUTE_SKIP_WAYPOINTS
    cap: a route that starts backwards (a U-turn) is cut at the turn, so the
    car spawns facing the goal instead of 29 waypoints in."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.core.rpl import quat_to_axes
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv()
    try:
        # a route that runs 30 m backwards (-X), then turns 135 deg toward
        # the goal: the sharp turn is at (-30, 0, 0), well before the cap
        pts = [(0.0, 0.0, 0.0), (-30.0, 0.0, 0.0), (-20.0, 10.0, 0.0)]
        route = Route.from_points(None, pts[0], pts, pts[-1])
        env.rig.set_route(route)
        spawn, skipped = env._apply_route_skip(pts[0])
        assert skipped
        # the cut is at the sharp turn (-30, 0, 0), not the cap
        assert np.allclose(spawn, (-30.0, 0.0, 0.0), atol=1e-6)
        # the re-orientation faces the next waypoint (toward the goal)
        q = env._orient_to_route(spawn, (0.0, 0.0, 0.0, 1.0))
        fwd, _, _ = quat_to_axes(q)
        to_next = np.asarray(env.rig.route.waypoints[1]) \
            - np.asarray(env.rig.route.waypoints[0])
        to_next /= np.linalg.norm(to_next)
        assert np.allclose(fwd, to_next, atol=1e-6)
    finally:
        env.close()


def test_route_turn_windows():
    """route_turn_windows: the signed
    cumulative heading change of the route over the next 2, 3-5 and 5-10
    upcoming waypoints (the lookahead curvature), wrapped to [-180, 180]
    (normalize=False: the raw sums), 0 when there are not enough
    endpoints, and independent of the car's position except for clearing
    the past waypoints."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        # a 300 m route with a 90 deg corner at (100, 0, 0) and a 90 deg
        # corner at (100, 100, 0)
        pts = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0),
               (0.0, 100.0, 0.0)]
        route = Route.from_points(None, pts[0], pts, pts[-1])

        def windows(pos, normalize=True):
            env.rig.vehicle = _fake_ego(pos=pos)
            return env.rig.route_turn_windows(normalize=normalize)

        # no route: all 0
        env.rig.set_route(None)
        assert windows((0.0, 0.0, 0.0)) == pytest.approx([0.0, 0.0, 0.0])
        env.rig.set_route(route)
        # a straight stretch: no turn in any window
        assert windows((0.0, 0.0, 0.0)) == pytest.approx([0.0, 0.0, 0.0])
        # the corner is the first upcoming waypoint: the 90 deg turn is in
        # the 1-2 window only
        assert windows((90.0, 0.0, 0.0)) == pytest.approx([90.0, 0.0, 0.0])
        # off the centerline: the same value (the anchor is the route
        # segment into the first upcoming waypoint, not the car's position)
        assert windows((90.0, 5.0, 0.0)) == pytest.approx([90.0, 0.0, 0.0])
        # the corner is the 4th upcoming waypoint: the turn falls in the
        # 3-5 window only
        assert windows((60.0, 0.0, 0.0)) == pytest.approx([0.0, 90.0, 0.0])
        # the corner is the 5th upcoming waypoint: the turn is counted in
        # both the 3-5 and the 5-10 window (the windows overlap at 5)
        assert windows((50.0, 0.0, 0.0)) == pytest.approx([0.0, 90.0, 90.0])
        # near the route end (fewer than two upcoming waypoints): all 0
        assert windows((10.0, 100.0, 0.0)) == pytest.approx([0.0, 0.0, 0.0])
        # normalization: six 90 deg corners (the car at the start, all
        # corners ahead) give raw sums of 180 / 270 / 90 deg over the
        # windows, wrapped to -180 / -90 / 90
        corner_pts = [(0.0, 0.0, 0.0)]
        x, y, dx, dy = 0.0, 0.0, 1.0, 0.0
        for _ in range(6):
            x, y = x + 10.0 * dx, y + 10.0 * dy
            corner_pts.append((x, y, 0.0))
            dx, dy = -dy, dx
        route5 = Route.from_points(None, corner_pts[0], corner_pts,
                                   corner_pts[-1])
        env.rig.set_route(route5)
        assert windows((0.0, 0.0, 0.0)) == \
            pytest.approx([-180.0, -90.0, 90.0])
        assert windows((0.0, 0.0, 0.0), normalize=False) == \
            pytest.approx([180.0, 270.0, 90.0])
    finally:
        env.close()


def test_car_position_and_next_waypoint_delta():
    """car_position / next_waypoint_delta:
    the car's world position and the delta (world coordinates) from the car
    to the first gate ahead of the car's progress, normalized to [-1, 1] by
    the road network's world span (the raw world coordinates with
    normalize=False, as shown in the debug window)."""
    from test_roads import _navigraph_data

    from beamng_tech_env.core.roads import Navigraph, Route

    env = BeamNGBaseEnv()
    try:
        pts = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0),
               (0.0, 100.0, 0.0)]
        route = Route.from_points(None, pts[0], pts, pts[-1])
        env.rig.set_route(route)
        env.rig.vehicle = _fake_ego(pos=(50.0, 0.0, 0.0))
        # no navigraph cached yet: the raw world coordinates (the first
        # gate past the car's progress is the 60 m gate, 10 m ahead)
        assert env.rig.car_position() == pytest.approx([50.0, 0.0, 0.0])
        assert env.rig.next_waypoint_delta() == \
            pytest.approx([10.0, 0.0, 0.0])
        # with a cached navigraph: normalized to [-1, 1] by the network's
        # world span (the car 50 m right of the center, the span 108 m
        # wide; the delta is a displacement, so scale-only)
        nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
        env.rig._navigraph = nav
        assert env.rig.car_position() == \
            pytest.approx([50.0 / 54.0, 0.0, 0.0])
        assert env.rig.next_waypoint_delta() == \
            pytest.approx([10.0 / 54.0, 0.0, 0.0])
        # normalize=False: the raw world coordinates (the debug window)
        assert env.rig.car_position(normalize=False) == \
            pytest.approx([50.0, 0.0, 0.0])
        assert env.rig.next_waypoint_delta(normalize=False) == \
            pytest.approx([10.0, 0.0, 0.0])
        # no route: the delta is a NaN vector, the car position is not
        env.rig.set_route(None)
        assert all(np.isnan(v) for v in env.rig.next_waypoint_delta())
        assert env.rig.car_position() == \
            pytest.approx([50.0 / 54.0, 0.0, 0.0])
        # no vehicle: the car position is None, the delta is a NaN vector
        env.rig.vehicle = None
        assert env.rig.car_position() is None
        assert all(np.isnan(v) for v in env.rig.next_waypoint_delta())
    finally:
        env.close()


def test_differential_angle():
    """_differential_angle is the rotation between consecutive segments: 0
    for a straight route, 180 for a U-turn, 0 for a degenerate segment."""
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv()
    try:
        straight = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)]
        assert env._differential_angle(straight, 1) == 0.0
        uturn = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        assert env._differential_angle(uturn, 1) == 180.0
        right = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)]
        assert env._differential_angle(right, 1) == 90.0
        # a zero-length segment is degenerate: 0.0
        degenerate = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
        assert env._differential_angle(degenerate, 1) == 0.0
    finally:
        env.close()


def test_ranked_goals_uses_road_distance(monkeypatch):
    """_ranked_goals ranks the candidate goals by road distance (the
    navigraph), not straight-line distance: a goal that is close in a
    straight line but far on the road ranks ahead of one that is far in a
    straight line but close on the road, so _plan_route always tries a far
    waypoint first."""
    from test_roads import _navigraph_data

    from beamng_tech_env.core.roads import Navigraph
    from beamng_tech_env.envs import beamng_tech as bt

    # the road runs A(0,0) -> B(100,0) -> C(90,10): C is 90.5 m from the
    # spawn in a straight line but 114 m on the road, so it ranks first
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "B"),
        ((100, 0, 0), (90, 10, 0), 3.5, "B", "C")]))
    env = bt.BeamNGTechEnv()
    try:
        env.driver.waypoints = {
            "a": SimpleNamespace(pos=(0.0, 0.0, 0.0)),   # the spawn
            "b": SimpleNamespace(pos=(100.0, 0.0, 0.0)),
            "c": SimpleNamespace(pos=(90.0, 10.0, 0.0)),
        }
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: nav)
        goals = env._ranked_goals((0.0, 0.0, 0.0), ["b", "c"])
        assert goals[0] == (90.0, 10.0, 0.0)
        assert goals[1] == (100.0, 0.0, 0.0)
    finally:
        env.close()


def test_ranked_goals_none_without_navigraph(monkeypatch):
    """_ranked_goals returns None when the navigraph is unavailable, so
    _plan_route falls back to random goals."""
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv()
    try:
        env.driver.waypoints = {
            "a": SimpleNamespace(pos=(0.0, 0.0, 0.0)),
            "b": SimpleNamespace(pos=(100.0, 0.0, 0.0)),
        }
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: None)
        assert env._ranked_goals((0.0, 0.0, 0.0), ["b"]) is None
    finally:
        env.close()


class _StubNav:
    """A navigraph stand-in for the goal ranking: every waypoint is the same
    distance away, so _ranked_goals returns the candidates in the order the
    waypoints were inserted (b, c, d...)."""

    _route_coords = np.zeros((1, 3))

    def road_distances(self, start, dir_mult=1.0):
        return np.zeros(1)

    def _nearest_node(self, pos):
        return 0


def test_next_goal_draws_a_random_goal(monkeypatch):
    """route_random picks the route goal from the ranked candidates instead of
    always the farthest one: every candidate can win, so consecutive episodes
    get different routes, while an env with route_random=False still plans to
    the farthest."""
    from beamng_tech_env.envs import beamng_tech as bt

    waypoints = {
        "a": SimpleNamespace(pos=(0.0, 0.0, 0.0)),   # the spawn
        "b": SimpleNamespace(pos=(3000.0, 0.0, 0.0)),
        "c": SimpleNamespace(pos=(2000.0, 0.0, 0.0)),
        "d": SimpleNamespace(pos=(1000.0, 0.0, 0.0)),
    }
    monkeypatch.setattr(bt, "get_navigraph",
                        lambda bng, refresh=False: _StubNav())

    drawn = set()
    for seed in range(12):
        env = bt.BeamNGTechEnv(route_random=True)
        try:
            env.driver.waypoints = waypoints
            env.np_random = np.random.default_rng(seed)
            drawn.add(env._next_goal(["b", "c", "d"], (0.0, 0.0, 0.0), []))
        finally:
            env.close()
    assert drawn != {(3000.0, 0.0, 0.0)}

    # the same env without route_random always takes the farthest candidate
    env = bt.BeamNGTechEnv(route_random=False)
    try:
        env.driver.waypoints = waypoints
        env.np_random = np.random.default_rng(1)
        assert env._next_goal(["b", "c", "d"], (0.0, 0.0, 0.0), []) == (
            3000.0, 0.0, 0.0)
        # a visited waypoint is still skipped, random or not
        env.route_random = True
        assert env._next_goal(["b", "c", "d"], (0.0, 0.0, 0.0),
                              [(3000.0, 0.0, 0.0)]) in {
            (2000.0, 0.0, 0.0), (1000.0, 0.0, 0.0)}
    finally:
        env.close()


def test_plan_route_chains_short_legs(monkeypatch):
    """A leg shorter than ROUTE_MIN_LENGTH is kept and the search continues from
    its destination: the legs join into one route that grows until a full
    60 s episode cannot traverse it (the tail after the start skip is at least
    ROUTE_MIN_LENGTH)."""
    from beamng_tech_env.core.constants import ROUTE_MIN_LENGTH, ROUTE_SKIP_WAYPOINTS
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv(route_random=False)
    try:
        env.np_random = np.random.default_rng(0)
        env.driver.waypoints = {
            "a": SimpleNamespace(pos=(0.0, 0.0, 0.0)),
            "b": SimpleNamespace(pos=(1000.0, 0.0, 0.0)),
            "c": SimpleNamespace(pos=(2000.0, 0.0, 0.0)),
            "d": SimpleNamespace(pos=(3000.0, 0.0, 0.0)),
        }
        env.key = "a"
        calls = {"n": 0}

        def fake_plan(bng, nav, start, end):
            calls["n"] += 1   # 1000 m straight legs
            pts = [(start[0] + (end[0] - start[0]) * i / 10.0, 0.0, 0.0)
                   for i in range(11)]
            return Route.from_points(None, start, pts, end)

        monkeypatch.setattr(bt, "plan_route_game", fake_plan)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: _StubNav())
        env._plan_route((0.0, 0.0, 0.0))
        # 1000 m, then 2000 m: both too short, the third leg (searched from the
        # previous goal) makes the chain long enough
        assert calls["n"] == 3
        assert env.rig.route.length == pytest.approx(3000.0)
        assert env._route_goal == (3000.0, 0.0, 0.0)
        assert env.rig.route.tail(ROUTE_SKIP_WAYPOINTS).length >= ROUTE_MIN_LENGTH
    finally:
        env.close()


def test_plan_route_keeps_chain_when_continuation_fails(monkeypatch):
    """When the chain cannot be continued (no path from its destination), the
    legs already joined are kept (a short route still works - the episode just
    ends at the goal) rather than raising."""
    from beamng_tech_env.core.constants import ROUTE_PLAN_ATTEMPTS
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv()
    try:
        env.np_random = np.random.default_rng(0)
        env.driver.waypoints = {
            "a": SimpleNamespace(pos=(0.0, 0.0, 0.0)),
            "b": SimpleNamespace(pos=(1000.0, 0.0, 0.0)),
            "c": SimpleNamespace(pos=(2000.0, 0.0, 0.0)),
        }
        env.key = "a"
        calls = {"n": 0}

        def fake_plan(bng, nav, start, end):
            calls["n"] += 1
            if calls["n"] > 2:   # the game finds no path from the chain's end
                return None
            pts = [(start[0] + (end[0] - start[0]) * i / 10.0, 0.0, 0.0)
                   for i in range(11)]
            return Route.from_points(None, start, pts, end)

        monkeypatch.setattr(bt, "plan_route_game", fake_plan)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: _StubNav())
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        env._plan_route((0.0, 0.0, 0.0))
        assert calls["n"] == ROUTE_PLAN_ATTEMPTS
        assert env.rig.route.length == pytest.approx(2000.0)
    finally:
        env.close()


def test_plan_route_no_path_raises(monkeypatch):
    """When every attempt finds no path, _plan_route raises
    _RoutePlanningFailed (the reset re-runs once) and the rig has no
    route."""
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv()
    try:
        env.np_random = np.random.default_rng(0)
        env.driver.waypoints = {
            "a": SimpleNamespace(pos=(0.0, 0.0, 0.0)),
            "b": SimpleNamespace(pos=(1000.0, 0.0, 0.0)),
        }
        env.key = "a"
        monkeypatch.setattr(bt, "plan_route_game", lambda *a, **k: None)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: None)
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        with pytest.raises(bt._RoutePlanningFailed):
            env._plan_route((0.0, 0.0, 0.0))
        assert env.rig.route is None
        assert env._route_goal is None
    finally:
        env.close()


def test_quat_from_dir_up_faces_direction():
    """_quat_from_dir_up builds the add_vehicle convention (rows [left, back,
    up], forward = -row 1; the rpl / vehicle-frame convention) that
    scenario.add_vehicle expects, so rpl.quat_to_axes of the result is the
    (forward, left, up) frame the car faces, for any heading - this is what
    makes add_vehicle place the car facing the requested direction (the
    game's handleSpawnVehicle applies quat(-y, x, w, -z) internally to
    reach the engine object frame)."""
    from beamng_tech_env.core.rpl import _quat_from_dir_up, quat_to_axes

    up = (0.0, 0.0, 1.0)
    for th in (0.0, 45.0, 90.0, 180.0, -135.0):
        d = (np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th)), 0.0)
        q = _quat_from_dir_up(d, up)
        fwd, left, u = quat_to_axes(q)
        assert np.allclose(fwd, d, atol=1e-6)
        assert np.allclose(left, np.cross(up, d), atol=1e-6)
        assert np.allclose(u, up, atol=1e-6)
    # facing -Y is the identity in the add_vehicle convention (forward =
    # -row 1 = -Y); facing +Y is a 180 deg turn about the vertical
    q = _quat_from_dir_up((0.0, -1.0, 0.0), up)
    assert q == (0.0, 0.0, 0.0, 1.0)
    q = _quat_from_dir_up((0.0, 1.0, 0.0), up)
    assert q == (0.0, 0.0, 1.0, 0.0)


def test_compute_reward_signed_waypoint_delta():
    """The distance reward is a signed delta on the arc-length progress along
    the route: positive when the car advances forward along it, negative when
    it moves backward (clamped to the distance travelled in the step), 0.0
    when either side has no route (NaN). Forward progress is additionally
    capped at the distance one step covers at the speed cap (default 50 kph),
    so driving faster stops paying."""
    from beamng_tech_env.core.constants import DISTANCE_REWARD_MAX_DELTA, WAYPOINT_RATE

    env = BeamNGBaseEnv()
    try:
        def step(distance, prev_prog, curr_prog):
            env.current.update(distance=distance, score=0.0, damage=0.0,
                               route_progress=curr_prog, on_road=True,
                               reversing=False)
            env.previous.update(route_progress=prev_prog, score=0.0,
                                damage=0.0)
            return env._compute_reward()

        # advancing below the cap (0.5 m in a step is 36 kph) is credited in full
        total, comps = step(0.5, 10.0, 10.5)
        assert comps["wp_delta"] == 0.5
        assert comps["distance_reward"] == WAYPOINT_RATE * 0.5
        assert total == WAYPOINT_RATE * 0.5
        # 1 m in a step is 72 kph, so the credit stops at the cap
        total, comps = step(1.0, 10.0, 11.0)
        assert comps["wp_delta"] == DISTANCE_REWARD_MAX_DELTA
        assert comps["distance_reward"] == WAYPOINT_RATE * DISTANCE_REWARD_MAX_DELTA
        assert total == WAYPOINT_RATE * DISTANCE_REWARD_MAX_DELTA
        # moving backward: negative, and the cap does not soften it
        total, comps = step(1.0, 11.0, 10.0)
        assert comps["wp_delta"] == -1.0
        assert total == -WAYPOINT_RATE
        # an off-route progress jump (18 m forward but only 1 m travelled) is
        # clamped to the distance travelled in the step, then capped
        total, comps = step(1.0, 1.0, 19.0)
        assert comps["wp_delta"] == DISTANCE_REWARD_MAX_DELTA
        assert total == WAYPOINT_RATE * DISTANCE_REWARD_MAX_DELTA
        # no route on either side (NaN): the delta is 0.0
        total, comps = step(1.0, float("nan"), float("nan"))
        assert comps["wp_delta"] == 0.0
        assert total == 0.0
    finally:
        env.close()


def test_compute_reward_distance_cap_can_be_disabled():
    """An env built with the cap at 0 credits route progress without limit."""
    from beamng_tech_env.core.constants import WAYPOINT_RATE

    env = BeamNGBaseEnv(distance_cap_kmh=0.0)
    try:
        env.current.update(distance=5.0, score=0.0, damage=0.0,
                           route_progress=15.0, on_road=True, reversing=False)
        env.previous.update(route_progress=10.0, score=0.0, damage=0.0)
        total, comps = env._compute_reward()
        assert comps["wp_delta"] == 5.0
        assert total == WAYPOINT_RATE * 5.0
    finally:
        env.close()


def test_compute_reward_off_route():
    """A step where no perpendicular through the car meets the route (the car
    past either end of it, or outside the corridor) earns nothing but the
    damage penalty. A route-less episode is not off the route, so its drift
    reward is unaffected."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]))

        def step(prog, prev_prog, score, damage):
            env.current.update(distance=5.0, score=score, damage=damage,
                               route_progress=prog, attack_angle=0.0,
                               on_road=True, reversing=False)
            env.previous.update(route_progress=prev_prog, score=0.0,
                                damage=0.0, attack_angle=0.0)
            return env._compute_reward()

        # drifting hard while off the route: nothing is credited
        total, comps = step(float("nan"), 10.0, 200.0, 0.0)
        assert comps["off_route"] is True
        assert comps["drift_reward"] == 0.0
        assert comps["distance_reward"] == 0.0
        assert total == 0.0
        # the damage penalty still applies
        total, comps = step(float("nan"), 10.0, 200.0, 100.0)
        assert total == pytest.approx(-0.5)
        # back on the route, the drift pays again
        total, comps = step(11.0, 10.0, 200.0, 0.0)
        assert comps["off_route"] is False
        assert total > 0.0
        # no route at all: the episode is not off route, so the drift pays
        env.rig.set_route(None)
        total, comps = step(float("nan"), float("nan"), 200.0, 0.0)
        assert comps["off_route"] is False
        assert total > 0.0
    finally:
        env.close()


def test_off_route_flags_the_episode_end():
    """The env's off-route test, the one the reward and the truncation share:
    NaN strict progress while a route exists means no perpendicular through the
    car meets the route, so the car has left it; an episode with no route is
    never off route."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]))
        env.current["route_progress"] = 10.0
        assert env._off_route() is False
        env.current["route_progress"] = float("nan")
        assert env._off_route() is True
        env.rig.set_route(None)
        assert env._off_route() is False
    finally:
        env.close()


def test_route_progress_follows_the_stretch_the_car_is_on():
    """The step's route progress and attack angle are measured near the
    previous step's progress, not at the globally nearest route point: a route
    that comes back close to a stretch it drove long ago would otherwise put
    the car a kilometre into its own route and measure the attack angle against
    the wrong part of it."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        # a hairpin: out 300 m, back 300 m, the return leg 4 m from the start
        route = Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (300.0, 0.0, 0.0),
                   (300.0, 4.0, 0.0), (0.0, 4.0, 0.0)])
        env.rig.set_route(route)
        env.rig.vehicle = env.ego = _fake_ego(pos=(0.0, 3.0, 0.0))
        env._progress_s = 0.0
        env._update_reward_state()
        # the globally nearest route point is the return leg, 604 m in
        assert route.progress_on_route((0.0, 3.0, 0.0)) == pytest.approx(604.0)
        # anchored on the start of the episode, the car is at the beginning
        assert env.current["route_progress"] == pytest.approx(0.0)
        # and the attack angle is against the leg it is on (facing along it)
        assert env.current["attack_angle"] == pytest.approx(0.0, abs=1e-6)
        assert env._progress_s == pytest.approx(0.0)
        # driving forward carries the anchor along
        env.ego.state["pos"] = [10.0, 3.0, 0.0]
        env._update_reward_state()
        assert env.current["route_progress"] == pytest.approx(10.0)
    finally:
        env.close()


def test_reversing_reward_is_the_alignment_gain():
    """While reversing, the reward is the gain in alignment with the route
    centerline (the attack angle's magnitude closing), not the drift/distance
    formula; the damage penalty and the off-road multiplier still apply, a step
    that swings further away is punished, and the per-step gain is capped."""
    env = BeamNGBaseEnv()
    try:
        def step(prev_angle, curr_angle, reversing, dmg_delta=0.0,
                 on_road=True, distance=1.0):
            # a drifting car that also advances along the route, so the usual
            # terms are clearly nonzero and their absence is visible
            env.current.update(distance=distance, score=200.0, damage=dmg_delta,
                               route_progress=11.0, on_road=on_road,
                               reversing=reversing, attack_angle=curr_angle)
            env.previous.update(route_progress=10.0, score=100.0,
                                damage=0.0, attack_angle=prev_angle)
            return env._compute_reward()

        # rotating back toward the centerline: 120 deg -> 80 deg
        total, comps = step(120.0, 80.0, reversing=True)
        assert comps["attack_delta"] == pytest.approx(40.0)
        assert comps["align_reward"] == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        assert comps["drift_reward"] > 0.0
        assert comps["distance_reward"] > 0.0
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        # the sign of the attack angle does not matter, only its magnitude
        total, comps = step(-120.0, -80.0, reversing=True)
        assert comps["attack_delta"] == pytest.approx(40.0)
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        # swinging further away is punished (a potential difference, so
        # oscillating around the centerline nets out)
        total, comps = step(80.0, 120.0, reversing=True)
        assert comps["attack_delta"] == pytest.approx(-40.0)
        assert total == pytest.approx(-ALIGN_REWARD_RATE * 40.0)
        # a tangent flip at a junction can swing the angle nearly 180 deg in one
        # step; only ALIGN_REWARD_MAX_DELTA of it is paid
        total, comps = step(175.0, 0.0, reversing=True)
        assert comps["attack_delta"] == ALIGN_REWARD_MAX_DELTA
        assert total == pytest.approx(ALIGN_REWARD_RATE * ALIGN_REWARD_MAX_DELTA)
        # damage still counts while reversing
        total, comps = step(120.0, 80.0, reversing=True, dmg_delta=200.0)
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0 - 1.0)
        # a repair (damage going down) is not a bonus
        total, comps = step(120.0, 80.0, reversing=True, dmg_delta=-2000.0)
        assert comps["dmg_reward"] == 0.0
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        # off-road reversing scales the alignment gain down
        total, comps = step(120.0, 80.0, reversing=True, on_road=False)
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0 * OFFROAD_REWARD_MULT)
        # no route (NaN attack angle): no alignment reward
        total, comps = step(float("nan"), 70.0, reversing=True)
        assert comps["attack_delta"] == 0.0
        assert total == 0.0
        # not reversing: the usual formula, alignment ignored
        total, comps = step(120.0, 80.0, reversing=False)
        assert comps["align_reward"] == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        assert total == pytest.approx(comps["drift_reward"] + comps["distance_reward"])
    finally:
        env.close()


def test_reward_floor_truncates_an_idle_episode():
    """The reward window cuts an episode once every step of it has earned less
    than REWARD_MIN_PER_STEP: a stopped car earns nothing, so the floor trips as
    soon as the window is full, and driving along the route lifts the mean back
    over it as the window slides."""
    from beamng_tech_env.core.constants import (
        FPS,
        REWARD_MIN_PER_STEP,
        REWARD_WINDOW_SECONDS,
        WAYPOINT_RATE,
    )

    env = BeamNGBaseEnv()
    try:
        window = int(REWARD_WINDOW_SECONDS * FPS)
        assert env._reward_window.maxlen == window

        def step(distance):
            env.current.update(distance=distance, score=0.0, damage=0.0,
                               route_progress=10.0 + distance, on_road=True,
                               reversing=False)
            env.previous.update(route_progress=10.0, score=0.0, damage=0.0)
            return env._compute_reward()[0]

        # an idle car: nothing earned, but the episode is not judged until the
        # whole window has been observed
        for _ in range(window - 1):
            assert step(0.0) == 0.0
        assert env._low_reward() is False
        step(0.0)
        assert env._low_reward() is True

        # driving 0.5 m per step (36 kph) pays WAYPOINT_RATE * 0.5 per step: the
        # floor clears once enough of the window is good
        needed = int(REWARD_MIN_PER_STEP * window / (WAYPOINT_RATE * 0.5)) + 1
        for _ in range(needed):
            step(0.5)
        assert env._low_reward() is False
    finally:
        env.close()


def test_reward_window_resets_with_the_episode():
    """A new episode is judged on its own steps: _finish_reset empties the
    reward window, so the previous episode's idle seconds do not truncate the
    fresh spawn at its first step."""
    from beamng_tech_env.core.constants import FPS, REWARD_WINDOW_SECONDS

    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        for _ in range(int(REWARD_WINDOW_SECONDS * FPS)):
            env.current.update(distance=0.0, score=0.0, damage=0.0,
                               route_progress=float("nan"), on_road=True,
                               reversing=False)
            env.previous.update(route_progress=float("nan"), score=0.0,
                                damage=0.0)
            env._compute_reward()
        assert env._low_reward() is True
        env.rig.get_obs = lambda: {"bev": np.zeros((1, BEV_N, BEV_N), np.uint8)}
        env._finish_reset()
        assert env._reward_window_sum == 0.0
        assert env._low_reward() is False
    finally:
        env.close()


def test_idle_spawn_chance_is_a_configurable_probability():
    """The chance an idle-truncated episode gives up its respawn pose comes
    from the env constructor and is clamped to a legal probability, so a run
    can turn the spawn change off (0) or force it (1)."""
    from beamng_tech_env.core.constants import IDLE_SPAWN_CHANGE_CHANCE

    for value, expected in ((None, IDLE_SPAWN_CHANGE_CHANCE), (0.0, 0.0),
                            (1.0, 1.0), (2.0, 1.0), (-1.0, 0.0)):
        env = BeamNGBaseEnv(idle_spawn_chance=value)
        try:
            assert env.idle_spawn_chance == expected
        finally:
            env.close()


def test_idle_spawn_change_follows_the_chance():
    """0 never changes the spawn, 1 always, and a middling value rolls about
    that often - the checkpoint drop is a probability, not a certainty."""
    env = BeamNGBaseEnv(idle_spawn_chance=0.0)
    try:
        assert not any(env._change_spawn_on_idle() for _ in range(100))
        env.idle_spawn_chance = 1.0
        assert all(env._change_spawn_on_idle() for _ in range(100))
        env.idle_spawn_chance = 0.5
        fraction = sum(env._change_spawn_on_idle() for _ in range(2000)) / 2000
        assert 0.4 < fraction < 0.6
    finally:
        env.close()


def test_first_steps_after_a_spawn_cannot_reward_negatively():
    """The spawn grace floors the step total at 0.0 for SPAWN_GRACE_STEPS, so
    an episode never opens on a loss; once the window closes a backward step is
    charged normally, and a forward step during the grace is unaffected."""
    from beamng_tech_env.core.constants import SPAWN_GRACE_STEPS

    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego()
        for step in (1, SPAWN_GRACE_STEPS):
            env.current.update(distance=1.0, score=0.0, damage=0.0,
                               route_progress=0.0, on_road=True,
                               reversing=False)
            env.previous.update(route_progress=1.0, score=0.0, damage=0.0)
            env._steps_since_reset = step
            total, comps = env._compute_reward()
            assert total == 0.0 and comps["spawn_grace"] is True

        # a forward step inside the grace still earns its reward
        env.current.update(distance=1.0, score=0.0, damage=0.0,
                           route_progress=1.0, on_road=True, reversing=False)
        env.previous.update(route_progress=0.0, score=0.0, damage=0.0)
        env._steps_since_reset = SPAWN_GRACE_STEPS
        total, comps = env._compute_reward()
        assert total > 0.0 and comps["spawn_grace"] is True

        # past the grace the same backward step is charged
        env.current.update(distance=1.0, score=0.0, damage=0.0,
                           route_progress=0.0, on_road=True, reversing=False)
        env.previous.update(route_progress=1.0, score=0.0, damage=0.0)
        env._steps_since_reset = SPAWN_GRACE_STEPS + 1
        total, comps = env._compute_reward()
        assert total < 0.0 and comps["spawn_grace"] is False
    finally:
        env.close()
