"""Tests for the shared env bookkeeping (no game needed).

The base env is constructed directly with a fake ego (sensors + state), so
the reward-state logic - in particular the spawn damage check that
invalidates the saved spawn point - runs without launching BeamNG.drive.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    ALIGN_REWARD_MAX_DELTA,
    ALIGN_REWARD_RATE,
    BEV_N,
    CENTERLINE_CORRIDOR,
    CHECKPOINT_DAMAGE,
    DAMAGE_HIT_DELTA,
    DRIFT_CORRIDOR,
    DRIFT_REWARD_MAX,
    IDEAL_SPEED_MAX_KPH,
    OFFROAD_REWARD_MULT,
    REVERSE_PROGRESS_MULT,
    SPAWN_DAMAGE_STEPS,
    SPEED_REWARD_MAX,
    SPEED_TOLERANCE,
    TURN_AHEAD_M,
    WAYPOINT_RATE,
)
from beamng_tech_env.envs.base import BeamNGBaseEnv


def _fake_ego(damage=0.0, pos=(0.0, 0.0, 5.0), electrics=None):
    """A stand-in for the ego vehicle: a State sensor snapshot, the Damage sensor
    and optionally the electrics, the sensors _update_reward_state reads."""
    return SimpleNamespace(
        state={
            "pos": list(pos),
            "vel": [0.0, 0.0, 0.0],
            "dir": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "time": 0.0,
        },
        sensors={"damage": {"damage": damage}, "electrics": electrics},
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


def test_an_agent_off_the_road_ends_the_episode():
    """A car that stays off the road it is meant to drive for
    OFFROAD_TERMINATION_STEPS steps in a row is a failure: the episode ends, and
    the pose is not kept as a respawn point."""
    from beamng_tech_env.core.constants import OFFROAD_TERMINATION_STEPS
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]))
        env.ego = _fake_ego(pos=(50.0, 8.0, 5.0))   # 8 m past the road's edge
        env.rig.vehicle = env.ego
        for _ in range(OFFROAD_TERMINATION_STEPS - 1):
            env._update_reward_state()
            assert env._off_road() is False
        env._update_reward_state()
        assert env._off_road() is True
        failed, reason = env._check_failure()
        assert failed and "off the road" in reason
        assert env._checkpoint is None

        # a step back on the road clears the streak, so a dip ends nothing
        env.ego = _fake_ego(pos=(50.0, 1.0, 5.0))
        env.rig.vehicle = env.ego
        env._update_reward_state()
        assert env._off_road() is False
        assert env._check_failure() == (False, "")
    finally:
        env.close()


def test_a_human_driving_off_the_road_is_not_cut_off():
    """Recordings are not held to the road the way a policy is (the same way they
    are exempt from the centerline corridor), so a human off the road keeps its
    episode and its respawn pose."""
    from beamng_tech_env.core.constants import OFFROAD_TERMINATION_STEPS
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv(human_mode=True)
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]))
        env.ego = _fake_ego(pos=(50.0, 8.0, 5.0))
        env.rig.vehicle = env.ego
        env._checkpoint = ((50.0, 8.0, 5.0), (1.0, 0.0, 0.0, 0.0))
        for _ in range(OFFROAD_TERMINATION_STEPS):
            env._update_reward_state()
        assert env._off_road() is False
        assert env._checkpoint is not None
    finally:
        env.close()


def test_off_the_road_can_be_tolerated():
    """With the off-road termination flag off, a car that leaves the road band
    keeps driving: the episode is not a failure, but the pose is still no good to
    respawn into and the centerline failure is untouched."""
    from beamng_tech_env.core.constants import OFFROAD_TERMINATION_STEPS
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv(off_road_termination=False)
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]))
        env.ego = _fake_ego(pos=(50.0, 8.0, 5.0))   # 8 m past the road's edge
        env.rig.vehicle = env.ego
        for _ in range(OFFROAD_TERMINATION_STEPS):
            env._update_reward_state()
        assert env._off_road() is True
        assert env._check_failure() == (False, "")
        assert env._checkpoint is None

        # damage still ends the episode with the flag off
        env.ego = _fake_ego(pos=(50.0, 8.0, 5.0), damage=12.0)
        env.rig.vehicle = env.ego
        env._update_reward_state()
        failed, reason = env._check_failure()
        assert failed and "damage" in reason
    finally:
        env.close()


def test_the_spawn_is_moved_down_its_route():
    """The spawn is moved along the route rather than dropped on its first point:
    the route's road surface starts there, so a car exactly on it has nothing
    behind it and gravity alone can slide it off the edge in one step, resetting
    the episode before the car has done anything. A planned route gets that road
    from the skip that cuts its opening; a walked route is driven whole, so it is
    advanced along instead."""
    from beamng_tech_env.core.constants import SPAWN_ROUTE_OFFSET_M
    from beamng_tech_env.core.rig import VehicleRig
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    rig = VehicleRig()
    rig.set_route(Route.from_geometry(
        None, [(x, 0.0, 0.0) for x in range(21)]))
    env = object.__new__(BeamNGTechEnv)
    env.rig = rig
    env._route_sections = []
    env._spawn_arc = None

    spawn = env._spawn_on_route((0.0, 0.0, 0.6))
    assert spawn[0] == pytest.approx(SPAWN_ROUTE_OFFSET_M)
    assert spawn[1] == pytest.approx(0.0)
    assert spawn[2] == pytest.approx(0.0)  # the route's height, not the pin's

    surface = rig.route.road_surface()
    assert not surface.contains((-1.0, 0.0, 0.0))     # behind the route's start
    assert surface.contains((spawn[0] - 0.5, 0.0, 0.0))  # road to slide back onto

    # a walked route has no cut opening, so the car is placed further along it,
    # with the road it walked still under and behind it
    env._route_sections = [(10.0, (10.0, 0.0, 0.0)), (20.0, (20.0, 0.0, 0.0))]
    env._spawn_arc = 10.0
    spawn = env._spawn_on_route((0.0, 0.0, 0.6))
    assert spawn[0] == pytest.approx(10.0)
    assert surface.contains((spawn[0] - 1.0, 0.0, 0.0))
    assert not surface.contains((spawn[0] - 10.0 - 1.0, 0.0, 0.0))

    # the advance never leaves less than a metre of route behind the car
    env._spawn_arc = 0.0
    spawn = env._spawn_on_route((0.0, 0.0, 0.6))
    assert spawn[0] == pytest.approx(SPAWN_ROUTE_OFFSET_M)

    # with no route there is nothing to move along: the pose is kept
    bare = object.__new__(BeamNGTechEnv)
    bare.rig = VehicleRig()
    assert bare._spawn_on_route((3.0, 4.0, 5.0)) == (3.0, 4.0, 5.0)


def test_a_walked_spawn_skips_the_section_it_starts_on():
    """A spawn pin sits part way along a road section rather than on a graph node,
    so the walk's opening leg is a straight line from it to the junction the walk
    turns at - road only at its ends. The car is dropped at the junction where that
    section ends and the next one begins, never part way down that line, so it is
    always on a road instead of in the yard beside one."""
    from test_roads import _grid_nav, _navigraph_data

    from beamng_tech_env.core.constants import ROUTE_WALK_SPAWN_OFFSET_M
    from beamng_tech_env.core.roads import Navigraph
    from beamng_tech_env.envs import beamng_tech as bt

    # the pin's street meets the network only at a junction of a road crossing it
    # 124 m away, so the opening leg is open ground
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (300, 0, 0), 2.0, "A", "B"),
        ((120, 120, 0), (120, 420, 0), 2.0, "C", "D"),
        ((120, 420, 0), (120, 720, 0), 2.0, "D", "E"),
        ((120, 720, 0), (120, 1020, 0), 2.0, "E", "F")]))
    env = bt.BeamNGTechEnv(route_walk=True)
    try:
        env.np_random = np.random.default_rng(2)
        env._plan_walk_route((150.0, 0.0, 0.0), nav)
        assert env._spawn_arc == pytest.approx(env._route_sections[0][0])
        point = env.rig.route.point_at(env._spawn_arc)
        assert nav.is_on_road(point)
        assert not nav.on_segment(point, nav.nearest_segment((150.0, 0.0, 0.0)))
    finally:
        env.close()

    # a pin part way along a street that runs on past its first junction is still
    # dropped at the end of the section it sits on
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (200, 0, 0), 4.0, "A", "B"),
        ((200, 0, 0), (400, 0, 0), 4.0, "B", "C"),
        ((400, 0, 0), (600, 0, 0), 4.0, "C", "D"),
        ((600, 0, 0), (600, 200, 0), 4.0, "D", "E"),
        ((600, 200, 0), (600, 400, 0), 4.0, "E", "F")]))
    env = bt.BeamNGTechEnv(route_walk=True)
    try:
        env.np_random = np.random.default_rng(3)
        env._plan_walk_route((100.0, 0.0, 0.0), nav)
        assert env._spawn_arc == pytest.approx(100.0)
        assert env._route_sections[0][1] == (200.0, 0.0, 0.0)
    finally:
        env.close()

    # a walk that never leaves its opening section is one straight stretch of road,
    # so the car only moves a few metres along it
    nav = Navigraph(_navigraph_data([((0, 0, 0), (700, 0, 0), 4.0, "A", "B")]))
    env = bt.BeamNGTechEnv(route_walk=True)
    try:
        env.np_random = np.random.default_rng(4)
        env._plan_walk_route((100.0, 0.0, 0.0), nav)
        assert env._spawn_arc == pytest.approx(ROUTE_WALK_SPAWN_OFFSET_M)
    finally:
        env.close()

    # a pin on a grid road lands on the junction its own section ends at
    env = bt.BeamNGTechEnv(route_walk=True)
    try:
        env.np_random = np.random.default_rng(5)
        nav = _grid_nav()
        env._plan_walk_route((25.0, 0.0, 0.0), nav)
        assert env._spawn_arc == pytest.approx(env._route_sections[0][0])
        assert nav.is_on_road(env.rig.route.point_at(env._spawn_arc))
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
        # a spawn advanced down the route faces along it where it sits, not along
        # the route's opening: at 110 m of arc the car is at node J, on the stretch
        # running +Y
        env._spawn_arc = 110.0
        q = env._orient_to_route(route.point_at(110.0), pose_a)
        fwd, _, _ = quat_to_axes(q)
        assert np.allclose(fwd, [0.0, 1.0, 0.0], atol=1e-6)
        env._spawn_arc = None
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


def test_a_walked_route_is_shown_a_stretch_at_a_time(monkeypatch):
    """A walked route is handed to the game a stretch at a time: the car's
    progress along the route decides which section it has finished, and the road
    ahead of it is what gets displayed, pinned to the junctions the walk passed
    through so the game draws the road walked instead of pathfinding its own.
    A single section is only a couple of seconds of driving at speed, so the
    display reaches well ahead of the car."""
    from test_roads import _grid_nav

    from beamng_tech_env.core.constants import ROUTE_DISPLAY_LOOKAHEAD_M
    from beamng_tech_env.envs import beamng_tech as env_module
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    nav = _grid_nav()
    env = BeamNGTechEnv(route_walk=True)
    shown = []
    monkeypatch.setattr(
        env_module, "display_route_game",
        lambda _bng, goal, through=(), decal_distance=None, decal_blend=None:
        shown.append((tuple(goal), [tuple(p) for p in through])))
    try:
        env._plan_walk_route((0.0, 0.0, 0.0), nav)
        sections = env._route_sections
        assert len(sections) > 10, "the grid walk should be cut into sections"

        # at the spawn the stretch ahead is shown, not just the first section
        env._show_route_in_game()
        end = max(i for i, (arc, _p) in enumerate(sections)
                  if arc <= ROUTE_DISPLAY_LOOKAHEAD_M)
        goal, through = shown[-1]
        assert goal == sections[end][1]
        assert through == [p for _arc, p in sections[:end + 1]]

        # the car has not finished the section it started on: nothing new shown
        env.current = {"route_progress": 10.0}
        env._advance_route_sections()
        assert env._section_shown == 0
        assert len(shown) == 1

        # the car is past the end of the first section: the stretch ahead of it
        # is shown, again pinned to the junctions walked
        env.current = {"route_progress": sections[0][0] + 1.0}
        env._advance_route_sections()
        assert env._section_shown == 1
        goal, through = shown[-1]
        assert goal == sections[end + 1][1]
        assert through == [p for _arc, p in sections[1:end + 2]]

        # progress the game has not worked out yet leaves the display alone
        env.current = {"route_progress": float("nan")}
        env._advance_route_sections()
        assert env._section_shown == 1
        assert len(shown) == 2

        # the last stretch stays shown once reached, even if the car ran past
        # several of its ends in one step
        env.current = {"route_progress": env.rig.route.length}
        env._advance_route_sections()
        assert env._section_shown == len(sections) - 1
        assert shown[-1][0] == sections[-1][1]
        assert shown[-1][1] == [sections[-1][1]]
        # a route the game planned has no sections, so nothing is refreshed
        env._route_sections = []
        env._section_shown = 0
        env.current = {"route_progress": 1000.0}
        env._advance_route_sections()
        assert len(shown) == 3
    finally:
        env.close()


def test_a_long_display_stretch_is_cut_to_workable_junctions():
    """Roads cut into very short sections would hand the game's route planner a
    very long chain of pinned junctions; the stretch is cut short instead of
    thinned, so every junction on the part shown is still pinned."""
    from beamng_tech_env.core.constants import (
        ROUTE_DISPLAY_LOOKAHEAD_M,
        ROUTE_DISPLAY_MAX_WAYPOINTS,
    )
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv(route_walk=True)
    try:
        env._route_sections = [(10.0 * i, (10.0 * i, 0.0, 0.0))
                               for i in range(1, 101)]
        env._section_shown = 0
        end, points = env._display_window(0.0)
        assert end == ROUTE_DISPLAY_MAX_WAYPOINTS - 1
        assert len(points) == ROUTE_DISPLAY_MAX_WAYPOINTS
        assert points[0] == env._route_sections[0][1]
        assert points[-1] == env._route_sections[end][1]
        # nothing in the chain is skipped: the shown junctions are consecutive
        assert points == [p for _arc, p in env._route_sections[:end + 1]]
        # a stretch short enough to fit the cap reaches the whole lookahead
        env._route_sections = [(100.0 * i, (100.0 * i, 0.0, 0.0))
                               for i in range(1, 101)]
        end, points = env._display_window(0.0)
        assert end == int(ROUTE_DISPLAY_LOOKAHEAD_M / 100.0) - 1
        assert len(points) == end + 1
    finally:
        env.close()


def test_a_walked_route_is_driven_whole_from_its_spawn():
    """The route start skip cuts the opening of a planned route, but a walked
    route begins at the car, so cutting it would drop the very sections the walk
    took and the spawn would no longer sit on the route."""
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv(route_walk=True)
    env._route_sections = [(50.0, (50.0, 0.0, 0.0)), (100.0, (100.0, 0.0, 0.0))]
    try:
        spawn, skipped = env._apply_route_skip((0.0, 0.0, 0.0))
        assert not skipped
        assert spawn == (0.0, 0.0, 0.0)
    finally:
        env.close()


def test_leading_detour_reads_the_whole_route_for_a_double_back():
    """_leading_detour finds a fold anywhere in the route's opening stretch, not
    only between neighbouring gates: an out and back over the same ground is cut
    where the route comes back, a route that merely crosses its own path at a
    right angle is not a fold at all, and a fold beyond the cut limit leaves the
    opening whole."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv()
    try:
        # out 30 m, a hairpin, back 30 m over the same road, then off to the goal
        back = [(0.0, 0.0, 0.0), (-10.0, 0.0, 0.0), (-20.0, 0.0, 0.0),
                (-30.0, 0.0, 0.0), (-20.0, 0.0, 0.0), (-10.0, 0.0, 0.0),
                (0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)]
        route = Route.from_points(None, back[0], back, back[-1])
        assert route.overlaps()
        cut = env._leading_detour(route, 29)
        assert cut is not None
        assert route.tail(cut).overlaps() == []

        # a route that loops around a block and crosses its own path at a right
        # angle never ran over that ground in the same direction
        cross = [(0.0, 0.0, 0.0), (40.0, 0.0, 0.0), (40.0, 40.0, 0.0),
                 (0.0, 40.0, 0.0), (0.0, -20.0, 0.0)]
        route = Route.from_points(None, cross[0], cross, cross[-1])
        assert route.overlaps() == []
        assert env._leading_detour(route, 29) is None

        # the fold here is 300 m in: past ROUTE_SKIP_WAYPOINTS gates, so the
        # opening is driven whole rather than cut
        far = [(0.0, 0.0, 0.0), (400.0, 0.0, 0.0), (450.0, 0.0, 0.0),
               (400.0, 0.0, 0.0), (400.0, 60.0, 0.0)]
        route = Route.from_points(None, far[0], far, far[-1])
        assert route.overlaps()
        assert env._leading_detour(route, 29) is None
    finally:
        env.close()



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


def test_rig_turn_ahead_and_ideal_speed_read_the_route():
    """route_turn_ahead / ideal_speed: how sharply the stretch of centerline
    just ahead of the car bends, and the speed that bend asks for - both
    delegated to the route's dense centerline, so the observation channel and
    the reward's speed term see the same geometry."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(
            None, np.array([[x, 0.0, 0.0] for x in range(0, 301, 5)])))
        env.rig.vehicle = _fake_ego(pos=(50.0, 0.0, 0.0))
        assert env.rig.route_turn_ahead() == 0.0
        assert env.rig.ideal_speed() == IDEAL_SPEED_MAX_KPH

        # a 20 m radius quarter turn: the road turns by 10 / 20 rad over the
        # 10 m ahead of the car, and the corner asks for its cornering speed
        th = math.radians(90.0)
        t = np.linspace(0.0, th, 200)
        arc = np.column_stack([20.0 * np.sin(t), 20.0 * (1.0 - np.cos(t)),
                               np.zeros(200)])
        env.rig.set_route(Route.from_geometry(None, arc))
        env.rig.vehicle = _fake_ego(pos=tuple(arc[0]))
        assert env.rig.route_turn_ahead() == pytest.approx(
            math.degrees(TURN_AHEAD_M / 20.0), abs=0.5)
        # the mirrored arc bends the other way, so the turn is negative
        env.rig.set_route(Route.from_geometry(
            None, np.column_stack([arc[:, 0], -arc[:, 1], arc[:, 2]])))
        env.rig.vehicle = _fake_ego(pos=(0.0, 0.0, 0.0))
        assert env.rig.route_turn_ahead() == pytest.approx(
            -math.degrees(TURN_AHEAD_M / 20.0), abs=0.5)
        # no route: nothing to read
        env.rig.set_route(None)
        assert math.isnan(env.rig.route_turn_ahead())
        assert math.isnan(env.rig.ideal_speed())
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


def test_ranked_pins_use_road_distance():
    """_ranked_pins ranks the pins by road distance (the navigraph), not
    straight-line distance: the far end of a U is 100 m from the spawn in a
    straight line but 300 m on the road, so it heads the ranking, and pins on a
    segment the spawn cannot reach are not candidates at all."""
    from test_roads import _navigraph_data

    from beamng_tech_env.core.roads import Navigraph
    from beamng_tech_env.envs import beamng_tech as bt

    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "B"),
        ((100, 0, 0), (100, 100, 0), 3.5, "B", "C"),
        ((100, 100, 0), (0, 100, 0), 3.5, "C", "D"),
        # a segment that shares no node with the rest: unreachable
        ((0, 20, 0), (0, 80, 0), 3.5, "E", "F")]))
    env = bt.BeamNGTechEnv()
    try:
        ranked = env._ranked_pins(nav, (0.0, 0.0, 0.0))
        assert np.allclose(ranked[0], (0.0, 100.0, 0.0))
        assert len(ranked) == 15   # 18 pins, the 3 off-graph ones dropped
        assert not any(p[0] == 0.0 and 20.0 <= p[1] <= 80.0 for p in ranked)
    finally:
        env.close()


def test_ranked_pins_none_without_navigraph():
    """_ranked_pins has nothing to rank when the road network is unavailable,
    so _plan_route has no pin to plan toward."""
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv()
    try:
        assert env._ranked_pins(None, (0.0, 0.0, 0.0)) is None
    finally:
        env.close()


class _StubNav:
    """A road-network stand-in for route planning: ``count`` pins ``spacing``
    metres apart along a straight road, their road distance from any start being
    how far apart along it they sit."""

    def __init__(self, count=3, spacing=500.0):
        self._pins = np.array([(spacing * (i + 1), 0.0, 0.0)
                               for i in range(count)])
        self._pin_dir = np.tile([1.0, 0.0, 0.0], (count, 1))

    def route_pins(self):
        return self._pins

    def pin_road_distances(self, start, dir_mult=1.0):
        return np.abs(self._pins[:, 0] - float(start[0]))


def test_goal_pins_start_with_a_random_pin():
    """route_random begins the plan at a rank-weighted random pin instead of always
    the farthest one, so consecutive episodes get different routes, while an env
    with route_random=False starts at the farthest. Either way the rest of the
    ranked pins follow, so a route the planner cannot use is replaced by the next
    one without re-searching the network."""
    from beamng_tech_env.envs import beamng_tech as bt

    nav = _StubNav()

    drawn = set()
    for seed in range(12):
        env = bt.BeamNGTechEnv(route_random=True)
        try:
            env.np_random = np.random.default_rng(seed)
            drawn.add(env._goal_pins(nav, (0.0, 0.0, 0.0))[0])
        finally:
            env.close()
    assert drawn != {(1500.0, 0.0, 0.0)}

    # the same env without route_random always starts at the farthest pin
    env = bt.BeamNGTechEnv(route_random=False)
    try:
        env.np_random = np.random.default_rng(1)
        goals = env._goal_pins(nav, (0.0, 0.0, 0.0))
        assert goals[0] == (1500.0, 0.0, 0.0)
        assert sorted(goals) == [(500.0, 0.0, 0.0), (1000.0, 0.0, 0.0),
                                 (1500.0, 0.0, 0.0)]
    finally:
        env.close()


def test_spawn_pose_drops_a_pin_on_the_road():
    """The episode spawn is a pin dropped on the road network, facing along the
    road it landed on."""
    from test_roads import _navigraph_data

    from beamng_tech_env.core.roads import Navigraph
    from beamng_tech_env.core.rpl import quat_to_axes
    from beamng_tech_env.envs import beamng_tech as bt

    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (100, 100, 0), 4.0, "B", "C")]))
    env = bt.BeamNGTechEnv()
    try:
        env.np_random = np.random.default_rng(3)
        pos, quat, desc = env._spawn_pose(nav)
        assert desc.startswith("pin ")
        assert any(np.allclose(pos, p) for p in nav.route_pins())
        fwd, _left, up = quat_to_axes(quat)
        assert np.allclose(up, (0.0, 0.0, 1.0))
        # the two segments run along +X and +Y, so the car faces one of them
        assert any(np.allclose(fwd, d) for d in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    finally:
        env.close()


def test_spawn_pose_falls_back_to_scenario_waypoints():
    """With no road network to drop a pin on, the spawn comes from the level's
    scenario waypoints."""
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv()
    try:
        env.driver.waypoints = {
            "a": SimpleNamespace(pos=(1.0, 2.0, 3.0), rot=(0.0, 0.0, 0.0, 1.0)),
        }
        env.np_random = np.random.default_rng(0)
        pos, _quat, desc = env._spawn_pose(None)
        assert pos == (1.0, 2.0, 3.0)
        assert desc == "waypoint a"
        assert env.key == "a"
    finally:
        env.close()


def test_plan_route_plans_one_route_to_one_pin(monkeypatch):
    """A route is a single path, never a chain of legs: when the first pin's route
    is too short the planner does not join a leg onto it, it plans a whole new
    route to the next ranked pin, and keeps the longest of them when none is long
    enough."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv(route_random=False)
    try:
        env.np_random = np.random.default_rng(0)
        calls = {"n": 0}

        def fake_plan(bng, nav, start, end):
            calls["n"] += 1   # straight legs, 10 points along them
            pts = [(start[0] + (end[0] - start[0]) * i / 10.0, 0.0, 0.0)
                   for i in range(11)]
            return Route.from_points(None, start, pts, end)

        monkeypatch.setattr(bt, "plan_route_game", fake_plan)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: _StubNav())
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        env._plan_route((0.0, 0.0, 0.0))
        # 1500 m, then 1000 m, then 500 m: each pin gets its own plan, and the
        # longest of them is kept since none reaches ROUTE_MIN_LENGTH
        assert calls["n"] == 3
        assert env.rig.route.length == pytest.approx(1500.0)
        assert env._route_goal == (1500.0, 0.0, 0.0)
    finally:
        env.close()


def test_plan_route_trims_a_doubled_route_instead_of_planning_one(monkeypatch):
    """A route that runs back over ground it already drove is cut down to the
    stretch of it that does not, so the fold costs a few array operations instead
    of a whole new pathfinding round trip for the next ranked pin."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv(route_random=False)
    try:
        env.np_random = np.random.default_rng(0)
        calls = {"n": 0}

        def fake_plan(bng, nav, start, end):
            calls["n"] += 1
            if calls["n"] == 1:
                # 2 km along the road and 2 km back over the same ground
                pts = [(0.0, 0.0, 0.0), (2000.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
                return Route.from_points(None, start, pts, end)
            pts = [(start[0] + (end[0] - start[0]) * i / 10.0, 0.0, 0.0)
                   for i in range(11)]
            return Route.from_points(None, start, pts, end)

        monkeypatch.setattr(bt, "plan_route_game", fake_plan)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: _StubNav(3, 2000.0))
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        env._plan_route((0.0, 0.0, 0.0))
        route = env.rig.route
        assert calls["n"] == 1
        assert route.overlaps() == []
        # the doubled stretch is the 2 km out and back: the route is cut at its
        # front, keeping the 6010 m that run forward to the goal
        assert route.length == pytest.approx(6010.0)
        # the goal moves to the trimmed route's end, so the in-game display
        # matches the route the rig drives
        assert env._route_goal == tuple(route.waypoints[-1])
    finally:
        env.close()


def test_plan_route_keeps_the_least_doubled_route(monkeypatch):
    """When no ranked pin gives a route that trimming can make both clean and long
    enough, the one that doubles back least is used rather than failing: a route
    that retraces its own path still drives, the episode just has an ambiguous
    stretch in it."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv(route_random=False)
    try:
        env.np_random = np.random.default_rng(0)
        calls = {"n": 0}

        def fake_plan(bng, nav, start, end):
            calls["n"] += 1   # every route goes out and back over the same road
            out = [(start[0] + (end[0] - start[0]) * i / 10.0, 0.0, 0.0)
                   for i in range(11)]
            return Route.from_points(None, start, out, start)

        monkeypatch.setattr(bt, "plan_route_game", fake_plan)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: _StubNav(2, 800.0))
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        env._plan_route((0.0, 0.0, 0.0))
        # both routes fold over their whole length, so cutting either end leaves
        # less than ROUTE_MIN_LENGTH and neither can be trimmed
        assert calls["n"] == 2
        assert env.rig.route.overlaps()
        assert env._route_goal == (1600.0, 0.0, 0.0)
        assert env.rig.route.length == pytest.approx(3200.0)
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


def test_planning_gives_up_after_one_retry(monkeypatch):
    """A spawn with no route is retried once, then driven without one.

    The route is planned before the car is spawned, so a failure that aborts the
    reset halfway leaves a restarted scenario and no vehicle: the second failure
    is accepted where it happens, so the spawn still runs and the episode simply
    has no route."""
    from beamng_tech_env.envs import beamng_tech as bt

    env = bt.BeamNGTechEnv()
    try:
        env.np_random = np.random.default_rng(0)
        monkeypatch.setattr(bt, "plan_route_game", lambda *a, **k: None)
        monkeypatch.setattr(bt, "get_navigraph",
                            lambda bng, refresh=False: None)
        monkeypatch.setattr(bt.time, "sleep", lambda s: None)
        with pytest.raises(bt._RoutePlanningFailed):
            env._plan_route((0.0, 0.0, 0.0))
        env._route_rereset_pending = True
        env._plan_route((0.0, 0.0, 0.0))
        assert env.rig.route is None
        assert env._route_goal is None
    finally:
        env.close()


def test_a_walk_with_nowhere_to_walk_plans_a_route_with_the_game(monkeypatch):
    """A spawn whose best walk is a stub does not end up with no route at all:
    the game's planner is asked for one from that pin, and the route the previous
    episode left in the rig is replaced by it rather than cleared."""
    from beamng_tech_env.core.roads import Route
    from beamng_tech_env.envs import beamng_tech as bt

    class _StubWalkNav:
        def walk_route(self, start, length, rng=None):
            return [(0.0, 0.0, 0.0), (73.0, 0.0, 0.0)], [0.0, 73.0]

        def is_on_road(self, pos, tol=0.0, sel=None):
            return True

        def nearest_segment(self, pos):
            return 0

        def on_segment(self, pos, seg, tol=0.0):
            return True

    nav = _StubWalkNav()
    env = bt.BeamNGTechEnv(route_walk=True)
    planned = []

    def _fake_game_plan(spawn_pos, passed_nav=None):
        planned.append((spawn_pos, passed_nav))
        env.rig.set_route(Route.from_geometry(
            None, [(x, 0.0, 0.0) for x in range(21)]))
        env._route_goal = (20.0, 0.0, 0.0)

    network = [nav]
    monkeypatch.setattr(env, "_navigraph",
                        lambda refresh=False: network[-1])
    monkeypatch.setattr(env, "_plan_game_route", _fake_game_plan)
    try:
        env.rig.set_route(Route.from_points(None, (0.0, 0.0, 0.0),
                                           [(0.0, 0.0, 0.0), (800.0, 0.0, 0.0)],
                                           (800.0, 0.0, 0.0)))
        env._route_goal = (800.0, 0.0, 0.0)

        env._plan_route((0.0, 0.0, 0.0))
        assert planned == [((0.0, 0.0, 0.0), nav)]
        assert env.rig.route is not None
        assert env._route_goal == (20.0, 0.0, 0.0)
        # a walk long enough to be a route never reaches the game's planner
        planned.clear()
        class _LongWalkNav(_StubWalkNav):
            def walk_route(self, start, length, rng=None):
                return ([(0.0, 0.0, 0.0), (500.0, 0.0, 0.0),
                         (1000.0, 0.0, 0.0)], [0.0, 500.0, 1000.0])
        network.append(_LongWalkNav())
        env._plan_route((0.0, 0.0, 0.0))
        assert not planned
        assert env.rig.route.length >= 1000.0
    finally:
        env.close()


def test_a_spawn_without_a_route_keeps_its_pose():
    """With no route the spawn helpers leave the pin's own pose alone instead of
    moving or turning the car along a centerline that does not exist."""
    from beamng_tech_env.core.rpl import _quat_from_dir_up
    from beamng_tech_env.envs.beamng_tech import BeamNGTechEnv

    env = BeamNGTechEnv()
    try:
        quat = _quat_from_dir_up((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        spawn, skipped = env._apply_route_skip((10.0, 20.0, 3.0))
        assert not skipped
        assert spawn == (10.0, 20.0, 3.0)
        assert env._spawn_on_route(spawn) == spawn
        assert np.allclose(env._orient_to_route(spawn, quat), quat)
        env._show_route_in_game()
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


def test_centerline_corridor_fades_the_reward():
    """The drift, distance and alignment terms are scaled by how far inside the
    centerline corridor the car sits: the full reward on the centerline, half of
    it at half the corridor, nothing at its edge. The damage penalty is not
    faded - a crash costs the same wherever it happens - and a step with no
    measured distance (no route) is not faded at all."""
    from beamng_tech_env.core.reward import compute_reward, corridor_factor

    half = math.cos(math.pi / 4)
    assert corridor_factor(0.0) == 1.0
    assert corridor_factor(CENTERLINE_CORRIDOR / 2) == pytest.approx(half)
    assert corridor_factor(CENTERLINE_CORRIDOR) == pytest.approx(0.0)
    assert corridor_factor(50.0) == 0.0
    assert corridor_factor(None) == 1.0
    assert corridor_factor(float("nan")) == 1.0

    _, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5,
                              centerline_dist=CENTERLINE_CORRIDOR / 2)
    assert comps["centerline_dist"] == pytest.approx(CENTERLINE_CORRIDOR / 2)
    assert comps["corridor_factor"] == pytest.approx(half)
    # drifting is held to the tighter DRIFT_CORRIDOR, so half way through the
    # wider one the car is already too far off the line for its drift to pay
    assert comps["drift_corridor_factor"] == 0.0
    assert comps["drift_reward"] == 0.0
    assert comps["distance_reward"] == pytest.approx(WAYPOINT_RATE * 0.5 * half)
    # out of the corridor: nothing but the damage penalty is left
    total, comps = compute_reward(5.0, 200.0, 100.0,
                                  centerline_dist=CENTERLINE_CORRIDOR + 2.0)
    assert comps["drift_reward"] == 0.0
    assert total == pytest.approx(-0.5)
    # no centerline measured (no route): the reward is not faded
    total, comps = compute_reward(5.0, 200.0, 0.0)
    assert comps["corridor_factor"] == 1.0
    assert comps["drift_corridor_factor"] == 1.0
    assert total == pytest.approx(DRIFT_REWARD_MAX)


def test_drift_reward_fades_across_its_own_corridor():
    """Drifting is faded by distance from the centerline on a narrower corridor
    than the rest of the route reward: full drift reward on the line, half at
    half the corridor, nothing at DRIFT_CORRIDOR metres - while the car is still
    inside the wider CENTERLINE_CORRIDOR and so keeps earning distance, alignment
    and speed reward for the same step."""
    from beamng_tech_env.core.reward import compute_reward

    half = math.cos(math.pi / 4)
    _, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5,
                              centerline_dist=DRIFT_CORRIDOR / 2, ideal_speed=60.0,
                              airspeed=60.0)
    assert comps["drift_corridor_factor"] == pytest.approx(half)
    assert comps["drift_reward"] == pytest.approx(DRIFT_REWARD_MAX * half)
    assert comps["distance_reward"] > 0.0
    assert comps["speed_reward"] > 0.0

    _, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5, ideal_speed=60.0,
                              airspeed=60.0, centerline_dist=DRIFT_CORRIDOR)
    assert comps["drift_corridor_factor"] == 0.0
    assert comps["drift_reward"] == 0.0
    assert comps["corridor_factor"] > 0.0
    assert comps["distance_reward"] > 0.0

    # a car glued to the centerline earns its drift in full: the fade starts at
    # the line itself, not before it
    _, comps = compute_reward(5.0, 200.0, 0.0, centerline_dist=0.0)
    assert comps["drift_reward"] == pytest.approx(DRIFT_REWARD_MAX)

    # off the route entirely the drift reward is dropped, not faded, even for a
    # car that is still inside the drift corridor
    _, comps = compute_reward(5.0, 200.0, 0.0, centerline_dist=3.0,
                              off_route=True)
    assert comps["drift_corridor_factor"] > 0.0
    assert comps["drift_reward"] == 0.0


def test_any_damage_suppresses_every_other_reward():
    """A step that takes damage is scored on the hit alone: the drift, distance,
    alignment and speed terms are all cancelled by it, no matter how good the
    driving was, while the damage penalty keeps its own scale and the off-road
    multiplier still applies to it. A step that takes no damage keeps them, and a
    step where the damage sensor went down (the game repairing the car) is not a
    hit at all."""
    from beamng_tech_env.core.reward import compute_reward

    total, comps = compute_reward(5.0, 200.0, 100.0, wp_delta=0.5,
                                  attack_delta=10.0, airspeed=60.0,
                                  ideal_speed=60.0)
    assert comps["damage_suppressed"] is True
    assert comps["drift_reward"] == 0.0
    assert comps["distance_reward"] == 0.0
    assert comps["align_reward"] == 0.0
    assert comps["speed_reward"] == 0.0
    assert comps["dmg_reward"] == pytest.approx(-0.5)
    assert total == pytest.approx(-0.5)

    # the suppression does not change what the step measured, only what it pays
    assert comps["drift_delta"] == pytest.approx(200.0)
    assert comps["wp_delta"] == pytest.approx(0.5)
    assert comps["speed_factor"] == 1.0

    # a hit off the road still costs the crash: the driving is worth nothing,
    # but the damage penalty is not scaled by the off-road multiplier
    total, comps = compute_reward(5.0, 200.0, 100.0, offroad=True)
    assert comps["dmg_reward"] == pytest.approx(-0.5)
    assert total == pytest.approx(-0.5)

    # the smallest damage still counts as a hit
    total, comps = compute_reward(5.0, 200.0, 0.01, wp_delta=0.5)
    assert comps["damage_suppressed"] is True
    assert comps["drift_reward"] == 0.0
    assert total == 0.0

    # damage the car did not take this step leaves the rewards alone
    total, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5)
    assert comps["damage_suppressed"] is False
    assert comps["drift_reward"] == pytest.approx(DRIFT_REWARD_MAX)
    assert total == pytest.approx(DRIFT_REWARD_MAX + WAYPOINT_RATE * 0.5)

    # damage being repaired is not a hit either
    total, comps = compute_reward(5.0, 200.0, -50.0)
    assert comps["damage_suppressed"] is False
    assert comps["dmg_reward"] == 0.0
    assert total == pytest.approx(DRIFT_REWARD_MAX)


def test_a_step_under_way_gets_the_fixed_driving_bonus():
    """A gear engaged with the throttle open pays DRIVING_REWARD every step, at
    any speed: a car crawling out of a hairpin has no route progress and no speed
    matching left to earn, so this is what credits it for driving. Neutral, a shut
    pedal or a recording without pedal data earn nothing, and the bonus is not
    faded by the route terms."""
    from beamng_tech_env.core.constants import DRIVING_REWARD, DRIVING_THROTTLE_MIN
    from beamng_tech_env.core.reward import compute_reward, driving_bonus

    assert driving_bonus(0.5, 3) == pytest.approx(DRIVING_REWARD)
    # reverse is driving too, it just is not scored on route progress
    assert driving_bonus(0.5, -1) == pytest.approx(DRIVING_REWARD)
    assert driving_bonus(DRIVING_THROTTLE_MIN - 0.01, 3) == 0.0  # pedal barely touched
    assert driving_bonus(0.5, 0) == 0.0  # neutral: nothing for the throttle to drive
    assert driving_bonus(0.5, None) == 0.0  # no gearbox data
    assert driving_bonus(None, 3) == 0.0  # no pedal data

    # at a crawl the bonus is the whole step
    total, comps = compute_reward(0.0, 0.0, 0.0, airspeed=1.0, ideal_speed=60.0,
                                  throttle=0.5, gear=2)
    assert comps["drive_reward"] == pytest.approx(DRIVING_REWARD)
    assert total == pytest.approx(DRIVING_REWARD)

    # off-road the step pays nothing, driving bonus included
    total, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5, airspeed=60.0,
                                  ideal_speed=60.0, throttle=1.0, gear=4,
                                  offroad=True)
    assert comps["drive_reward"] == pytest.approx(DRIVING_REWARD)
    assert comps["reward_mult"] == OFFROAD_REWARD_MULT == 0.0
    assert total == 0.0

    # in neutral, or with the pedal shut, the step earns nothing
    total, comps = compute_reward(0.0, 0.0, 0.0, airspeed=0.5, throttle=0.0, gear=1)
    assert comps["drive_reward"] == 0.0
    assert total == 0.0


def test_an_off_road_step_can_keep_part_of_its_reward():
    """The off-road rule zeroes a step by default, and --off-road-mult softens it:
    an off-road step keeps that fraction of what the same driving would have paid
    on the road, and a value outside 0..1 is clamped to a multiplier."""
    from beamng_tech_env.core.reward import compute_reward
    from beamng_tech_env.envs.base import BeamNGBaseEnv

    on = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5, airspeed=60.0,
                        ideal_speed=60.0, throttle=1.0, gear=4)
    half = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5, airspeed=60.0,
                          ideal_speed=60.0, throttle=1.0, gear=4,
                          offroad=True, offroad_mult=0.5)
    assert half[1]["reward_mult"] == 0.5
    assert half[0] == pytest.approx(on[0] * 0.5)
    # the default, and an unset flag, still pay nothing for the driving
    assert compute_reward(5.0, 200.0, 0.0, offroad=True)[0] == 0.0
    # a hit is charged however off the road the car is, and however light the
    # penalty for driving there is
    assert compute_reward(5.0, 200.0, 100.0, offroad=True)[0] == pytest.approx(-0.5)
    assert compute_reward(5.0, 200.0, 100.0, offroad=True,
                          offroad_mult=0.5)[0] == pytest.approx(-0.5)

    def env_step(off_road_mult, on_road):
        env = BeamNGBaseEnv(off_road_mult=off_road_mult)
        try:
            env.current.update(distance=5.0, score=0.0, damage=0.0,
                               route_progress=10.5, on_road=on_road,
                               reversing=False)
            env.previous.update(route_progress=10.0, score=0.0, damage=0.0)
            return env.off_road_mult, env._compute_reward()[0]
        finally:
            env.close()

    mult, off_total = env_step(0.5, False)
    _mult, on_total = env_step(None, True)
    assert mult == 0.5
    assert off_total == pytest.approx(on_total * 0.5)
    assert env_step(2.0, False)[0] == 1.0
    assert env_step(-1.0, False)[0] == 0.0
    assert env_step(None, False)[0] == OFFROAD_REWARD_MULT


def test_driving_bonus_reads_the_pedals_the_car_has():
    """The env takes the throttle and the gear off the electrics sensor and feeds
    them to the reward, so a car with the pedal down is paid the driving bonus and
    one with it shut, or with no electrics at all, is not."""
    from beamng_tech_env.core.constants import DRIVING_REWARD, SPAWN_GRACE_STEPS

    env = BeamNGBaseEnv()
    try:
        env.ego = _fake_ego(electrics={"throttle_input": 1.0, "gear": 2})
        env._update_reward_state()
        total, comps = env._compute_reward()
        assert comps["drive_reward"] == pytest.approx(DRIVING_REWARD)
        assert total == pytest.approx(DRIVING_REWARD)

        # the spawn grace only floors a negative total, so a paid step still pays
        env._steps_since_reset = SPAWN_GRACE_STEPS + 1
        total, comps = env._compute_reward()
        assert total == pytest.approx(DRIVING_REWARD)

        # the pedal shut: nothing earned
        env.ego.sensors["electrics"]["throttle_input"] = 0.0
        env._update_reward_state()
        total, comps = env._compute_reward()
        assert comps["drive_reward"] == 0.0
        assert total == 0.0

        # no electrics at all: nothing to read, nothing to pay
        env.ego = _fake_ego()
        env._update_reward_state()
        total, comps = env._compute_reward()
        assert comps["drive_reward"] == 0.0
    finally:
        env.close()


def test_drive_inputs_read_from_a_sensor_map_without_get():
    """The throttle and the gear come from the electrics sensor looked up by name,
    not with ``.get``: the live ego's sensor map is beamngpy's Sensors object,
    which is indexed but has no ``get``, so a ``.get`` there would silently read
    nothing and the driving bonus would never fire in the game."""
    from beamng_tech_env.core.constants import DRIVING_REWARD

    class SensorMap:
        """beamngpy's Sensors: indexable by name, no ``get``."""

        def __init__(self, sensors):
            self._sensors = dict(sensors)

        def __getitem__(self, key):
            return self._sensors[key]

    ego = _fake_ego(electrics={"throttle_input": 0.6, "brake_input": 0.4,
                               "parkingbrake_input": 1.0, "gear": 3})
    ego.sensors = SensorMap(ego.sensors)

    env = BeamNGBaseEnv()
    try:
        env.ego = ego
        env._update_reward_state()
        total, comps = env._compute_reward()
        assert comps["drive_reward"] == pytest.approx(DRIVING_REWARD)
        assert total == pytest.approx(DRIVING_REWARD)
        assert (env.current["throttle"], env.current["gear"]) == (0.6, 3)
    finally:
        env.close()


def test_speed_matching_pays_for_the_route_speed():
    """The step is paid for holding the speed the route asks for where the car
    is, not for going as fast as possible: the full speed reward when the two
    agree, falling linearly - the same way over or under it - to nothing at
    SPEED_TOLERANCE of the ideal. A step with no route (or a reversing car) has
    no speed to match and earns nothing for speed, while the drift term keeps
    paying whatever the car is doing."""
    from beamng_tech_env.core.reward import compute_reward, speed_factor

    ideal = 60.0
    assert speed_factor(ideal, ideal) == 1.0
    assert speed_factor(ideal * (1.0 + SPEED_TOLERANCE), ideal) == 0.0
    assert speed_factor(0.0, ideal) == 0.0
    assert speed_factor(ideal * 0.75, ideal) == pytest.approx(0.5)
    # over and under the ideal are punished the same amount
    assert speed_factor(ideal * 1.25, ideal) == pytest.approx(0.5)
    assert speed_factor(ideal * 1.1, ideal) == pytest.approx(
        speed_factor(ideal * 0.9, ideal))
    # nothing to match: no route, or a route too short to read
    assert speed_factor(50.0, None) == 0.0
    assert speed_factor(50.0, float("nan")) == 0.0
    assert speed_factor(50.0, 0.0) == 0.0

    # on the ideal speed: the speed reward is added on top of the drift and the
    # route progress, and the total is the sum of the terms
    total, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5,
                                  airspeed=ideal, ideal_speed=ideal)
    assert comps["speed_reward"] == SPEED_REWARD_MAX
    assert total == pytest.approx(DRIFT_REWARD_MAX + WAYPOINT_RATE * 0.5
                                  + SPEED_REWARD_MAX)

    # flooring it through a corner: the drift and the progress still pay, but
    # the step earns nothing for its speed, so the step is worth less than the
    # same driving at the speed the route asked for
    total, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5,
                                  airspeed=ideal, ideal_speed=ideal)
    fast_total, comps = compute_reward(5.0, 200.0, 0.0, wp_delta=0.5,
                                       airspeed=ideal * 2.0, ideal_speed=ideal)
    assert comps["speed_reward"] == 0.0
    assert fast_total == pytest.approx(total - SPEED_REWARD_MAX)

    # a car crawling on a straight gets no speed reward either
    _, comps = compute_reward(5.0, 200.0, 0.0, airspeed=0.0,
                             ideal_speed=IDEAL_SPEED_MAX_KPH)
    assert comps["speed_reward"] == 0.0

    # no route: no ideal speed, so no speed reward
    _, comps = compute_reward(5.0, 200.0, 0.0)
    assert comps["ideal_speed_kph"] == 0.0
    assert comps["speed_reward"] == 0.0

    # off the route, the speed term goes with the rest of them
    _, comps = compute_reward(5.0, 200.0, 0.0, airspeed=ideal,
                             ideal_speed=ideal, off_route=True)
    assert comps["speed_reward"] == 0.0

    # backing up is not driving the route, so the route's speed says nothing
    _, comps = compute_reward(5.0, 200.0, 0.0, airspeed=ideal,
                             ideal_speed=ideal, reversing=True)
    assert comps["speed_reward"] == 0.0

    # the speed reward is faded by the corridor like the other route terms
    _, comps = compute_reward(5.0, 0.0, 0.0, airspeed=ideal, ideal_speed=ideal,
                             centerline_dist=CENTERLINE_CORRIDOR / 2)
    assert comps["speed_reward"] == pytest.approx(SPEED_REWARD_MAX
                                                  * comps["corridor_factor"])


def test_ideal_speed_reaches_the_reward_from_the_route():
    """The env reads the route's ideal speed at the car's pose (the speed the car
    can still brake to by the tightest bend in a window that reaches as far ahead
    as braking from the ceiling needs) and hands it to the reward, so a car
    sitting in a tight bend is asked to go slower than one on the straight
    leading into it."""
    from beamng_tech_env.core.constants import CORNER_LAT_ACCEL
    from beamng_tech_env.core.roads import Route

    radius = 20.0
    th = math.radians(90.0)
    t = np.linspace(0.0, th, 101)
    line = np.vstack([
        np.array([(x, 0.0, 5.0) for x in range(151)], float),
        np.column_stack([150.0 + radius * np.sin(t),
                         radius * (1.0 - np.cos(t)), np.zeros(101)])
        + (0.0, 0.0, 5.0),
    ])
    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(None, line))

        def at(x, y, speed_kph):
            env.ego = _fake_ego(pos=(x, y, 5.0))
            env.rig.vehicle = env.ego
            env.ego.state["vel"] = [speed_kph / 3.6, 0.0, 0.0]
            env._update_reward_state()
            return env.current["ideal_speed"]

        straight = at(40.0, 0.0, 60.0)
        assert straight == IDEAL_SPEED_MAX_KPH
        # mid-corner: the arc's own radius, read as the cornering speed
        ideal = math.sqrt(CORNER_LAT_ACCEL * radius) * 3.6
        corner = at(150.0 + radius * math.sin(th / 2),
                    radius * (1.0 - math.cos(th / 2)), 60.0)
        assert corner == pytest.approx(ideal)
        assert corner < straight

        # driving that speed exactly pays the whole speed term, while the
        # straight's own ideal is worth nothing in the bend
        at(150.0 + radius * math.sin(th / 2),
           radius * (1.0 - math.cos(th / 2)), ideal)
        _, comps = env._compute_reward()
        assert comps["ideal_speed_kph"] == pytest.approx(ideal)
        assert comps["speed_reward"] == pytest.approx(SPEED_REWARD_MAX)

        # the target ramps down as the car closes on the bend instead of only
        # once the car is in it
        assert at(110.0, 0.0, 60.0) > at(130.0, 0.0, 60.0) > corner
    finally:
        env.close()


def test_off_centerline_ends_an_agent_episode():
    """An agent-driven car outside the centerline corridor ends the episode as a
    failure and gives up its respawn pose, so the next one does not start twice
    the corridor width off the line it is meant to drive. A human or built-in-AI
    run is not held to it: a recording that swings wide of the planned route is
    still a recording."""
    from beamng_tech_env.core.roads import Route

    env = BeamNGBaseEnv()
    try:
        env.rig.set_route(Route.from_geometry(
            None, [(0.0, 0.0, 5.0), (100.0, 0.0, 5.0)]))

        def at(y):
            env.ego = _fake_ego(pos=(50.0, y, 5.0))
            env.rig.vehicle = env.ego
            env._update_reward_state()
            return env.current["centerline_dist"]

        assert at(2.0) == pytest.approx(2.0)
        assert env._off_centerline() is False
        assert env._check_failure() == (False, "")
        assert env._checkpoint is not None

        # the corridor edge itself is still inside
        assert at(CENTERLINE_CORRIDOR) == pytest.approx(CENTERLINE_CORRIDOR)
        assert env._off_centerline() is False

        assert at(CENTERLINE_CORRIDOR + 2.0) == pytest.approx(CENTERLINE_CORRIDOR + 2.0)
        assert env._off_centerline() is True
        failed, reason = env._check_failure()
        assert failed and "centerline" in reason
        assert env._checkpoint is None

        env.human_mode = True
        assert env._off_centerline() is False
        assert env._check_failure() == (False, "")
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
    centerline (the attack angle's magnitude closing) plus a discounted charge for
    the route progress the car lost, not the drift formula; the damage penalty and
    the off-road multiplier still apply, a step that swings further away is
    punished, and the per-step gain is capped."""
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
        assert comps["drift_reward"] == 0.0  # a reversing car is not drifting the route
        assert comps["distance_reward"] == 0.0  # forward progress is not credited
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
        # backing up along the route is charged, discounted, on top of the realign
        env.current.update(distance=1.0, score=200.0, damage=0.0, route_progress=9.0,
                          on_road=True, reversing=True, attack_angle=80.0)
        env.previous.update(route_progress=10.0, score=100.0, damage=0.0,
                            attack_angle=120.0)
        total, comps = env._compute_reward()
        assert comps["wp_delta"] == pytest.approx(-1.0)
        assert comps["distance_reward"] == pytest.approx(
            -WAYPOINT_RATE * REVERSE_PROGRESS_MULT)
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0
                                      - WAYPOINT_RATE * REVERSE_PROGRESS_MULT)
        # a tangent flip at a junction can swing the angle nearly 180 deg in one
        # step; only ALIGN_REWARD_MAX_DELTA of it is paid
        total, comps = step(175.0, 0.0, reversing=True)
        assert comps["attack_delta"] == ALIGN_REWARD_MAX_DELTA
        assert total == pytest.approx(ALIGN_REWARD_RATE * ALIGN_REWARD_MAX_DELTA)
        # damage suppresses the alignment gain as well: the step is the hit alone
        total, comps = step(120.0, 80.0, reversing=True, dmg_delta=200.0)
        assert comps["damage_suppressed"] is True
        assert comps["align_reward"] == 0.0
        assert total == pytest.approx(-1.0)
        # a repair (damage going down) is not a bonus
        total, comps = step(120.0, 80.0, reversing=True, dmg_delta=-2000.0)
        assert comps["dmg_reward"] == 0.0
        assert total == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        # off-road: nothing is paid, reversing included
        total, comps = step(120.0, 80.0, reversing=True, on_road=False)
        assert comps["align_reward"] == pytest.approx(ALIGN_REWARD_RATE * 40.0)
        assert total == 0.0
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


def test_the_rig_hands_back_every_channel_the_space_declares():
    """A channel that the observation space declares but the rig does not put in
    the observation is not a warning: the passive env checker asserts on it at
    reset, so a run dies on the first reset. Every key the rig returns is
    checked against the space it belongs to, shape, dtype and bounds included.

    The BEV is the one key a road-as-geometry env legitimately leaves out, so
    the rig is asked for an observation with the raster switched off.
    """
    from beamng_tech_env.core.rig import VehicleRig
    from beamng_tech_env.envs.base import make_observation_space

    rig = VehicleRig()
    rig.vehicle = SimpleNamespace(
        state={"pos": [0.0, 0.0, 5.0], "vel": [10.0, 0.0, 0.0],
               "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "time": 1.0},
        sensors={"electrics": {"rpm": 1500.0, "maxrpm": 6000.0, "gear": 3,
                               "is_shifting": False, "steering": 0.0}},
    )
    rig.read_ffb = lambda: 0.0
    rig.bev_needed = False
    space = make_observation_space()

    obs = rig.get_obs()
    assert set(obs) == set(space.spaces) - {"bev"}, (
        f"rig obs keys {sorted(obs)} != space keys {sorted(space.spaces)}")
    for key, value in obs.items():
        box = space.spaces[key]
        assert value.shape == box.shape, f"{key}: {value.shape} != {box.shape}"
        assert value.dtype == box.dtype, f"{key}: {value.dtype} != {box.dtype}"
        assert np.all(value >= box.low) and np.all(value <= box.high), \
            f"{key}: {value} outside the space"
