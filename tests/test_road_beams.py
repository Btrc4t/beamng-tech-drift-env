"""Unit tests for the road-edge beams (no game needed).

``Navigraph.beam_edge_distances`` is the geometry behind ``--road-beams``: for
every beam bearing it reports how far the union of the road ribbons the car is
on runs along that bearing before its edge, on the same bearings and range as
the LiDAR beams. The tests check it against a brute-force walk of each ray
against the same ribbons, and check the wrapper that switches between the two
sources.
"""
import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from beamng_tech_env.core.constants import (
    BEV_N,
    BEV_ROAD_LEVEL,
    LIDAR_MAX_DIST,
    N_BEAMS,
)
from beamng_tech_env.core.roads import Navigraph
from beamng_tech_env.wrappers import (
    BEAM_ANGLES,
    BEAM_SOURCE_LIDAR,
    BEAM_SOURCE_ROAD,
    BeamsWrapper,
    obs_to_beams,
)
from tests.test_roads import _navigraph_data

STEP = 0.01  # the metre step of the brute-force ray walk


def _road(segments):
    """A navigraph from the same segment list the brute force walks."""
    return Navigraph(_navigraph_data(segments))


def _on_ribbon(p, segs):
    """Whether the 2-D point ``p`` is inside the ribbon of any segment in
    ``segs`` (a (a, b, hw_a, hw_b) tuple): within the segment's extent along
    its axis and no further from that axis than the local half-width. This is
    the same ribbon the analytic beams use, written out independently."""
    for a, b, ha, hb in segs:
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        axis = b - a
        length = float(np.linalg.norm(axis))
        if length < 1e-9:
            continue
        t = float((p - a) @ axis) / (length * length)
        if not 0.0 <= t <= 1.0:
            continue
        offset = abs(float((p - a) @ np.array([-axis[1], axis[0]])) / length)
        if offset <= ha + (hb - ha) * t:
            return True
    return False


def _ray_edge(segs, pos, fwd, left, angle, range_m=LIDAR_MAX_DIST):
    """The first point along ``angle`` (degrees) the ribbons do not cover,
    found by walking the ray in STEP metre steps."""
    th = np.deg2rad(angle)
    direction = np.cos(th) * np.asarray(fwd) + np.sin(th) * np.asarray(left)
    rs = np.arange(0.0, range_m + STEP, STEP)
    for r in rs:
        if not _on_ribbon(np.asarray(pos, float)[:2] + r * direction[:2], segs):
            return float(r)
    return float(range_m)


def _ribbons(segments):
    """The segment list as (a, b, hw_a, hw_b) ribbons (the synthetic navigraph
    gives both ends of a segment the same half-width)."""
    return [(seg[0], seg[1], seg[2], seg[2]) for seg in segments]


STRAIGHT = [((-50, 0, 0), (50, 0, 0), 4.0)]


def test_straight_road_edges():
    """On a wide, straight road every beam reads the distance to the road edge
    along its bearing: full range straight ahead, the half-width over sin of
    the bearing everywhere else."""
    nav = _road(STRAIGHT)
    dists = nav.beam_edge_distances([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    assert dists.shape == (N_BEAMS,)
    half_width = 4.0
    expected = np.minimum(
        LIDAR_MAX_DIST,
        half_width / np.maximum(np.abs(np.sin(np.deg2rad(BEAM_ANGLES))), 1e-9))
    np.testing.assert_allclose(dists, expected, atol=1e-6)
    # straight ahead the road runs on past the beam range
    assert dists[int(np.argmin(np.abs(BEAM_ANGLES)))] == LIDAR_MAX_DIST
    # the beam 84 deg to the side is barely past the edge of the road
    side = int(np.where(BEAM_ANGLES == 84.0)[0][0])
    assert abs(dists[side] - 4.0 / np.sin(np.deg2rad(84.0))) < 1e-6
    # its mirror reads the same distance
    assert abs(dists[int(np.where(BEAM_ANGLES == -84.0)[0][0])] - dists[side]) < 1e-9


def test_dead_end_stops_the_forward_beam():
    """Where the road ends, the forward beam stops at the end of the ribbon and
    the one pointing back along it still reads the full range."""
    nav = _road([((-40, 0, 0), (20, 0, 0), 4.0)])
    dists = nav.beam_edge_distances([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    forward = int(np.argmin(np.abs(BEAM_ANGLES)))
    assert abs(dists[forward] - 20.0) < 1e-6
    # behind the car the road continues, so the beam pointing straight back
    # reads full range
    back = int(np.where(BEAM_ANGLES == -180.0)[0][0])
    assert dists[back] == LIDAR_MAX_DIST
    # a car at the very end of the ribbon is already off it in every direction
    dists = nav.beam_edge_distances([20, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    assert dists[forward] == 0.0


def test_off_the_surface_reads_zero():
    """A car beside the road is already past its edge in every direction."""
    nav = _road(STRAIGHT)
    dists = nav.beam_edge_distances([0, 10, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    assert np.all(dists == 0.0)


def test_no_road_nearby_reads_zero():
    nav = _road([((200, 0, 0), (240, 0, 0), 4.0)])
    dists = nav.beam_edge_distances([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    assert np.all(dists == 0.0)
    assert np.all(_road([]).beam_edge_distances([0, 0, 0]) == 0.0)


def test_a_parallel_road_does_not_extend_the_beams():
    """Only the surface the car is on counts: a separate road a few metres
    away (with its own nodes) does not merge into the union."""
    nav = _road([((-50, 0, 0), (50, 0, 0), 4.0),
                ((-50, 12, 0), (50, 12, 0), 4.0)])
    dists = nav.beam_edge_distances([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    side = int(np.where(BEAM_ANGLES == 84.0)[0][0])
    assert abs(dists[side] - 4.0 / np.sin(np.deg2rad(84.0))) < 1e-6


def test_overlapping_lanes_merge_into_one_surface():
    """A road whose ribbons overlap (the same surface split into lanes that
    share their end nodes) reads as one area: each beam stops at the outermost
    edge of the union, not at the first ribbon it crosses."""
    lanes = [((-20, 0, 0), (20, 0, 0), 2.0, "n0", "n1"),
             ((-20, 0, 0), (0, 3, 0), 2.0, "n0b", "n2"),
             ((0, 3, 0), (20, 0, 0), 2.0, "n2", "n1")]
    nav = _road(lanes)
    dists = nav.beam_edge_distances([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    only_one = _road(lanes[:1]).beam_edge_distances(
        [0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    side = int(np.where(BEAM_ANGLES == 84.0)[0][0])
    assert only_one[side] < dists[side]
    assert abs(dists[side] - 4.97) < 0.05
    # every bearing matches the brute-force walk of the ray over the same ribbons
    for i, angle in enumerate(BEAM_ANGLES):
        assert abs(dists[i] - _ray_edge(_ribbons(lanes), [0, 0, 0],
                                       [1, 0, 0], [0, 1, 0], angle)) < 2 * STEP


def test_edges_match_a_brute_force_walk_of_each_ray():
    """The analytic interval merging agrees with sampling every ray centimetre
    by centimetre, for a car placed on the surface and for one hanging off its
    edge."""
    segs = [((-40, 0, 0), (0, 0, 0), 5.0, "n0", "n1"),
            ((0, 0, 0), (30, 12, 0), 3.0, "n1", "n2"),
            ((0, 0, 0), (20, -10, 0), 4.0, "n1", "n3")]
    nav = _road(segs)
    ribbons = _ribbons(segs)
    for pos in ([0, 0, 0], [10, -2, 0], [0, 6, 0]):
        dists = nav.beam_edge_distances(pos, fwd=[1, 0, 0], left=[0, 1, 0])
        for i, angle in enumerate(BEAM_ANGLES):
            walked = _ray_edge(ribbons, pos, [1, 0, 0], [0, 1, 0], angle)
            assert abs(dists[i] - walked) < 2 * STEP, (pos, angle, dists[i], walked)
        assert np.all(dists >= 0.0) and np.all(dists <= LIDAR_MAX_DIST)


def test_merge_margin_grows_the_surface():
    """``merge_margin`` widens every ribbon before the union, which is the knob
    for closing the small gaps between lane ribbons."""
    segs = [((-20, 0, 0), (20, 0, 0), 2.0), ((-20, 5, 0), (20, 5, 0), 2.0)]
    nav = _road(segs)
    dists = nav.beam_edge_distances([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0],
                                    merge_margin=1.5)
    assert dists[int(np.where(BEAM_ANGLES == 84.0)[0][0])] > 3.0


# -- the source switch in the wrapper ---------------------------------------

class _FakeEnv(gym.Env):
    """A BEV-carrying env with a stand-in rig, enough for the wrapper's
    road/lidar decision."""

    def __init__(self, rig=None):
        self.rig = rig
        self.bev = np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)
        self.bev[0, BEV_N // 2 - 3, BEV_N // 2] = 255   # a wall ahead
        self.observation_space = spaces.Dict({
            "rpm": spaces.Box(0.0, 1.0, (1,), np.float32),
            "bev": spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)

    def reset(self, seed=None, options=None):
        return {"rpm": np.zeros(1, np.float32), "bev": self.bev}, {}

    def step(self, action):
        return {"rpm": np.zeros(1, np.float32), "bev": self.bev}, 0.0, False, False, {}


class _FakeRig:
    """A rig that answers the two queries the wrapper needs: whether the car is
    still on its route, and the road-edge beams."""

    def __init__(self, on_route=True, beams=None):
        self.route = object() if on_route else None
        self.beams = np.full(N_BEAMS, 0.5, np.float32) if beams is None else beams

    def route_progress_on_route(self):
        return 12.0 if self.route is not None else float("nan")

    def road_beams(self):
        return self.beams


def _beams_of(env, source=BEAM_SOURCE_LIDAR):
    wrapped = BeamsWrapper(env, source=source)
    obs, _ = wrapped.reset()
    return obs["beams"], obs


def _lidar_beams(env):
    return obs_to_beams({"bev": env.bev})


def test_road_source_uses_the_rig_while_on_route():
    rig = _FakeRig(on_route=True, beams=np.full(N_BEAMS, 0.25, np.float32))
    beams, obs = _beams_of(_FakeEnv(rig), BEAM_SOURCE_ROAD)
    np.testing.assert_allclose(beams, 0.25)
    assert "bev" not in obs
    assert beams.shape == (N_BEAMS,)


def test_road_source_falls_back_off_route():
    rig = _FakeRig(on_route=False, beams=np.full(N_BEAMS, 0.25, np.float32))
    env = _FakeEnv(rig)
    beams, _ = _beams_of(env, BEAM_SOURCE_ROAD)
    np.testing.assert_allclose(beams, _lidar_beams(env))
    # a rig with no navigraph (road_beams -> None) falls back too
    rig.beams = None
    beams, _ = _beams_of(env, BEAM_SOURCE_ROAD)
    np.testing.assert_allclose(beams, _lidar_beams(env))
    # no rig at all: the LiDAR beams, as always
    beams, _ = _beams_of(_FakeEnv(), BEAM_SOURCE_ROAD)
    np.testing.assert_allclose(beams, _lidar_beams(env))


def test_lidar_source_is_unchanged():
    env = _FakeEnv(_FakeRig(beams=np.zeros(N_BEAMS, np.float32)))
    beams, _ = _beams_of(env, BEAM_SOURCE_LIDAR)
    np.testing.assert_allclose(beams, _lidar_beams(env))
    beams, _ = _beams_of(env)
    np.testing.assert_allclose(beams, _lidar_beams(env))


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError):
        BeamsWrapper(_FakeEnv(), source="gps")


def test_road_beams_have_the_same_space_as_lidar_beams():
    """The drop-in promise: the observation space does not depend on the
    source, so a model trained on one reads the other."""
    lidar = BeamsWrapper(_FakeEnv()).observation_space
    road = BeamsWrapper(_FakeEnv(), source=BEAM_SOURCE_ROAD).observation_space
    assert lidar.spaces.keys() == road.spaces.keys()
    assert "beams" in lidar.spaces and "bev" not in lidar.spaces


# -- the debug window draws the rays the policy sees ------------------------

def test_debug_window_labels_and_uses_the_beam_source():
    from beamng_tech_env.debug import _beam_source, _payload_from

    env = gym.wrappers.OrderEnforcing(
        BeamsWrapper(_FakeEnv(), source=BEAM_SOURCE_ROAD))
    assert _beam_source(env) == BEAM_SOURCE_ROAD
    assert _beam_source(_FakeEnv()) == BEAM_SOURCE_LIDAR

    road_rays = np.zeros(N_BEAMS, np.float32)   # the car is off the surface
    payload = _payload_from({"bev": _FakeEnv().bev}, None, 0.0, None,
                            beams=road_rays, beam_source=BEAM_SOURCE_ROAD)
    np.testing.assert_allclose(payload["beams"], road_rays)
    assert payload["beam_source"] == BEAM_SOURCE_ROAD
    # a payload without beams still renders the LiDAR ones
    assert _payload_from({"bev": _FakeEnv().bev}, None, 0.0, None)["beams"] is None
