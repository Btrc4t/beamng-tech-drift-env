"""Tests for the road-as-geometry observation (wrappers.Road3DWrapper).

Game-free: the channel is built straight from a rig-shaped object carrying a
``road_spine_view``, so the empty waypoints, the scaling and the pass-through are
checked without a running game. The view itself is the rig's ``VehicleRig.road_spine_view``
(the road in the car's frame, core.world.RoadSpine), which test_world.py and
test_render3d.py cover.
"""
import math
import types

import gymnasium as gym
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    BEAM_ANGLES,
    BEV_CORRIDOR_MAX,
    BEV_N,
    LIDAR_MAX_DIST,
    N_BEAMS,
    ROAD3D_LIMIT_M,
    ROAD3D_SHAPE,
    SPINE_BEHIND_M,
    SPINE_MAX_NODES,
    SPINE_NODE_MIN_M,
    SPINE_RADIUS_M,
    SPINE_SCALE_M,
)
from beamng_tech_env.core.world import BOX_BOTTOM, RoadSpine, ground_box, to_car_frame
from beamng_tech_env.wrappers import (
    Road3DWrapper,
    bev_to_road3d,
    neutral_road3d,
    road3d_channel,
    road3d_space,
    road3d_to_beams,
)

_EGO = np.array([[2.3, 0.95, -0.2], [2.3, 0.95, 1.18], [2.3, -0.95, 1.18],
                 [2.3, -0.95, -0.2], [-2.3, 0.95, -0.2], [-2.3, 0.95, 1.18],
                 [-2.3, -0.95, 1.18], [-2.3, -0.95, -0.2]], float)


def _view(spine, ego_local=None):
    """A road view in a car frame whose axes are the world axes and whose origin
    is ``origin``, so the numbers stay easy to read."""
    ego = _EGO if ego_local is None else np.asarray(ego_local, float)
    return {"edges": spine.margins(),
            "quads": spine.quads(),
            "ego": ground_box(ego),
            "segments": spine.num_nodes - 1}


def test_the_channel_is_a_waypoint_by_two_point_tensor_and_the_raster_is_gone():
    space = road3d_space(gym.spaces.Dict({
        "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
        "bev": gym.spaces.Box(0, 255, (1, 64, 64), np.uint8),
        "beams": gym.spaces.Box(0.0, 1.0, (20,), np.float32),
        "rear_beams": gym.spaces.Box(0.0, 1.0, (5,), np.float32)}))
    assert space.spaces["road3d"].shape == ROAD3D_SHAPE
    assert space.spaces["road3d"].dtype == np.float32
    assert ROAD3D_SHAPE == (SPINE_MAX_NODES, 2, 3)
    # the road is now carried as geometry: no LiDAR picture, no beams read off it
    assert "bev" not in space.spaces
    assert "beams" not in space.spaces
    assert "rear_beams" not in space.spaces
    assert "rpm" in space.spaces


def test_no_road_reads_as_every_waypoint_at_the_origin():
    assert neutral_road3d().shape == ROAD3D_SHAPE
    assert np.all(road3d_channel(None) == 0.0)
    assert np.array_equal(road3d_channel({"edges": []}), neutral_road3d())
    assert np.array_equal(road3d_channel({"edges": np.zeros((0, 2, 3))}),
                          neutral_road3d())


def test_the_margin_points_are_scaled_by_the_radius():
    spine = RoadSpine([[0.0, 0.0, 0.0], [SPINE_SCALE_M, 0.0, 0.0]], [4.0, 4.0])
    channel = road3d_channel(_view(spine))
    # a waypoint at the edge of the radius lands exactly on 1.0 of the channel
    assert channel[1, 0, 0] == pytest.approx(1.0)
    # the two margins of that waypoint are 4 m either side of the centerline
    assert channel[1, 0, 1] == pytest.approx(4.0 / SPINE_SCALE_M)
    assert channel[1, 1, 1] == pytest.approx(-4.0 / SPINE_SCALE_M)


def test_the_road_is_read_off_a_recorded_bev_corridor():
    """A dataset collected without the geometry channel still shows the route's
    road as the corridor painted on its BEV, and that is enough to rebuild the
    margin points of it."""
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    image = np.zeros((BEV_N, BEV_N), np.uint8)
    for row in range(BEV_N):
        ahead = LIDAR_MAX_DIST - (row + 0.5) * cell
        if ahead < -SPINE_BEHIND_M:
            continue
        # an 8 m wide road, running straight and drifting 1 m left every 10 m
        shift = 0.1 * ahead
        lo = int((LIDAR_MAX_DIST - (5.0 + shift)) / cell)
        hi = int((LIDAR_MAX_DIST - (-3.0 + shift)) / cell)
        image[row, max(lo, 0):hi + 1] = BEV_CORRIDOR_MAX
    channel = bev_to_road3d(image)
    real = np.nonzero(np.abs(channel).sum(axis=(1, 2)) > 0)[0]
    assert 1 < real.size <= SPINE_MAX_NODES
    assert np.all(np.abs(channel) <= ROAD3D_LIMIT_M)
    # the raster carries no height, so the road it describes lies in the plane of
    # the car's own ground
    assert np.all(channel[..., 2] == 0.0)
    # the margins are the edges of the painted corridor, about 8 m apart
    assert (channel[real, 0, 1] - channel[real, 1, 1]).max() * SPINE_SCALE_M > 6.0
    # the grid's 1.25 m rows are merged into waypoints a proper spacing apart
    centres = (channel[real][:, 0, :2] + channel[real][:, 1, :2]) / 2.0
    gaps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    assert gaps.min() >= SPINE_NODE_MIN_M / SPINE_SCALE_M - 1e-6
    # the chain runs from behind the car to ahead of it, following the bend
    assert centres[0, 0] < 0.0 < centres[-1, 0]
    assert centres[-1, 1] > centres[0, 1]
    # nothing painted on the grid reads as no road at all
    assert np.array_equal(bev_to_road3d(np.zeros((1, BEV_N, BEV_N), np.uint8)),
                          neutral_road3d())


def test_a_drift_turns_the_raster_road_back_into_the_car_frame():
    """The corridor is painted on the travel-aligned grid, while the live channel is
    built in the car's own frame: an episode recorded while drifting has its road
    turned by the drift angle so both routes hand the policy the same frame."""
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    image = np.zeros((BEV_N, BEV_N), np.uint8)
    for row in range(BEV_N):
        ahead = LIDAR_MAX_DIST - (row + 0.5) * cell
        if ahead < -SPINE_BEHIND_M:
            continue
        lo = int((LIDAR_MAX_DIST - 4.0) / cell)
        hi = int((LIDAR_MAX_DIST + 4.0) / cell)
        image[row, lo:hi + 1] = BEV_CORRIDOR_MAX
    grid_road = bev_to_road3d(image)
    drifted = bev_to_road3d(image, np.array([0.5], np.float32),
                            np.array([0.8], np.float32), np.array([0.25], np.float32))
    straight = np.nonzero(np.abs(grid_road).sum(axis=(1, 2)) > 0)[0]
    centres = (grid_road[straight][:, 0, :2] + grid_road[straight][:, 1, :2]) / 2.0
    # the corridor runs straight down the grid's forward axis, so in grid axes the
    # road is centred on it
    assert np.allclose(centres[:, 1], 0.0, atol=1e-6)
    turned = np.nonzero(np.abs(drifted).sum(axis=(1, 2)) > 0)[0]
    turned_centres = (drifted[turned][:, 0, :2] + drifted[turned][:, 1, :2]) / 2.0
    # 90 degrees of drift: that same road now runs along the car's own left, so its
    # waypoints sit beside the car rather than ahead of it
    assert np.allclose(turned_centres[:, 0], 0.0, atol=1e-6)
    assert np.abs(turned_centres[:, 1]).max() > 0.5
    # with no drift the two agree, and a frame count keeps the shape
    np.testing.assert_allclose(bev_to_road3d(image, np.zeros(1)), grid_road, atol=1e-9)
    assert bev_to_road3d(np.stack([image, image])[:, None], np.zeros(2)).shape \
        == (2,) + ROAD3D_SHAPE


def test_the_beams_of_a_road_are_read_off_its_footprint():
    """Margin points give the beams a beams model reads: each bearing is cut where
    its ray leaves the ribbon, in the car's ground plane, and the road's height does
    not enter the calculation."""
    xs = list(np.arange(-SPINE_BEHIND_M, SPINE_RADIUS_M + 1.0, SPINE_NODE_MIN_M))
    spine = RoadSpine([[x, 0.0, 0.0] for x in xs], [4.0] * len(xs))
    beams = road3d_to_beams(road3d_channel({"edges": spine.margins()}))
    assert beams.shape == (N_BEAMS,)
    assert np.all((beams >= 0.0) & (beams <= 1.0))
    # the road runs past the beam range, so the straight-ahead reading is the full one
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))
    assert beams[ahead] == pytest.approx(1.0)
    back = int(np.argmin(np.abs(BEAM_ANGLES + 180.0)))
    # the ribbon stops SPINE_BEHIND_M metres behind the car
    assert beams[back] == pytest.approx(SPINE_BEHIND_M / LIDAR_MAX_DIST)
    # a bearing that points off the road is cut at the margin its ray crosses
    side = int(np.argmin(np.abs(BEAM_ANGLES - 84.0)))
    assert beams[side] == pytest.approx(
        4.0 / np.sin(np.deg2rad(84.0)) / LIDAR_MAX_DIST)
    # the same road banked up has the same footprint, so the beams do not change
    banked = RoadSpine([[x, 0.0, 3.0] for x in xs], [4.0] * len(xs))
    np.testing.assert_allclose(
        road3d_to_beams(road3d_channel({"edges": banked.margins()})), beams)
    # a road the car is standing beside cuts every beam where it starts
    off = RoadSpine([[x, 30.0, 0.0] for x in xs], [4.0] * len(xs))
    assert np.all(road3d_to_beams(road3d_channel({"edges": off.margins()})) == 0.0)
    # with no road in the channel there is nothing to cut the beams at all
    assert np.all(road3d_to_beams(neutral_road3d()) == 1.0)


def test_the_forward_beam_points_where_the_car_is_going():
    """A beam's zero bearing is the direction of travel, not the way the nose
    points: turning the road by the drift angle and leaving the bearings at the
    nose gives the same readings as keeping the road and turning the bearings."""
    xs = list(np.arange(-SPINE_BEHIND_M, SPINE_RADIUS_M + 1.0, SPINE_NODE_MIN_M))
    spine = RoadSpine([[x, 0.0, 0.0] for x in xs], [4.0] * len(xs))
    channel = road3d_channel({"edges": spine.margins()})
    drift = 72.0
    theta = np.deg2rad(drift)
    turned = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                       [np.sin(theta), np.cos(theta), 0.0],
                       [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(
        road3d_to_beams(channel, [np.cos(theta), np.sin(theta)]),
        road3d_to_beams(channel @ turned), atol=1e-6)
    beams = road3d_to_beams(channel, [np.cos(theta), np.sin(theta)])
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))          # straight down the travel
    nose = int(np.argmin(np.abs(BEAM_ANGLES + drift)))   # straight at the nose
    # the car is sliding sideways off the road's edge, so the beam down the travel
    # direction is cut at the margin while the one the nose points at runs along it
    assert beams[ahead] == pytest.approx(
        4.0 / np.sin(theta) / LIDAR_MAX_DIST)
    assert beams[nose] == pytest.approx(1.0)
    # without a travel direction the bearings start at the nose, which for a road
    # running along the nose is the full range
    assert road3d_to_beams(channel)[ahead] == pytest.approx(1.0)


def test_a_shorter_road_leaves_its_extra_waypoints_empty():
    spine = RoadSpine([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], [3.0, 3.0])
    channel = road3d_channel(_view(spine))
    assert channel.shape == ROAD3D_SHAPE
    assert channel[1, 0, 0] == pytest.approx(10.0 / SPINE_SCALE_M)
    # a waypoint with no road is two zero points, not a repeat of the last one
    for row in channel[2:]:
        np.testing.assert_array_equal(row, 0.0)


def test_a_waypoint_outside_the_channel_range_is_clipped():
    spine = RoadSpine([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]], [3.0, 3.0])
    channel = road3d_channel(_view(spine))
    assert channel[1, 0, 0] == pytest.approx(ROAD3D_LIMIT_M)
    assert channel.min() >= -ROAD3D_LIMIT_M
    assert channel.max() <= ROAD3D_LIMIT_M


def test_the_car_frame_origin_is_the_middle_of_the_box_bottom():
    """The frame the points are given in starts at the middle of the bottom face
    of the car's box, so the box stands on up = 0."""
    ego = _EGO + np.array([1.0, -0.5, 0.2])
    box = ground_box(ego)
    bottom = box[list(BOX_BOTTOM)]
    assert bottom[:, 2].max() == pytest.approx(0.0)
    assert np.linalg.norm(bottom.mean(axis=0)) < 1e-9
    assert box[:, 2].max() == pytest.approx(1.38)
    # the road's own points are measured from the same origin
    spine = RoadSpine([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]], [3.0, 3.0])
    frame = to_car_frame(spine.margins(), np.array([1.0, -0.5, 0.2]), np.eye(3))
    assert frame[0, 0, 2] == pytest.approx(-0.2)


class _FakeEnv(gym.Env):
    """An env whose unwrapped side carries a rig with a road view."""

    def __init__(self, view=None):
        super().__init__()
        self.observation_space = gym.spaces.Dict({
            "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "bev": gym.spaces.Box(0, 255, (1, 64, 64), np.uint8),
        })
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        spine = RoadSpine([[-20.0, 0.0, 0.0], [0.0, 0.0, 0.2], [40.0, 0.0, 0.0]],
                          [4.0, 3.5, 4.0])
        self.rig = types.SimpleNamespace(
            road_spine_view=lambda: _view(spine) if view is None else view)
        self.steps = 0

    def reset(self, seed=None, options=None):
        return {"rpm": np.array([0.3], np.float32),
                "bev": np.zeros((1, 64, 64), np.uint8)}, {}

    def step(self, action):
        self.steps += 1
        return {"rpm": np.array([0.4], np.float32),
                "bev": np.zeros((1, 64, 64), np.uint8)}, 1.0, False, False, {}


def test_the_wrapper_adds_the_channel_from_the_rig():
    env = Road3DWrapper(_FakeEnv())
    assert env.view_3d is True
    obs, _ = env.reset()
    assert obs["road3d"].shape == ROAD3D_SHAPE
    assert obs["road3d"].dtype == np.float32
    obs, _, _, _, _ = env.step(np.zeros(2, np.float32))
    assert obs["road3d"].shape == ROAD3D_SHAPE
    # the spine starts 20 m behind the car, so the node at the car is the second
    # one in the channel
    assert obs["road3d"][0, 0, 0] == pytest.approx(-20.0 / SPINE_SCALE_M)
    assert obs["road3d"][1, 0, 0] == pytest.approx(0.0)
    assert abs(obs["road3d"][1, 0, 1]) == pytest.approx(3.5 / SPINE_SCALE_M)
    # the node's own height above the ground plane is carried too
    assert obs["road3d"][1, 0, 2] == pytest.approx(0.2 / SPINE_SCALE_M)
    # the margin on the far side of the road is 20 m back along the ribbon
    assert obs["road3d"][0, 0, 1] == pytest.approx(4.0 / SPINE_SCALE_M)


def test_a_channel_computed_upstream_is_left_alone():
    hand = np.ones(ROAD3D_SHAPE, np.float32)

    class _HostEnv(_FakeEnv):
        """Like the game's host: the observation already carries the channel."""

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            obs["road3d"] = hand
            return obs, reward, done, truncated, info

    obs, _, _, _, _ = Road3DWrapper(_HostEnv()).step(np.zeros(2, np.float32))
    np.testing.assert_array_equal(obs["road3d"], hand)


def test_the_rig_view_levels_the_road_with_the_car_and_reports_travel():
    """VehicleRig.road_spine_view: the spine's margin points and the ego box in
    the car frame whose origin is the middle of the box's bottom face, with the
    road's height anchored at the car so the surface under it is the plane the box
    stands on, and the view aimed along the direction the car is going.
    The rig's game calls are stubbed, so this runs without BeamNG."""
    from beamng_tech_env.core.rig import VehicleRig

    rig = VehicleRig.__new__(VehicleRig)
    rig.vehicle = types.SimpleNamespace(
        state={"pos": [10.0, 20.0, 1.0], "dir": [1.0, 0.0, 0.0],
               "up": [0.0, 0.0, 1.0]})
    rig.beamng = None
    # the navigraph says the road climbs from 1 m at the car to 2 m 40 m ahead
    spine = RoadSpine([[10.0, 20.0, 1.0], [50.0, 20.0, 2.0]], [4.0, 4.0])
    rig.road_spine = lambda: spine
    rig._route_s = 0.0
    rig._ego_local_box = _EGO
    rig._bev_rotation_angle = lambda drift=None: 45.0  # degrees, as the rig stores it
    view = rig.road_spine_view()
    assert view is not None
    assert view["segments"] == 1
    assert view["edges"].shape == (2, 2, 3)
    # the box sinks 0.2 m below the road's own height at the car: the view lifts
    # the ribbon by that much, so the car rests on the surface it is drawn on
    np.testing.assert_allclose(view["edges"][0, 0], [0.0, 4.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(view["edges"][0, 1], [0.0, -4.0, 0.0], atol=1e-9)
    # the grade is kept: 40 m of arc ahead, the road is 1 m higher
    np.testing.assert_allclose(view["edges"][1, 0], [40.0, 4.0, 1.0], rtol=1e-3)
    assert view["quads"].shape == (1, 4, 3)
    box = view["ego"]
    assert box[:, 2].min() == pytest.approx(0.0)
    assert box[:, 0].max() == pytest.approx(2.3)
    assert box[:, 1].max() == pytest.approx(0.95)
    # the camera's direction: heading (1, 0, 0) turned by the 45 deg drift angle
    np.testing.assert_allclose(view["travel"],
                               [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0],
                               atol=1e-9)


def test_the_view_direction_is_the_grid_direction():
    """The 3D view's direction is the BEV grid's forward axis read in the car
    frame, not a second rotation of its own: the rig's cached alignment is in
    degrees like every other rotation it carries, so a stable drift angle cannot
    swing the camera around."""
    from beamng_tech_env.core.obs import car_rotation
    from beamng_tech_env.core.rig import VehicleRig
    from beamng_tech_env.core.roads import car_grid_axes

    state = {"pos": [0.0, 0.0, 0.5], "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}
    rig = VehicleRig.__new__(VehicleRig)
    rig.vehicle = types.SimpleNamespace(state=state)
    rig.beamng = None
    rig.road_spine = lambda: RoadSpine([[0.0, 0.0, 0.5], [40.0, 0.0, 0.5]],
                                       [4.0, 4.0])
    rig._route_s = 0.0
    rig._ego_local_box = _EGO
    rig._bev_rotation_angle = lambda drift=None: 30.0
    view = rig.road_spine_view()

    grid_fwd = car_grid_axes(state, angle=30.0)[0]
    expected = np.asarray(grid_fwd, float) @ car_rotation(state)
    np.testing.assert_allclose(view["travel"], expected, atol=1e-9)
    assert np.linalg.norm(view["travel"]) == pytest.approx(1.0)
    # a stable angle gives a stable direction: repeated calls agree exactly
    np.testing.assert_allclose(rig.road_spine_view()["travel"], view["travel"])


def test_the_wrapper_takes_the_raster_channels_out_of_the_observation():
    import types  # noqa: F401  (used by _RasterEnv)

    class _RasterEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = gym.spaces.Dict({
                "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
                "bev": gym.spaces.Box(0, 255, (1, 64, 64), np.uint8),
                "beams": gym.spaces.Box(0.0, 1.0, (20,), np.float32),
                "rear_beams": gym.spaces.Box(0.0, 1.0, (5,), np.float32),
            })
            self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
            spine = RoadSpine([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]], [4.0, 4.0])
            self.rig = types.SimpleNamespace(road_spine_view=lambda: _view(spine))

        def reset(self, seed=None, options=None):
            return {"rpm": np.array([0.3], np.float32),
                    "bev": np.zeros((1, 64, 64), np.uint8),
                    "beams": np.ones(20, np.float32),
                    "rear_beams": np.ones(5, np.float32)}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    wrapped = Road3DWrapper(_RasterEnv())
    obs, _ = wrapped.reset()
    obs, _, _, _, _ = wrapped.step(np.zeros(2, np.float32))
    assert set(obs) == {"rpm", "road3d"}
    assert obs["road3d"].shape == ROAD3D_SHAPE
    assert wrapped.observation_space.spaces.keys() == {"rpm", "road3d"}
