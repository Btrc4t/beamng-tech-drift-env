"""Tests for the road-as-geometry observation (wrappers.Road3DWrapper).

Game-free: the channel is built straight from a rig-shaped object carrying a
``road_spine_view``, so the padding, the scaling and the pass-through are checked
without a running game. The view itself is the rig's ``VehicleRig.road_spine_view``
(the road in the car's frame, core.world.RoadSpine), which test_world.py and
test_render3d.py cover.
"""
import math
import types

import gymnasium as gym
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    ROAD3D_LIMIT_M,
    ROAD3D_SHAPE,
    SPINE_MAX_NODES,
    SPINE_SCALE_M,
)
from beamng_tech_env.core.world import BOX_BOTTOM, RoadSpine, ground_box, to_car_frame
from beamng_tech_env.wrappers import (
    Road3DWrapper,
    neutral_road3d,
    road3d_channel,
    road3d_space,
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


def test_the_margin_points_are_scaled_by_the_window():
    spine = RoadSpine([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]], [4.0, 4.0])
    channel = road3d_channel(_view(spine))
    # the furthest waypoint forward lands exactly on 1.0 of the channel
    assert channel[1, 0, 0] == pytest.approx(1.0)
    # the two margins of that waypoint are 4 m either side of the centerline
    assert channel[1, 0, 1] == pytest.approx(4.0 / SPINE_SCALE_M)
    assert channel[1, 1, 1] == pytest.approx(-4.0 / SPINE_SCALE_M)


def test_a_shorter_road_is_padded_by_repeating_its_last_waypoint():
    spine = RoadSpine([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], [3.0, 3.0])
    channel = road3d_channel(_view(spine))
    assert channel.shape == ROAD3D_SHAPE
    for row in channel[2:]:
        np.testing.assert_allclose(row, channel[1], atol=1e-9)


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
    # the node at the car is the spine's middle waypoint: 20 m behind the car
    # the window starts, and the node at the origin is the second one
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
