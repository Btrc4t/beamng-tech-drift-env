"""Tests for the road-as-geometry observation (wrappers.Road3DWrapper).

Game-free: the channels are built straight from a rig-shaped object carrying a
``road_spine_view``, so the fixed waypoint grid, the split at the car, the scaling
and the pass-through are checked without a running game. The view itself is the
rig's ``VehicleRig.road_spine_view`` (core.world.RoadSpine, split by
core.world.road_sides), which test_world.py and test_render3d.py cover.
"""
import math
import types

import gymnasium as gym
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    BEAM_ANGLES,
    BEV_CORRIDOR_MAX,
    BEV_CORRIDOR_MIN,
    BEV_N,
    LIDAR_MAX_DIST,
    N_BEAMS,
    QUANT_STEP_M,
    ROAD3D_LIMIT_M,
    ROAD_BACK_SHAPE,
    ROAD_FRONT_SHAPE,
    SPINE_AHEAD_LINES,
    SPINE_AHEAD_OFFSETS,
    SPINE_BEHIND_LINES,
    SPINE_BEHIND_M,
    SPINE_BEHIND_OFFSETS,
    SPINE_MAX_NODES,
    SPINE_RADIUS_M,
    SPINE_SCALE_M,
)
from beamng_tech_env.core.world import (
    BOX_BOTTOM,
    RoadSpine,
    box_extents,
    ground_base,
    ground_box,
    road_sides,
    to_car_frame,
)
from beamng_tech_env.wrappers import (
    Road3DWrapper,
    bev_to_road,
    neutral_road,
    road_channels,
    road_space,
    road_to_beams,
)

_EGO = np.array([[2.3, 0.95, -0.2], [2.3, 0.95, 1.18], [2.3, -0.95, 1.18],
                 [2.3, -0.95, -0.2], [-2.3, 0.95, -0.2], [-2.3, 0.95, 1.18],
                 [-2.3, -0.95, 1.18], [-2.3, -0.95, -0.2]], float)


def _road_spine(width=8.0, bank=0.0):
    """A straight road running along +x, wide enough and long enough for the whole
    ladder to be sampled, with its centerline through the origin."""
    reach = SPINE_RADIUS_M + SPINE_BEHIND_M
    xs = np.arange(-reach, reach + 1.0, 1.0)
    return RoadSpine([[x, 0.0, bank] for x in xs], [width / 2.0] * len(xs))


def _view(spine, s=None, origin=None, axes=None):
    """A road view in the shape VehicleRig.road_spine_view returns, for a car whose
    frame is the world frame, so the numbers stay easy to read. ``s`` is how far
    along the road that car sits; without it it stands at the middle of it."""
    origin = spine.surface_at(float(spine.s[-1] / 2.0) if s is None else float(s))[0] \
        if origin is None else np.asarray(origin, float)
    axes = np.eye(3) if axes is None else np.asarray(axes, float)
    front, back = road_sides(spine, origin, axes)
    return {"edges": front, "edges_back": back, "ego": ground_base(_EGO),
            "car_height": float(box_extents(_EGO)[2]),
            "travel": np.array([1.0, 0.0, 0.0]),
            "segments": int(front.shape[0] - 1 + back.shape[0])}


def test_the_road_is_carried_as_two_channels_at_the_car():
    space = road_space(gym.spaces.Dict({
        "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
        "bev": gym.spaces.Box(0, 255, (1, 64, 64), np.uint8),
        "beams": gym.spaces.Box(0.0, 1.0, (20,), np.float32),
        "rear_beams": gym.spaces.Box(0.0, 1.0, (5,), np.float32)}))
    assert space.spaces["road_front"].shape == ROAD_FRONT_SHAPE
    assert space.spaces["road_back"].shape == ROAD_BACK_SHAPE
    assert space.spaces["road_front"].dtype == np.float32
    # the ladder the channels are sampled on: the line through the car, then eight
    # lines ahead of it and four behind
    assert ROAD_FRONT_SHAPE == (SPINE_AHEAD_LINES, 2, 3)
    assert ROAD_BACK_SHAPE == (SPINE_BEHIND_LINES, 2, 3)
    assert SPINE_AHEAD_LINES == len(SPINE_AHEAD_OFFSETS) + 1
    assert SPINE_BEHIND_LINES == len(SPINE_BEHIND_OFFSETS)
    assert list(SPINE_AHEAD_OFFSETS) == [1, 2, 4, 7, 12, 20, 33, 54]
    assert list(SPINE_BEHIND_OFFSETS) == [1, 2, 4]
    assert SPINE_MAX_NODES == SPINE_AHEAD_LINES + SPINE_BEHIND_LINES == 12
    assert SPINE_AHEAD_OFFSETS[-1] == SPINE_RADIUS_M
    assert SPINE_BEHIND_OFFSETS[-1] == SPINE_BEHIND_M
    # the road is now carried as geometry: no LiDAR picture of it, and no rear
    # beams read off that picture; a beams channel stays, since its readings come
    # off the road's margin points rather than off the image
    assert "bev" not in space.spaces
    assert "beams" in space.spaces
    assert "rear_beams" not in space.spaces
    assert "rpm" in space.spaces


def test_no_road_reads_as_both_channels_empty():
    road = neutral_road()
    assert road["road_front"].shape == ROAD_FRONT_SHAPE
    assert road["road_back"].shape == ROAD_BACK_SHAPE
    assert np.all(np.concatenate(list(road.values())) == 0.0)
    for key, empty in road_channels(None).items():
        np.testing.assert_array_equal(empty, neutral_road()[key])
    for view in ({"edges": []}, {"edges": np.zeros((0, 2, 3))}, {}):
        for key, empty in road_channels(view).items():
            np.testing.assert_array_equal(empty, neutral_road()[key])
    assert np.all(road_to_beams(road["road_front"], road["road_back"]) == 1.0)


def test_the_first_row_is_the_road_where_the_car_is_on_the_route():
    """The pair heading the front channel is the road's own cross-section at the
    car's place on the route: its length is the width of the road there, and a road
    the car has left stays where the road is instead of being drawn across the car."""
    front, back = road_sides(_road_spine(width=8.0), np.zeros(3), np.eye(3))
    assert front.shape[0] == SPINE_AHEAD_LINES
    assert back.shape[0] == SPINE_BEHIND_LINES
    # the car sits on the centerline, so the cross-section straddles it
    np.testing.assert_allclose(front[0].sum(axis=0), 0.0, atol=1e-9)
    assert np.linalg.norm(front[0, 0] - front[0, 1]) == pytest.approx(8.0)
    # the cross-section is level with the car, not tilted by the road
    assert front[0, 0, 2] == pytest.approx(0.0)
    assert front[0, 1, 2] == pytest.approx(0.0)
    # a road 20 m to the car's left is handed as that road, both margins 20 m away:
    # nothing is invented over the empty ground the car is standing on
    beside = RoadSpine([[x, 20.0, 0.0] for x in np.arange(-20.0, 80.0, 5.0)],
                       [4.0] * 20)
    pair = road_sides(beside, np.zeros(3), np.eye(3))[0][0]
    assert np.all(pair[:, 1] > 0.0)
    assert np.linalg.norm(pair[0] - pair[1]) == pytest.approx(8.0)
    np.testing.assert_allclose(sorted(pair[:, 1]), [16.0, 24.0], atol=1e-9)


def test_the_first_line_runs_across_the_road_not_across_the_car():
    """The line the front channel starts with is the road's cross-section at the
    place the middle of the car's base falls on the road: its midpoint is that
    projection, its direction is the road's sideways direction however the car is
    pointing, and a banked road tilts it with the bank instead of laying it flat in
    the car's ground plane."""
    theta = np.deg2rad(30.0)
    axes = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                     [np.sin(theta), np.cos(theta), 0.0],
                     [0.0, 0.0, 1.0]])
    origin = np.array([50.0, -3.0, 0.0])          # 3 m to the right of the road
    front, _ = road_sides(RoadSpine([[x, 0.0, 0.0] for x in np.arange(0.0, 100.0, 5.0)],
                                    [4.0] * 20), origin, axes)
    foot = np.array([50.0, 0.0, 0.0])            # the base centre projected on the road
    np.testing.assert_allclose((front[0, 0] + front[0, 1]) / 2.0,
                               to_car_frame(foot, origin, axes), atol=1e-9)
    # square to the road, which is 30 degrees off the car's own nose
    line = front[0, 0] - front[0, 1]
    np.testing.assert_allclose(line / np.linalg.norm(line),
                               np.array([math.sin(theta), math.cos(theta), 0.0]),
                               atol=1e-9)
    # a road banked 20 degrees hands the same two points at different heights
    bank = math.radians(20.0)
    up = [[0.0, math.sin(bank), math.cos(bank)] for _ in range(20)]
    banked, _ = road_sides(RoadSpine([[x, 0.0, 0.0] for x in np.arange(0.0, 100.0, 5.0)],
                                     [4.0] * 20, up), origin, axes)
    assert banked[0, 0, 2] != pytest.approx(banked[0, 1, 2], abs=1e-6)
    assert abs(banked[0, 0, 2] - banked[0, 1, 2]) == pytest.approx(2 * 4.0 * math.sin(bank))


def test_the_lines_are_the_ladder_of_route_metres():
    """Row 0 of the front side is the cross-section at the car and row n the line
    SPINE_AHEAD_OFFSETS[n - 1] metres along the route, the back side the same ladder
    going the other way, however the road's own waypoints are spaced."""
    # the route's own waypoints are unevenly spaced: the ladder still samples it at
    # the same distances of route every row
    bumpy = RoadSpine([[-20.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                       [7.0, 1.0, 0.0], [13.0, -2.0, 0.0], [30.0, 0.0, 0.0],
                       [75.0, 3.0, 0.0]], [4.0] * 7)
    front, back = road_sides(bumpy, np.zeros(3), np.eye(3))
    front_centres = (front[..., 0, :] + front[..., 1, :]) / 2.0
    back_centres = (back[..., 0, :] + back[..., 1, :]) / 2.0
    car_arc = float(bumpy.s[2])
    expected = np.concatenate([[car_arc], car_arc + SPINE_AHEAD_OFFSETS])
    # every row sits where the ladder says, whatever the route's own waypoints look
    # like: the gaps between them widen 1, 1, 2, 3, 5, 8, 13, 21 metres
    np.testing.assert_allclose([bumpy.arc_at(point) for point in front_centres],
                               expected, atol=1e-6)
    np.testing.assert_allclose([bumpy.arc_at(point) for point in back_centres],
                               car_arc - SPINE_BEHIND_OFFSETS, atol=1e-6)
    # a waypoint is the pair of margin points of the road at one distance along it
    np.testing.assert_allclose(np.linalg.norm(front[:, 0] - front[:, 1], axis=1),
                               8.0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(back[:, 0] - back[:, 1], axis=1),
                               8.0, atol=1e-6)
    # the whole grid is carried, so nothing is left empty
    assert np.all(np.abs(front).sum(axis=(1, 2)) > 0.0)
    assert np.all(np.abs(back).sum(axis=(1, 2)) > 0.0)


def test_the_road_is_reported_on_a_tenth_metre_grid():
    """Every coordinate of the channels is a whole tenth of a metre of road, whether
    the points came from the road network or from the painted corridor."""
    def on_ladder(channel):
        metres = channel * SPINE_SCALE_M
        on_grid = metres / QUANT_STEP_M - np.round(metres / QUANT_STEP_M)
        assert np.all(np.abs(on_grid) < 1e-6), metres

    xs = np.arange(-20.0, 80.0, 3.7)
    spine = RoadSpine([[x, 0.0, 0.0] for x in xs], [4.13] * len(xs))
    for channel in road_channels(_view(spine, s=40.0)).values():
        on_ladder(channel)
    corridor = np.zeros((BEV_N, BEV_N), np.uint8)
    corridor[18:46, 24:40] = BEV_CORRIDOR_MIN
    for channel in bev_to_road(corridor).values():
        on_ladder(channel)


def test_a_route_that_ends_short_leaves_the_spare_rows_empty():
    spine = RoadSpine([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], [3.0, 3.0])
    road = road_channels(_view(spine, s=0.0))
    assert road["road_front"].shape == ROAD_FRONT_SHAPE
    # the car sits at the start of the road: its own cross-section plus the ladder
    # lines the 10 m of road reaches, 1, 2, 4 and 7 m ahead
    assert np.all(np.abs(road["road_front"][:5]).sum(axis=(1, 2)) > 0.0)
    for row in road["road_front"][5:]:
        np.testing.assert_array_equal(row, 0.0)
    assert np.all(road["road_back"] == 0.0)


def test_the_margin_points_are_scaled_by_the_radius_and_clipped():
    spine = RoadSpine([[0.0, 0.0, 0.0], [SPINE_SCALE_M, 0.0, 0.0]], [4.0, 4.0])
    road = road_channels(_view(spine, s=0.0))
    # the last line the ladder reaches is the edge of the radius, on 1.0 of the
    # channel, and its two margins are 4 m either side of the centerline
    assert road["road_front"][ROAD_FRONT_SHAPE[0] - 1, 0, 0] == pytest.approx(1.0)
    assert road["road_front"][1, 0, 1] == pytest.approx(4.0 / SPINE_SCALE_M)
    assert road["road_front"][1, 1, 1] == pytest.approx(-4.0 / SPINE_SCALE_M)
    far = RoadSpine([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]], [200.0, 200.0])
    clipped = road_channels(_view(far, s=0.0))
    # a road wider than the radius is cut at the channel's bound rather than handed
    # to the model past it
    assert clipped["road_front"][1, 0, 1] == pytest.approx(ROAD3D_LIMIT_M)
    assert clipped["road_front"][1, 1, 1] == pytest.approx(-ROAD3D_LIMIT_M)
    assert min(c.min() for c in clipped.values()) >= -ROAD3D_LIMIT_M
    assert max(c.max() for c in clipped.values()) <= ROAD3D_LIMIT_M
    assert max(c.max() for c in clipped.values()) <= ROAD3D_LIMIT_M


def test_the_road_is_read_off_a_recorded_bev_corridor():
    """A dataset collected without the geometry channels still shows the route's
    road as the corridor painted on its BEV, and that is enough to rebuild the
    margin points of it on the same grid."""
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
    road = bev_to_road(image)
    front, back = road["road_front"], road["road_back"]
    assert front.shape == ROAD_FRONT_SHAPE
    assert back.shape == ROAD_BACK_SHAPE
    assert np.all(np.abs(front) <= ROAD3D_LIMIT_M)
    # the raster carries no height, so the road it describes lies in the plane of
    # the car's own ground
    assert np.all(front[..., 2] == 0.0)
    assert np.all(back[..., 2] == 0.0)
    # the raster only reaches 40 m, so the ladder lines past that stay empty while
    # the ones it does cover land where the ladder says
    real = np.nonzero(np.abs(front).sum(axis=(1, 2)) > 0.0)[0]
    assert real[0] == 0
    assert np.all(real == np.arange(real.size))
    assert real[-1] < SPINE_AHEAD_LINES
    ahead_at = np.concatenate([[0.0], SPINE_AHEAD_OFFSETS])[:real.size]
    np.testing.assert_allclose(front[real][:, 0, 0] * SPINE_SCALE_M,
                               ahead_at, atol=QUANT_STEP_M)
    np.testing.assert_allclose(front[real][:, 1, 0] * SPINE_SCALE_M,
                               ahead_at, atol=QUANT_STEP_M)
    assert front[real[-1], 0, 0] * SPINE_SCALE_M <= LIDAR_MAX_DIST
    # the margins are the edges of the painted corridor, about 8 m apart
    assert (front[real][:, 0, 1] - front[real][:, 1, 1]).max() * SPINE_SCALE_M > 6.0
    # the road the raster describes reaches behind the car too, on the same ladder
    behind = np.nonzero(np.abs(back).sum(axis=(1, 2)) > 0.0)[0]
    np.testing.assert_allclose(back[behind][:, 0, 0] * SPINE_SCALE_M,
                               -SPINE_BEHIND_OFFSETS[:behind.size],
                               atol=QUANT_STEP_M)
    # nothing painted on the grid reads as no road at all
    empty = bev_to_road(np.zeros((1, BEV_N, BEV_N), np.uint8))
    assert np.all(np.concatenate(list(empty.values())) == 0.0)


def test_a_drift_turns_the_raster_road_back_into_the_car_frame():
    """The corridor is painted on the travel-aligned grid, while the live channels
    are built in the car's own frame: an episode recorded while drifting has its
    road turned by the drift angle so both routes hand the policy the same frame."""
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    image = np.zeros((BEV_N, BEV_N), np.uint8)
    for row in range(BEV_N):
        ahead = LIDAR_MAX_DIST - (row + 0.5) * cell
        if ahead < -SPINE_BEHIND_M:
            continue
        lo = int((LIDAR_MAX_DIST - 4.0) / cell)
        hi = int((LIDAR_MAX_DIST + 4.0) / cell)
        image[row, lo:hi + 1] = BEV_CORRIDOR_MAX
    grid_road = bev_to_road(image)
    drifted = bev_to_road(image, np.array([0.5], np.float32),
                          np.array([0.8], np.float32), np.array([0.25], np.float32))
    # the corridor runs straight down the grid's forward axis, so in grid axes the
    # road is centred on it
    assert np.allclose((grid_road["road_front"][..., 0, 1]
                        + grid_road["road_front"][..., 1, 1]) / 2.0, 0.0, atol=1e-6)
    turned = drifted["road_front"]
    real = np.nonzero(np.abs(turned).sum(axis=(1, 2)) > 0.0)[0]
    # drifting 29 degrees: that same road now runs beside the car rather than ahead
    # of it, and every point keeps its distance from the car
    for row in real:
        np.testing.assert_allclose(np.linalg.norm(turned[row], axis=1),
                                   np.linalg.norm(grid_road["road_front"][row], axis=1),
                                   atol=1e-6)
    assert np.abs(turned[real][-1][0, 1]) * SPINE_SCALE_M > 5.0
    assert abs(turned[real][-1][0, 0]) < grid_road["road_front"][real[-1]][0, 0]
    # with no drift the two agree, and a frame count keeps the shape
    same = bev_to_road(image, np.zeros(1))
    np.testing.assert_allclose(same["road_front"], grid_road["road_front"], atol=1e-9)
    stacked = bev_to_road(np.stack([image, image])[:, None], np.zeros(2))
    assert stacked["road_front"].shape == (2,) + ROAD_FRONT_SHAPE
    assert stacked["road_back"].shape == (2,) + ROAD_BACK_SHAPE


def test_the_beams_of_a_road_are_read_off_its_footprint():
    """Margin points give the beams a beams model reads: each bearing is cut where
    its ray leaves the ribbon, in the car's ground plane, and the road's height does
    not enter the calculation."""
    spine = _road_spine()
    road = road_channels(_view(spine))
    beams = road_to_beams(road["road_front"], road["road_back"])
    assert beams.shape == (N_BEAMS,)
    assert np.all((beams >= 0.0) & (beams <= 1.0))
    # the road runs past the beam range, so the straight-ahead reading is the full one
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))
    assert beams[ahead] == pytest.approx(1.0)
    back = int(np.argmin(np.abs(BEAM_ANGLES + 180.0)))
    # the ribbon stops SPINE_BEHIND_M metres behind the car
    assert beams[back] == pytest.approx(SPINE_BEHIND_M / LIDAR_MAX_DIST)
    # a bearing that points off the road is cut at the margin its ray crosses,
    # reported down the half metre ladder (the margin is crossed at 4.02 m)
    side = int(np.argmin(np.abs(BEAM_ANGLES - 84.0)))
    assert beams[side] == pytest.approx(4.0 / LIDAR_MAX_DIST)
    # the same road banked up has the same footprint, so the beams do not change
    banked = road_channels(_view(_road_spine(bank=3.0)))
    np.testing.assert_allclose(
        road_to_beams(banked["road_front"], banked["road_back"]), beams, atol=1e-6)
    # a road the car is standing beside cuts every beam where it starts
    off = RoadSpine([[x, 30.0, 0.0] for x in np.arange(-20.0, 80.0, 5.0)],
                    [4.0] * 20)
    off_road = road_channels(_view(off, s=100.0))
    assert np.all(road_to_beams(off_road["road_front"], off_road["road_back"]) == 0.0)


def test_the_forward_beam_points_where_the_car_is_going():
    """A beam's zero bearing is the direction of travel, not the way the nose
    points: turning the road by the drift angle and leaving the bearings at the
    nose gives the same readings as keeping the road and turning the bearings."""
    road = road_channels(_view(_road_spine()))
    front, back = road["road_front"], road["road_back"]
    drift = 72.0
    theta = np.deg2rad(drift)
    turned = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                       [np.sin(theta), np.cos(theta), 0.0],
                       [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(
        road_to_beams(front, back, [np.cos(theta), np.sin(theta)]),
        road_to_beams(front @ turned, back @ turned), atol=1e-6)
    beams = road_to_beams(front, back, [np.cos(theta), np.sin(theta)])
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))          # straight down the travel
    nose = int(np.argmin(np.abs(BEAM_ANGLES + drift)))   # straight at the nose
    # direction is cut at the margin (4.21 m, reported as 4.2 m) while the one the
    # nose points at runs along it
    assert beams[ahead] == pytest.approx(4.2 / LIDAR_MAX_DIST)
    assert beams[nose] == pytest.approx(1.0)
    # without a travel direction the bearings start at the nose, which for a road
    # running along the nose is the full range
    assert road_to_beams(front, back)[ahead] == pytest.approx(1.0)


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
            road_spine_view=lambda: _view(spine, s=20.0) if view is None else view)
        self.steps = 0

    def reset(self, seed=None, options=None):
        return {"rpm": np.array([0.3], np.float32),
                "bev": np.zeros((1, 64, 64), np.uint8)}, {}

    def step(self, action):
        self.steps += 1
        return {"rpm": np.array([0.4], np.float32),
                "bev": np.zeros((1, 64, 64), np.uint8)}, 1.0, False, False, {}


def test_the_wrapper_adds_the_channels_from_the_rig():
    env = Road3DWrapper(_FakeEnv())
    assert env.view_3d is True
    obs, _ = env.reset()
    assert obs["road_front"].shape == ROAD_FRONT_SHAPE
    assert obs["road_back"].shape == ROAD_BACK_SHAPE
    assert obs["road_front"].dtype == np.float32
    obs, _, _, _, _ = env.step(np.zeros(2, np.float32))
    assert obs["road_front"].shape == ROAD_FRONT_SHAPE
    assert obs["road_back"].shape == ROAD_BACK_SHAPE
    # the cross-section under the car heads the front channel, and the road behind
    # it starts 1 m back
    assert obs["road_front"][0, 0, 0] == pytest.approx(0.0)
    assert abs(obs["road_front"][0, 0, 1]) == pytest.approx(3.5 / SPINE_SCALE_M, rel=1e-5)
    assert obs["road_back"][0, 0, 0] == pytest.approx(-1.0 / SPINE_SCALE_M, rel=1e-3)
    # the road's own height above the ground plane is carried too, on the tenth
    # metre grid: the spine falls from 0.2 m at the car to 0 m 40 m ahead, and the
    # last line the ladder reaches is 33 m out, where the road is 0.165 m lower
    assert obs["road_front"][0, 0, 2] == pytest.approx(0.0)
    assert obs["road_front"][7, 0, 2] == pytest.approx(-0.2 / SPINE_SCALE_M, rel=1e-3)


def test_a_road_computed_upstream_is_left_alone():
    hand = {"road_front": np.ones(ROAD_FRONT_SHAPE, np.float32),
            "road_back": np.ones(ROAD_BACK_SHAPE, np.float32)}

    class _HostEnv(_FakeEnv):
        """Like the game's host: the observation already carries the channels."""

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            obs.update(hand)
            return obs, reward, done, truncated, info

    obs, _, _, _, _ = Road3DWrapper(_HostEnv()).step(np.zeros(2, np.float32))
    for key, channel in hand.items():
        np.testing.assert_array_equal(obs[key], channel)


def test_the_rig_view_levels_the_road_with_the_car_and_reports_travel():
    """VehicleRig.road_spine_view: the two sides of the road and the face the car
    stands on, in the car frame whose origin is the middle of that face, with the
    road's height anchored at the car so the surface under it is the plane the car
    rests on, and the view aimed along the direction the car is going. The rig's game
    calls are stubbed, so this runs without BeamNG."""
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
    # the route is 40 m long, so the ladder reaches 1, 2, 4, 7, 12, 20 and 33 m
    # ahead and nothing behind the car
    assert view["edges"].shape == (8, 2, 3)
    assert view["edges_back"].shape == (0, 2, 3)
    assert view["segments"] == 7
    # the box sinks 0.2 m below the road's own height at the car: the view lifts
    # the ribbon by that much, so the car rests on the surface it is drawn on
    np.testing.assert_allclose(view["edges"][0, 0], [0.0, 4.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(view["edges"][0, 1], [0.0, -4.0, 0.0], atol=1e-9)
    # the grade is kept: the furthest line the ladder reaches is 33 m of arc ahead,
    # where the road is 0.825 m higher than at the car
    np.testing.assert_allclose(view["edges"][7, 0], [33.0, 4.0, 0.825], rtol=1e-3)
    box = view["ego"]
    assert box.shape == (4, 3)  # the base only, not the whole bounding box
    assert box[:, 2].min() == pytest.approx(0.0)
    assert box[:, 0].max() == pytest.approx(2.3)
    assert box[:, 1].max() == pytest.approx(0.95)
    assert view["car_height"] == pytest.approx(1.38)
    # the camera's direction: heading (1, 0, 0) turned by the 45 deg drift angle
    np.testing.assert_allclose(view["travel"],
                               [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0],
                               atol=1e-9)


def test_a_car_off_the_centerline_gets_the_road_as_it_sees_it():
    """The pair at the front of the channel is drawn through the car, not through
    the road's centerline: a car standing 3 m to the left of the centerline of an
    8 m wide road has one margin 1 m to its left and the other 7 m to its right.
    """
    from beamng_tech_env.core.rig import VehicleRig

    rig = VehicleRig.__new__(VehicleRig)
    rig.vehicle = types.SimpleNamespace(
        state={"pos": [0.0, 3.0, 1.0], "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]})
    rig.beamng = None
    rig.road_spine = lambda: RoadSpine([[0.0, 0.0, 1.0], [60.0, 0.0, 1.0]], [4.0, 4.0])
    rig._route_s = 0.0
    rig._ego_local_box = np.array([[2.3, 0.95, 0.0], [2.3, 0.95, 1.0],
                                   [2.3, -0.95, 1.0], [2.3, -0.95, 0.0],
                                   [-2.3, 0.95, 0.0], [-2.3, 0.95, 1.0],
                                   [-2.3, -0.95, 1.0], [-2.3, -0.95, 0.0]], float)
    rig._bev_rotation_angle = lambda drift=None: 0.0
    pair = rig.road_spine_view()["edges"][0]
    assert pair[0, 1] == pytest.approx(1.0)
    assert pair[1, 1] == pytest.approx(-7.0)
    assert np.linalg.norm(pair[0] - pair[1]) == pytest.approx(8.0)
    # the line the pair makes still runs through the middle of the car's base
    assert np.linalg.norm(np.cross(pair[0], pair[1])) < 1e-9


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
            self.rig = types.SimpleNamespace(
                road_spine_view=lambda: _view(spine, s=0.0))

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
    assert set(obs) == {"rpm", "beams", "road_front", "road_back"}
    assert obs["road_front"].shape == ROAD_FRONT_SHAPE
    assert obs["road_back"].shape == ROAD_BACK_SHAPE
    assert wrapped.observation_space.spaces.keys() == {
        "rpm", "beams", "road_front", "road_back"}


def test_the_road_geometry_wrapper_refuses_a_cut_bev_below_it():
    """A cut BEV is read off the BEV image, which a road-as-geometry episode no
    longer builds at all, so stacking it under the road channels is a layout that
    cannot run: it is refused where it is built rather than failing on a missing
    key mid-episode. The beams are not refused: they read the road's margin
    points, so they do not need the image."""
    from beamng_tech_env.wrappers import BeamsWrapper, QuarterBEVWrapper

    with pytest.raises(ValueError, match="BEV image"):
        Road3DWrapper(QuarterBEVWrapper(_FakeEnv()))
    Road3DWrapper(BeamsWrapper(_FakeEnv()))


def test_beams_under_the_road_are_the_road_beams():
    """--road-3d and --beams together: the beams the policy is handed are the
    road's own readings, and the LiDAR raster they used to come from is not
    needed for them."""
    from beamng_tech_env.wrappers import BeamsWrapper

    spine = _road_spine(width=8.0)
    view = _view(spine)
    rig = types.SimpleNamespace(road_spine_view=lambda: view, bev_needed=True)

    class _Game(gym.Env):
        def __init__(self):
            super().__init__()
            self.rig = rig
            self.observation_space = gym.spaces.Dict({
                "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
                "drift_angle": gym.spaces.Box(-math.pi, math.pi, (1,),
                                             np.float32)})
            self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        def reset(self, seed=None, options=None):
            bev = np.zeros((1, BEV_N, BEV_N), np.uint8)
            bev[0, 4, 32] = 200       # a wall beside the road the LiDAR sees
            return {"bev": bev, "drift_angle": np.array([0.0], np.float32)}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    channels = road_channels(view)
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))
    expected = road_to_beams(channels["road_front"], channels["road_back"],
                             view["travel"])
    obs, _ = Road3DWrapper(BeamsWrapper(_Game())).reset()
    assert "bev" not in obs and "beams" in obs
    np.testing.assert_allclose(obs["beams"], expected, atol=1e-6)
    # the opt-in reading still comes off the raster, and the wall beside the road
    # cuts it where the road's own beams are not cut at all
    raster = Road3DWrapper(BeamsWrapper(_Game(), lidar=True)).reset()[0]["beams"]
    assert expected[ahead] == pytest.approx(1.0)
    assert raster[ahead] < expected[ahead]


def test_a_road_geometry_rig_builds_no_bev_at_all():
    """The wrapper turns the raster off on the rig below it, and the rig then does
    none of the work behind it: the LiDAR cloud is not polled, nothing is binned
    onto the grid and no corridor is painted. The reward's on-road test is a
    separate raster and is untouched.

    The stub vehicle has no game behind it, so the LiDAR poll is replaced by a
    counter: what is checked is that it runs while a BEV is wanted and not once
    when it is not."""
    from beamng_tech_env.core.rig import VehicleRig

    class _StubVehicle:
        sensors = {"electrics": {"rpm": 1500.0, "maxrpm": 7000.0,
                                 "is_shifting": False, "gear": 3,
                                 "steering": 0.0}}
        state = {"pos": np.zeros(3), "vel": np.zeros(3),
                 "dir": np.array([1.0, 0.0, 0.0]),
                 "up": np.array([0.0, 0.0, 1.0]), "time": 1.0}

    class _StubEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.rig = VehicleRig()
            self.rig.vehicle = _StubVehicle()
            self.polls = []
            self.rig.poll_lidar_points = (
                lambda: self.polls.append(1) or np.zeros((0, 3)))
            self.rig._bev_up = lambda: np.array([0.0, 0.0, 1.0])
            self.rig._route_corridor = lambda state, angle=None, n=BEV_N: None
            self.rig.read_ffb = lambda: 0.0
            self.observation_space = gym.spaces.Dict({
                "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8)})
            self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        def reset(self, seed=None, options=None):
            return self.rig.get_obs(), {}

        def step(self, action):
            return self.rig.get_obs(), 0.0, False, False, {}

    env = _StubEnv()
    obs, _ = env.reset()
    assert "bev" in obs
    assert len(env.polls) == 1, "the LiDAR was not polled while a BEV is wanted"
    wrapped = Road3DWrapper(env)
    assert env.rig.bev_needed is False
    obs, _, _, _, _ = wrapped.step(np.zeros(2, np.float32))
    assert "bev" not in obs
    assert len(env.polls) == 1, "the LiDAR was polled although no BEV is wanted"
    # the env below still has to describe itself honestly: the passive env
    # checker asserts that the frame the rig returns has exactly the keys its
    # own space declares
    assert "bev" not in env.observation_space.spaces
    assert "bev" not in wrapped.observation_space.spaces
    assert set(("road_front", "road_back")) <= set(
        wrapped.observation_space.spaces)


def test_a_rig_wanted_as_geometry_builds_no_lidar(monkeypatch):
    """A rig whose observation carries no raster gets no LiDAR at all.

    The game scans every sensor it has in each tick of its per-frame sensor
    pass, whether or not anyone reads the point cloud, and keeps tens of
    megabytes of shared memory open for it. A road-as-geometry policy never
    reads a cloud, so the sensor is not created; a run that changes its mind
    about the raster still gets one, because _build_bev makes it on demand.
    """
    from beamng_tech_env.core import rig as rig_module
    from beamng_tech_env.core.rig import VehicleRig

    built = []

    class _RecordLidar:
        point_cloud_shmem = None
        colour_shmem = None

        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

        def remove(self):
            pass

    monkeypatch.setattr(rig_module, "Lidar", _RecordLidar)
    vehicle = types.SimpleNamespace(
        is_connected=lambda: True,
        connect=lambda beamng: None,
        set_shift_mode=lambda mode: None,
        queue_lua_command=lambda lua, response=False: 540.0,
        sensors=types.SimpleNamespace(attach=lambda name, sensor: None),
    )

    rig = VehicleRig()
    rig.bev_needed = False
    rig.attach(vehicle, object())
    assert rig.lidar is None
    assert built == [], "a rig with no BEV channel still created a LiDAR"

    # the same rig asked back for a raster makes the sensor on demand
    rig.bev_needed = True
    rig._make_lidar()
    assert rig.lidar is not None and len(built) == 1

    rig.remove_lidar()
    assert rig.lidar is None
