"""Pure-math tests for the LiDAR bird's-eye view (``lidar_bev``).

These tests do not launch BeamNG.drive; they feed a synthetic point cloud to
``lidar_bev`` and check the height filtering: the height axis is centred on the
street level, reaches BEV_Z_RANGE metres above it and BEV_DOWN_RANGE metres
below it, and never reads below BEV_MIN_LEVEL, so the road surface reads the
middle of the scale, a curb, a wall or a ceiling above it are handled as the
correction expects, and the road the route runs on is painted on the grid
(obs.draw_route_corridor) wherever the road is clear.
"""
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    BEV_CORRIDOR_MAX,
    BEV_CORRIDOR_MIN,
    BEV_CURB_HEIGHT,
    BEV_CURB_LEVEL,
    BEV_DOWN_RANGE,
    BEV_LEVELS_PER_M,
    BEV_MAX_HEIGHT,
    BEV_MIN_LEVEL,
    BEV_N,
    BEV_N_RAW,
    BEV_ROAD_LEVEL,
    BEV_ROAD_LIDAR_MAX,
    BEV_ROAD_Z_HALF,
    BEV_Z_RANGE,
    CAR_LEN,
    CAR_MASK_LAG_MAX,
    CAR_MASK_LAG_S,
    CAR_WID,
    DAMAGE_HIT_DELTA,
    LIDAR_MAX_DIST,
    TRAVEL_ALIGN_MIN_KPH,
)
from beamng_tech_env.core.obs import (
    bev_rotation_angle,
    bev_to_obs,
    car_body_box,
    downscale_bev,
    draw_route_corridor,
    lidar_bev,
    reanchor_bev,
    road_levels,
)

N = BEV_N
R = LIDAR_MAX_DIST

# car at the origin, facing +X, up +Z, no drift: the point->car rotation is the
# identity and the grid rotation is th = pi/2, so dx = -y and dy = x
STATE = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}
DRIFT = {"angle": 0.0}


def obs_rc(x, y):
    """Map a world (x, y) at the car's location to the BEV obs (row, col).

    Mirrors ``lidar_bev``: the grid row is flipped (row = N-1-iy), the column is
    ix. Only valid for the fixed STATE/DRIFT above (slip = 0).
    """
    ix = int((-y + R) * N / (2 * R))
    iy = int((x + R) * N / (2 * R))
    return N - 1 - iy, ix


def render(points, drift=None):
    """The observation BEV: the LiDAR's raw grid pooled down to the obs size."""
    pc = np.asarray(points, dtype=np.float32)
    raw = lidar_bev(pc, STATE, drift if drift is not None else DRIFT)
    return bev_to_obs(downscale_bev(raw))[0]


def test_road_is_road_level():
    obs = render([[10.0, 0.0, 0.0]])
    r, c = obs_rc(10.0, 0.0)
    assert obs[r, c] == BEV_ROAD_LEVEL


def test_ceiling_only_cell_is_not_an_obstacle():
    # a return above the top of the height range (a tunnel/overpass ceiling) is
    # dropped, leaving the cell at the street level rather than a raised cell
    obs = render([[20.0, 5.0, BEV_MAX_HEIGHT + 3.0]])
    r, c = obs_rc(20.0, 5.0)
    assert obs[r, c] == BEV_ROAD_LEVEL


def test_ceiling_above_the_range_does_not_override_road():
    # a cell with both a road return and a ceiling above the range shows the
    # street level: the ceiling is dropped, the road is the street level
    obs = render([[10.0, 0.0, 0.0], [10.0, 0.0, BEV_MAX_HEIGHT + 3.0]])
    r, c = obs_rc(10.0, 0.0)
    assert obs[r, c] == BEV_ROAD_LEVEL


def test_height_is_measured_from_the_street_level():
    # the middle of the range is the street level, not the car: the car sits
    # ~0.5 m above the road, so a point below the car is still above the street
    obs = bev_to_obs(downscale_bev(lidar_bev(np.array([[10.0, 0.0, -0.3]], np.float32),
                                           STATE, DRIFT, street_z=-0.5)))[0]
    r, c = obs_rc(10.0, 0.0)
    # a 20 cm curb: the street level plus 20 cm at ~2.4 cm per step
    assert obs[r, c] == BEV_ROAD_LEVEL + round(0.2 * BEV_LEVELS_PER_M)
    # a return 1 m below the street reads below it: the scale has room for it
    assert render([[10.0, 0.0, -1.0]])[obs_rc(10.0, 0.0)] < BEV_ROAD_LEVEL
    # a return deeper than the axis reaches stops at the floor of the scale
    # rather than at its bottom, leaving the values under it for the route line
    assert (render([[10.0, 0.0, -BEV_Z_RANGE - 1.0]])[obs_rc(10.0, 0.0)]
            == BEV_MIN_LEVEL)


def test_below_the_street_the_axis_is_shorter_but_the_same_step():
    # the axis reaches BEV_DOWN_RANGE metres below the street, at the same
    # height per step as above it, and bottoms out exactly on the floor
    assert BEV_DOWN_RANGE < BEV_Z_RANGE
    deep = render([[10.0, 0.0, -BEV_DOWN_RANGE]])[obs_rc(10.0, 0.0)]
    half = render([[10.0, 0.0, -BEV_DOWN_RANGE / 2.0]])[obs_rc(10.0, 0.0)]
    assert deep == BEV_MIN_LEVEL
    assert deep < half < BEV_ROAD_LEVEL
    assert BEV_ROAD_LEVEL - half == round(BEV_DOWN_RANGE / 2 * BEV_LEVELS_PER_M)
    assert BEV_ROAD_LEVEL - deep == round(BEV_DOWN_RANGE * BEV_LEVELS_PER_M)


def test_curb_sticks_out_of_the_street():
    # the height axis runs from the floor BEV_MIN_LEVEL up to 255 over the
    # metres it reaches, so a curb stands a handful of steps above the street
    # rather than being clipped to it
    obs = render([[10.0, 0.0, BEV_CURB_HEIGHT]])
    r, c = obs_rc(10.0, 0.0)
    assert obs[r, c] >= BEV_ROAD_LEVEL + BEV_CURB_LEVEL > BEV_ROAD_LEVEL


def test_low_obstacle_is_kept():
    # a return above the street level (a wall/curb) is a real obstacle and
    # must read above the road
    obs = render([[-10.0, 0.0, 1.0]])
    r, c = obs_rc(-10.0, 0.0)
    assert obs[r, c] > BEV_ROAD_LEVEL


def test_tall_wall_is_kept():
    # a wall taller than the range still reads as an obstacle: it has
    # returns from the ground up, so the per-cell max keeps the low ones and the
    # height cap only trims the top, not the detection
    wall = [[10.0, 0.0, z] for z in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
    obs = render(wall)
    r, c = obs_rc(10.0, 0.0)
    assert obs[r, c] > BEV_ROAD_LEVEL


def test_ceiling_filter_threshold_is_respected():
    # a return just below the limit is kept; just above it is dropped
    kept = render([[10.0, 0.0, BEV_MAX_HEIGHT - 0.1]])
    dropped = render([[10.0, 0.0, BEV_MAX_HEIGHT + 0.1]])
    r, c = obs_rc(10.0, 0.0)
    assert kept[r, c] > BEV_ROAD_LEVEL
    assert dropped[r, c] == BEV_ROAD_LEVEL


def test_car_body_returns_are_dropped():
    # the car's own body returns (the roof LiDAR catches the car, mostly the
    # rear) are dropped at the point-cloud stage: a return inside the body
    # box (x/y footprint AND the body-height z band) leaves its cell at the
    # street level, not a raised obstacle
    obs = render([[0.0, 0.0, 1.2]])            # on the roof, in the body box
    r, c = obs_rc(0.0, 0.0)
    assert obs[r, c] == BEV_ROAD_LEVEL
    r, c = obs_rc(-2.0, 0.0)                   # rear body (spoiler), in the box
    assert render([[-2.0, 0.0, 1.2]])[r, c] == BEV_ROAD_LEVEL
    # the roof line and the spoiler sit above the old 1.4 m top of the band,
    # so they used to survive the mask and paint the car into the grid
    for z in (1.5, 1.7):
        for x in (-2.0, 2.0):
            assert render([[x, 0.0, z]])[obs_rc(x, 0.0)] == BEV_ROAD_LEVEL


def test_return_below_body_band_is_kept():
    # a return in the x/y footprint but below the body-height z band (the
    # road, a low curb) is not the car's body: it survives the filter and
    # reads as road/obstacle, not dropped
    obs = render([[0.0, 0.0, 0.5]])            # in the x/y box, z below the band
    r, c = obs_rc(0.0, 0.0)
    assert obs[r, c] > BEV_ROAD_LEVEL


def test_wall_at_car_edge_is_kept():
    # a wall inside the enlarged x/y box but below the body-height z band is
    # not the car's body: its points survive the filter (the z band, not the
    # x/y box, keeps them) and read as an obstacle
    wall = [[2.5, y, 0.5] for y in np.linspace(-2.0, 2.0, 21)]
    obs = render(wall)
    r, c = obs_rc(2.5, 0.0)
    assert obs[r, c] > BEV_ROAD_LEVEL
    # a wall just outside the x/y box (at body height) is kept too
    wall = [[3.5, y, 1.2] for y in np.linspace(-2.0, 2.0, 21)]
    obs = render(wall)
    r, c = obs_rc(3.5, 0.0)
    assert obs[r, c] > BEV_ROAD_LEVEL


def test_car_body_box_rear_reach_scales_with_speed():
    # at rest the mask is the plain footprint; moving grows the rear reach by
    # speed * CAR_MASK_LAG_S, capped at CAR_MASK_LAG_MAX, and the front reach
    # never grows (the cloud is never newer than the pose)
    assert car_body_box({"angle": 0.0}) == (CAR_LEN / 2, CAR_LEN / 2, CAR_WID / 2)
    fwd, back, lat = car_body_box({"angle": 0.0, "airSpeed": 100.0})
    assert fwd == CAR_LEN / 2
    assert back == pytest.approx(CAR_LEN / 2 + 100.0 / 3.6 * CAR_MASK_LAG_S)
    assert lat == CAR_WID / 2
    assert car_body_box({"airSpeed": 1000.0})[1] == CAR_LEN / 2 + CAR_MASK_LAG_MAX
    # reversing: the captured body trails ahead of the pose, so the extra reach
    # moves to the front instead of the rear
    fwd, back, lat = car_body_box({"airSpeed": 100.0, "reversing": True})
    assert fwd == pytest.approx(CAR_LEN / 2 + 100.0 / 3.6 * CAR_MASK_LAG_S)
    assert back == CAR_LEN / 2
    assert lat == CAR_WID / 2


def test_body_returns_behind_are_dropped_at_speed():
    # the cloud is a little older than the pose the grid is built from, so the
    # body's trailing edge sits further back than the footprint: without the
    # speed-scaled rear reach it reads as a phantom obstacle behind the car
    behind = [[-3.5, 0.0, 1.2]]
    r, c = obs_rc(-3.5, 0.0)
    assert render(behind)[r, c] > BEV_ROAD_LEVEL          # stopped: not the body
    assert render(behind, {"angle": 0.0, "airSpeed": 100.0})[r, c] == BEV_ROAD_LEVEL
    # ahead of the car the box does not grow: a return at body height just
    # outside the footprint is a real obstacle (a car ahead), not the ego body
    r, c = obs_rc(3.5, 0.0)
    assert render([[3.5, 0.0, 1.2]], {"angle": 0.0, "airSpeed": 100.0})[r, c] \
        > BEV_ROAD_LEVEL
    # in reverse the extra reach is at the front, so the same points flip
    reversing = {"angle": 0.0, "airSpeed": 100.0, "reversing": True}
    assert render([[3.5, 0.0, 1.2]], reversing)[obs_rc(3.5, 0.0)] == BEV_ROAD_LEVEL
    assert render([[-3.5, 0.0, 1.2]], reversing)[obs_rc(-3.5, 0.0)] > BEV_ROAD_LEVEL


# -- BEV rotation (damped below TRAVEL_ALIGN_MIN_KPH) ------------------------

def test_rotation_angle_damps_below_limit():
    # at rest the grid stays unrotated; below the limit only a fraction of
    # the drift angle is applied (airSpeed / TRAVEL_ALIGN_MIN_KPH)
    assert bev_rotation_angle({"angle": 30.0, "airSpeed": 0.0}) == 0.0
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": TRAVEL_ALIGN_MIN_KPH / 2.0}) == 15.0
    assert bev_rotation_angle({"angle": 30.0}) == 0.0  # no airSpeed -> 0
    # at and above the limit the full drift angle is used
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": TRAVEL_ALIGN_MIN_KPH}) == 30.0
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": TRAVEL_ALIGN_MIN_KPH + 1.0}) == 30.0
    assert bev_rotation_angle({"angle": -45.0, "airSpeed": 100.0}) == -45.0


def test_rotation_angle_reversing_in_reverse_gear_is_0():
    # moving backwards in gear -1: unrotated, the grid stays aligned with
    # the car's heading (independent of the drift angle)
    assert bev_rotation_angle(
        {"angle": 0.0, "airSpeed": 50.0, "reversing": True}, -1) == 0.0
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": 50.0, "reversing": True}, -1) == 0.0
    # moving backwards in any other gear: the alignment is kept (damped
    # below the speed limit, full above it)
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": 50.0, "reversing": True}, 1) == 30.0
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": 5.0, "reversing": True}, 1) \
        == 30.0 * (5.0 / TRAVEL_ALIGN_MIN_KPH)
    # not reversing: the drift angle is used (any gear)
    assert bev_rotation_angle(
        {"angle": 30.0, "airSpeed": 50.0, "reversing": False}, -1) == 30.0


def test_rotation_angle_freezes_on_damage():
    # a step that registers a hit has no reliable travel direction (the car
    # bounces and spins), so the previous step's rotation is reused unchanged
    assert bev_rotation_angle({"angle": 150.0, "airSpeed": 40.0}, 3,
                              damage_delta=DAMAGE_HIT_DELTA,
                              prev_angle=30.0) == 30.0
    # the freeze beats the other gates: neither the at-rest damping nor the
    # reverse-gear rule re-derives the rotation from the crash pose
    assert bev_rotation_angle({"angle": 150.0, "airSpeed": 0.0}, 3,
                              damage_delta=100.0, prev_angle=30.0) == 30.0
    assert bev_rotation_angle({"angle": 150.0, "airSpeed": 40.0,
                              "reversing": True}, -1,
                              damage_delta=100.0, prev_angle=30.0) == 30.0
    # a scratch below the hit threshold is not a crash: the drift reading applies
    assert bev_rotation_angle({"angle": 150.0, "airSpeed": 40.0}, 3,
                              damage_delta=DAMAGE_HIT_DELTA / 2,
                              prev_angle=30.0) == 150.0
    # with no previous rotation there is nothing to reuse
    assert bev_rotation_angle({"angle": 150.0, "airSpeed": 40.0}, 3,
                              damage_delta=100.0) == 150.0


def test_bev_rotation_override_matches_drift():
    # the caller-supplied rotation is equivalent to the drift-derived one
    pts = [[10.0, 5.0, 0.0], [-8.0, -3.0, 0.5], [3.0, -12.0, 1.0]]
    drift = {"angle": 30.0, "airSpeed": 50.0}
    pc = np.asarray(pts, dtype=np.float32)
    override = bev_to_obs(downscale_bev(
        lidar_bev(pc, STATE, drift, rotation_angle=30.0)))[0]
    assert np.array_equal(override, render(pts, drift))


def test_bev_damage_freeze_reuses_previous_rotation():
    # on a hit step the grid is the previous step's grid, not the one the crash
    # pose would give (the rig caches and freezes the rotation, see _bev_rotation_angle)
    pts = [[10.0, 5.0, 0.0], [-8.0, -3.0, 0.5], [3.0, -12.0, 1.0]]
    crash = {"angle": 150.0, "airSpeed": 40.0}
    frozen = bev_rotation_angle(crash, 3, damage_delta=5.0, prev_angle=30.0)
    pc = np.asarray(pts, dtype=np.float32)
    with_freeze = bev_to_obs(downscale_bev(
        lidar_bev(pc, STATE, crash, rotation_angle=frozen)))[0]
    assert np.array_equal(with_freeze, render(pts, {"angle": 30.0,
                                                    "airSpeed": 50.0}))
    assert not np.array_equal(with_freeze, render(pts, crash))


def test_bev_rotation_damps_below_limit():
    # a drift at a crawl: the grid is rotated by a fraction of the drift
    # angle (airSpeed / TRAVEL_ALIGN_MIN_KPH) - the same render as the scaled
    # angle at full speed
    pts = [[10.0, 5.0, 0.0], [-8.0, -3.0, 0.5], [3.0, -12.0, 1.0]]
    speed = 5.0
    low = render(pts, {"angle": 30.0, "airSpeed": speed})
    scaled = render(pts, {"angle": 30.0 * speed / TRAVEL_ALIGN_MIN_KPH,
                          "airSpeed": 100.0})
    assert np.array_equal(low, scaled)


def test_bev_rotated_above_limit():
    # the same drift at speed: the grid is rotated by the drift angle, so it
    # differs from the unrotated render
    pts = [[10.0, 5.0, 0.0], [-8.0, -3.0, 0.5], [3.0, -12.0, 1.0]]
    fast = render(pts, {"angle": 30.0, "airSpeed": 50.0})
    none = render(pts, {"angle": 0.0, "airSpeed": 50.0})
    assert not np.array_equal(fast, none)


def test_bev_reversing_stays_aligned_with_heading():
    # STATE faces +X: a point at +X is in front of the car, -X behind it.
    # reversing is unrotated (the grid stays aligned with the car's heading,
    # like the slow case), so the front point renders above center and the
    # rear point below center. The point is at a low obstacle height so it
    # reads brighter than the road but not the car.
    center = N // 2

    def obstacle_row(world_x):
        obs = render([[world_x, 0.0, 0.5]],
                     {"angle": 0.0, "airSpeed": 50.0, "reversing": True})
        rows, _ = np.where((obs > BEV_ROAD_LEVEL) & (obs < 255))
        assert len(rows) == 1
        return int(rows[0])

    assert obstacle_row(10.0) < center   # front of the car -> top
    assert obstacle_row(-10.0) > center  # rear of the car -> bottom


def test_bev_corridor_is_aligned_with_the_travel_direction():
    """The drift rotation really reaches the grid: a corridor the car drives
    along runs straight up the BEV even though its heading is turned away from
    the corridor by the drift angle, and the same pose with no drift slants the
    corridor across the grid."""
    walls = np.asarray([[x, y, 1.0] for x in np.arange(-R, R + 1.0, 1.0)
                        for y in (4.0, -4.0)], dtype=np.float32)
    a = np.deg2rad(-30.0)
    state = {"pos": [0.0, 0.0, 0.0], "dir": [np.cos(a), np.sin(a), 0.0],
             "up": [0.0, 0.0, 1.0]}

    def slant(drift):
        obs = bev_to_obs(downscale_bev(lidar_bev(walls, state, drift)))[0]
        rows, cols = np.where(obs > BEV_ROAD_LEVEL)
        return float(cols[rows < N // 4].mean()) - float(
            cols[rows > 3 * N // 4].mean())

    # the car faces 30 deg to the right of the corridor and drifts 30 deg back
    # onto it, so the travel direction is the corridor and the grid is upright
    assert abs(slant({"angle": 30.0, "airSpeed": 50.0})) < 1.0
    # the same pose without drift: the grid follows the heading, so the
    # corridor - 30 deg off the heading - slants across it
    assert abs(slant({"angle": 0.0, "airSpeed": 50.0})) > 10.0


# -- BEV up axis (road normal on-road, world up off-road) --------------------

def test_car_bev_rotation_pins_z_to_world_up():
    # the BEV rotation pins z to the world up (gravity) by default: a rolled
    # car still has up = (0, 0, 1), so body roll does not tilt the height axis;
    # the forward is the heading projected onto the horizontal plane. The full
    # 3-D car_rotation, by contrast, tilts the z-axis with the roll.
    from beamng_tech_env.core.obs import car_bev_rotation, car_rotation
    a = np.deg2rad(30.0)
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
             "up": [0.0, np.sin(a), np.cos(a)]}
    R = np.asarray(car_bev_rotation(state), float)
    assert np.allclose(R[:, 2], [0.0, 0.0, 1.0])   # z = world up
    assert np.allclose(R[:, 0], [1.0, 0.0, 0.0])   # fwd = heading
    R_full = np.asarray(car_rotation(state), float)
    assert not np.allclose(R_full[:, 2], [0.0, 0.0, 1.0])


def test_bev_height_is_independent_of_roll():
    # a fixed obstacle keeps the same BEV height whether the car is level or
    # rolled: the world-up rotation measures the return's height relative to
    # the ground, not the (rolling) car. The heading is 45 deg so the rotation
    # is non-trivial (not the identity).
    a = np.deg2rad(45.0)
    roll = np.deg2rad(25.0)
    fwd = [np.cos(a), np.sin(a), 0.0]
    level = {"pos": [0.0, 0.0, 0.0], "dir": fwd, "up": [0.0, 0.0, 1.0]}
    rolled = {"pos": [0.0, 0.0, 0.0], "dir": fwd,
              "up": [0.0, np.sin(roll), np.cos(roll)]}
    pts = np.array([[10.0, 0.0, 1.0]], np.float32)
    bev_level = bev_to_obs(downscale_bev(lidar_bev(pts, level, DRIFT)))[0]
    bev_rolled = bev_to_obs(downscale_bev(lidar_bev(pts, rolled, DRIFT)))[0]
    assert np.array_equal(bev_level, bev_rolled)


def test_car_bev_rotation_uses_road_normal_up():
    # passing a road surface normal as the up pins the BEV's z-axis to the
    # road (not the world up), so a sloped road reads flat; the forward is the
    # heading projected onto the road surface plane. The default (no up) still
    # pins z to the world up.
    from beamng_tech_env.core.obs import car_bev_rotation
    slope = np.deg2rad(15.0)
    n = np.array([-np.sin(slope), 0.0, np.cos(slope)])   # road up in +X
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": n}
    R = np.asarray(car_bev_rotation(state, up=n), float)
    assert np.allclose(R[:, 2], n)                       # z = road normal
    # the forward is the heading projected onto the road surface plane
    assert np.allclose(R[:, 0], [np.cos(slope), 0.0, np.sin(slope)])
    # the default (no up) still pins z to the world up
    R_world = np.asarray(car_bev_rotation(state), float)
    assert np.allclose(R_world[:, 2], [0.0, 0.0, 1.0])


def test_bev_road_normal_makes_sloped_road_flat():
    # a road sloping up in +X at 15 deg: the road surface normal is
    # (-sin(15), 0, cos(15)). A point on the road surface ahead of the car
    # (10 m up the grade) has zero height along the road normal, so the
    # road-normal BEV reads it as road level; the world-up BEV reads it as a
    # tall obstacle (10*tan(15) above the car).
    from beamng_tech_env.core.obs import car_bev_rotation
    slope = np.deg2rad(15.0)
    n = np.array([-np.sin(slope), 0.0, np.cos(slope)])
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": n}
    pts = np.array([[10.0, 0.0, 10.0 * np.tan(slope)]], np.float32)
    rel = pts - np.asarray(state["pos"], float)
    # road-normal up: the point is on the road surface -> z = 0 -> road level
    R_road = np.asarray(car_bev_rotation(state, up=n), float)
    z_road = rel @ R_road
    # world-up default: the point is 10*tan(15) above the car -> z > 0
    R_world = np.asarray(car_bev_rotation(state), float)
    z_world = rel @ R_world
    assert np.allclose(z_road[:, 2], 0.0, atol=1e-3)
    assert float(z_world[0, 2]) > 1.0


# -- wheel-plane normal (the BEV's on-road up axis) -------------------------
#
# The BEV's up axis on-road is the wheel-plane normal: the normal of the plane
# through the 4 wheel centers (the local road surface the wheels sit on). It is
# measured where the car actually is and is independent of body roll/pitch, so
# it is a better road-surface estimate than the coarse navigraph normal.

def _wheels(z):
    """4 wheel centers (FL, FR, RL, RR) at a fixed x/y footprint with the given
    per-wheel z heights (a (4,) array)."""
    z = np.asarray(z, float)
    return np.array([
        [-1.0, -1.0, z[0]],
        [1.0, -1.0, z[1]],
        [-1.0, 1.0, z[2]],
        [1.0, 1.0, z[3]],
    ])


def test_wheel_plane_normal_flat_is_world_up():
    from beamng_tech_env.core.obs import wheel_plane_normal
    n = wheel_plane_normal(_wheels([0.0, 0.0, 0.0, 0.0]))
    assert n is not None
    assert np.allclose(n, [0.0, 0.0, 1.0])


def test_wheel_plane_normal_sloped():
    # a road sloping up in +X at 15 deg (z = x*tan(15)): the plane normal is
    # the road normal (-sin(15), 0, cos(15))
    from beamng_tech_env.core.obs import wheel_plane_normal
    slope = np.deg2rad(15.0)
    t = np.tan(slope)
    n = wheel_plane_normal(_wheels([-t, t, -t, t]))
    assert n is not None
    assert np.allclose(n, [-np.sin(slope), 0.0, np.cos(slope)])


def test_wheel_plane_normal_banked():
    # a road banked (sloping up in +Y at 10 deg, z = y*tan(10)): the plane
    # normal tilts toward the lower side (-Y), (0, -sin(10), cos(10))
    from beamng_tech_env.core.obs import wheel_plane_normal
    bank = np.deg2rad(10.0)
    t = np.tan(bank)
    n = wheel_plane_normal(_wheels([-t, -t, t, t]))
    assert n is not None
    assert np.allclose(n, [0.0, -np.sin(bank), np.cos(bank)])


def test_wheel_plane_normal_points_up():
    # the SVD normal can come back pointing down; the function must flip it so
    # it points up (positive z)
    from beamng_tech_env.core.obs import wheel_plane_normal
    n = wheel_plane_normal(_wheels([0.0, 0.0, 0.0, 0.0]))
    assert n is not None and n[2] > 0


def test_wheel_plane_normal_degenerate_is_none():
    from beamng_tech_env.core.obs import wheel_plane_normal
    assert wheel_plane_normal(None) is None
    assert wheel_plane_normal(np.zeros((4, 3))) is None   # all coincident
    assert wheel_plane_normal(np.zeros((3, 3))) is None   # wrong shape


def test_bev_wheel_plane_normal_makes_sloped_road_flat():
    # a road sloping up in +X at 15 deg: the wheel-plane normal is
    # (-sin(15), 0, cos(15)). A point on the road surface ahead of the car has
    # zero height along it, so the BEV reads it as road level (the world-up BEV
    # would read it as a tall obstacle).
    from beamng_tech_env.core.obs import car_bev_rotation, wheel_plane_normal
    slope = np.deg2rad(15.0)
    t = np.tan(slope)
    up = wheel_plane_normal(_wheels([-t, t, -t, t]))
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": up}
    R = np.asarray(car_bev_rotation(state, up=up), float)
    pts = np.array([[10.0, 0.0, 10.0 * t]], np.float32)
    rel = pts - np.asarray(state["pos"], float)
    assert np.allclose((rel @ R)[:, 2], 0.0, atol=1e-3)


# -- VehicleRig._bev_up (wheel-plane normal, road-normal, world-up fallback) --

class _MockVehicle:
    def __init__(self, pos, dir=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)):
        self.state = {"pos": list(pos), "dir": list(dir), "up": list(up)}


class _MockNavigraph:
    def __init__(self, on_road, normal):
        self._on_road = on_road
        self._normal = normal

    def is_on_road(self, pos):
        return self._on_road

    def road_normal_at(self, pos):
        return self._normal if self._on_road else None


class _MockWheelResp:
    def __init__(self, resp):
        self._resp = resp

    def recv(self, type):
        return {"resp": self._resp}


def _wheel_str(wheels, ffb=0.0):
    # the merged lua returns "ffb" or "ffb;x,y,z,...,x,y,z" (the 12 wheel-hub
    # coords after the ';')
    return f"{ffb};" + ",".join(repr(float(v)) for v in np.asarray(wheels).ravel())


def _rig(on_road, road_normal, wheel_resp, dir=(1.0, 0.0, 0.0),
         up=(0.0, 0.0, 1.0)):
    from beamng_tech_env.core.rig import VehicleRig
    rig = VehicleRig()
    rig.vehicle = _MockVehicle([0.0, 0.0, 0.0], dir, up)
    rig._navigraph = _MockNavigraph(on_road, road_normal)
    if wheel_resp is not ...:
        rig._ffb_wheel_resp = _MockWheelResp(wheel_resp)
    return rig


def test_local_to_world():
    # the car's local frame is X=left, Y=back, Z=up; rotating a local vector to
    # the world frame uses the car's orientation (dir and up)
    rig = _rig(True, None, None)
    # local up (0, 0, 1) -> world up (0, 0, 1)
    assert np.allclose(rig._local_to_world([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0])
    # local left (1, 0, 0) -> world left (0, 1, 0)
    assert np.allclose(rig._local_to_world([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    # local back (0, 1, 0) -> world back (-1, 0, 0)
    assert np.allclose(rig._local_to_world([0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0])


def test_bev_up_uses_wheel_plane_normal_on_road():
    # on-road with valid wheel data: the BEV up is the wheel-plane normal (the
    # local road surface), not the (coarse) navigraph normal. The wheels are on
    # a flat plane in the local frame and the car has no roll/pitch, so the
    # world-frame normal is the world up - distinct from the road normal.
    wheels = _wheels([0.0, 0.0, 0.0, 0.0])
    rig = _rig(True, [0.1, 0.0, 0.99], _wheel_str(wheels))
    up = rig._bev_up()
    assert np.allclose(up, [0.0, 0.0, 1.0])


def test_bev_up_falls_back_to_road_normal_when_wheel_data_invalid():
    # on-road but the wheel read failed (nil): fall back to the navigraph road
    # normal
    rig = _rig(True, [0.0, 0.0, 1.0], None)
    up = rig._bev_up()
    assert np.allclose(up, [0.0, 0.0, 1.0])


def test_bev_up_world_up_off_road():
    # off-road: the world up (the raw terrain height, measured against
    # gravity), regardless of the wheel data
    wheels = _wheels([0.0, 0.0, 0.0, 0.0])
    rig = _rig(False, None, _wheel_str(wheels))
    up = rig._bev_up()
    assert np.allclose(up, [0.0, 0.0, 1.0])


@pytest.mark.game
def test_wheel_positions_read_from_game(env):
    # the wheel-plane normal is read from the game via a lua command (the 4
    # wheel-center world positions, rig.FFB_WHEEL_LUA); after a step the
    # rig must have them (the lua API v.data.wheels[i].node.pos is live)
    env.reset(seed=0)
    env.step(env.action_space.sample())
    rig = env.unwrapped.rig
    assert rig._wheel_pos is not None, "wheel positions were not read"
    assert rig._wheel_pos.shape == (4, 3)
    # the wheel-plane normal is a valid up axis (points up, unit length)
    from beamng_tech_env.core.obs import wheel_plane_normal
    n = wheel_plane_normal(rig._wheel_pos)
    assert n is not None
    assert abs(float(np.linalg.norm(n)) - 1.0) < 1e-3
    assert n[2] > 0


# -- downscale_bev (the raw LiDAR grid -> the observation grid) -----------

def test_downscale_keeps_the_highest_return_in_each_block():
    """Pooling is a max, not an average: a thin obstacle that only covers part
    of an observation cell still reads as an obstacle, and a block with no
    return at all stays empty."""
    raw = np.full((BEV_N_RAW, BEV_N_RAW), np.nan, np.float32)
    raw[100, 120] = 1.0        # one raw cell of wall, 0.3125 m wide
    obs = bev_to_obs(downscale_bev(raw))
    assert obs.shape == (1, BEV_N, BEV_N)
    r, c = 100 // (BEV_N_RAW // BEV_N), 120 // (BEV_N_RAW // BEV_N)
    assert obs[0, r, c] == 255
    assert obs[0, 0, 0] == BEV_ROAD_LEVEL   # an empty block reads as road
    # a low neighbour in the same block does not wash the wall out
    raw[103, 123] = 0.2
    assert bev_to_obs(downscale_bev(raw))[0, r, c] == 255


def test_downscale_batches_and_leaves_an_obs_sized_grid_alone():
    raw = np.full((2, BEV_N_RAW, BEV_N_RAW), np.nan, np.float32)
    raw[0, 8, 8] = 1.0
    pooled = downscale_bev(raw)
    assert pooled.shape == (2, BEV_N, BEV_N)
    cell = BEV_N_RAW // BEV_N          # the raw cells one obs cell pools
    assert pooled[0, 8 // cell, 8 // cell] == 1.0
    assert np.isnan(pooled[1, 8 // cell, 8 // cell])
    grid = np.full((BEV_N, BEV_N), 0.5, np.float32)
    assert np.array_equal(downscale_bev(grid), grid)


def test_downscale_rejects_a_grid_that_does_not_divide():
    with pytest.raises(ValueError):
        downscale_bev(np.zeros((BEV_N + 1, BEV_N + 1)))


def test_binning_at_the_obs_size_matches_pooling_the_raw_grid():
    """The rig bins the cloud straight onto the observation grid rather than
    binning it at BEV_N_RAW and pooling it: every raw cell sits inside exactly
    one observation cell, so the max over a block is the max of the same returns."""
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}
    drift = {"angle": 0.0, "scoreAdded": 0.0, "reversing": False}
    rng = np.random.default_rng(1)
    cloud = np.column_stack([rng.uniform(-39.0, 39.0, 4000),
                             rng.uniform(-39.0, 39.0, 4000),
                             rng.uniform(0.0, 2.0, 4000)]).astype(np.float32)
    pooled = downscale_bev(lidar_bev(cloud, state, drift, n=BEV_N_RAW,
                                     in_car_frame=True))
    direct = lidar_bev(cloud, state, drift, n=BEV_N, in_car_frame=True)
    assert np.allclose(np.nan_to_num(pooled, nan=-1.0),
                       np.nan_to_num(direct, nan=-1.0))
    assert int(np.isnan(direct).sum()) == int(np.isnan(pooled).sum())


# -- draw_route_corridor (the route's road painted on the BEV) ----------


def _corridor(row_from=20, row_to=40, col=32, half=2):
    """A corridor band on the grid, as corridor_grid returns: BEV_CORRIDOR_MIN on
    the centerline column and BEV_CORRIDOR_MAX ``half`` cells either side."""
    band = np.zeros((BEV_N, BEV_N), np.uint8)
    span = BEV_CORRIDOR_MAX - BEV_CORRIDOR_MIN
    for dc in range(-half, half + 1):
        band[row_from:row_to, col + dc] = round(BEV_CORRIDOR_MIN
                                               + span * abs(dc) / half)
    return band


def test_the_corridor_is_painted_on_clear_road():
    out = draw_route_corridor(
        np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8), _corridor())
    assert out.shape == (1, BEV_N, BEV_N)
    # the gradient runs from the centerline out to the edge of the road
    assert (out[0, 20:40, 32] == BEV_CORRIDOR_MIN).all()
    assert (out[0, 20:40, 31] == 20).all()
    assert (out[0, 20:40, 30] == BEV_CORRIDOR_MAX).all()
    assert out[0, 20, 29] == BEV_ROAD_LEVEL   # off the road, untouched


def test_the_corridor_overrides_a_lidar_reading_below_its_ceiling():
    """Where the LiDAR and the rasterized road disagree the road wins up to
    BEV_ROAD_LIDAR_MAX (0.3 m above the street): a curb, a stray return or a
    road-surface leftover over the street is flattened to the corridor, and only
    a reading above that keeps its own value."""
    bev = np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)
    bev[0, 30, 32] = BEV_ROAD_LEVEL + BEV_CURB_LEVEL   # a 15 cm curb
    bev[0, 30, 31] = BEV_ROAD_LIDAR_MAX                # right at the ceiling
    bev[0, 29, 31] = BEV_ROAD_LIDAR_MAX + 1            # just above it
    bev[0, 31, 31] = round(BEV_ROAD_LEVEL + 0.5 * BEV_LEVELS_PER_M)  # a 50 cm kerb
    out = draw_route_corridor(bev, _corridor())
    assert out[0, 30, 32] == BEV_CORRIDOR_MIN
    assert out[0, 30, 31] == 20
    assert out[0, 29, 31] == BEV_ROAD_LIDAR_MAX + 1
    assert out[0, 31, 31] == round(BEV_ROAD_LEVEL + 0.5 * BEV_LEVELS_PER_M)
    assert out[0, 29, 32] == BEV_CORRIDOR_MIN          # clear road beside it


def test_the_corridor_keeps_a_reading_above_the_ceiling_as_an_obstacle():
    from beamng_tech_env.core.obs import obstacle_cells

    bev = np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)
    bev[0, 30, 32] = BEV_ROAD_LIDAR_MAX + 1
    out = draw_route_corridor(bev, _corridor())
    assert obstacle_cells(out, BEV_N)[30, 32]
    assert not obstacle_cells(out, BEV_N)[29, 32]


def test_the_corridor_stays_inside_the_street_band():
    """A route running on an elevated street is not stamped on the ground under
    it: only cells inside the street's Z band get the corridor, and a cell deeper
    than half of BEV_ROAD_Z_BAND below the frame's street level keeps its value."""
    corridor = np.zeros((BEV_N, BEV_N), np.uint8)
    corridor[20:24, 30:35] = BEV_CORRIDOR_MIN
    bev = np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)
    bev[0, 20:24, 30:35] = BEV_MIN_LEVEL   # the ground under the elevated route
    out = draw_route_corridor(bev, corridor)
    assert (out[0, 20:24, 30:35] == BEV_MIN_LEVEL).all()
    # the edge of the band is still street, one level under it is not
    inside = BEV_ROAD_LEVEL - BEV_ROAD_Z_HALF
    bev[0, 22, 32] = inside
    out = draw_route_corridor(bev, corridor)
    assert out[0, 22, 32] == BEV_CORRIDOR_MIN
    assert out[0, 20, 32] == BEV_MIN_LEVEL
    bev[0, 22, 32] = inside - 1
    assert draw_route_corridor(bev, corridor)[0, 22, 32] == inside - 1


def test_the_corridor_is_below_every_lidar_reading():
    # the corridor band sits under the LiDAR floor, so nothing the sensor sees
    # can be mistaken for the route's road
    assert BEV_CORRIDOR_MAX < BEV_MIN_LEVEL
    obs = render([[10.0, 0.0, -20.0], [10.0, 5.0, 0.0]])
    assert obs.min() > BEV_CORRIDOR_MAX
    out = draw_route_corridor(obs[None, ...], _corridor())
    stamped = out[0, 20:40, 32]
    assert (stamped[stamped > BEV_CORRIDOR_MAX] == BEV_MIN_LEVEL).all()
    assert (stamped[stamped <= BEV_CORRIDOR_MAX] == BEV_CORRIDOR_MIN).all()
    assert out[0].min() == BEV_CORRIDOR_MIN


def test_the_corridor_is_never_read_as_an_obstacle():
    from beamng_tech_env.core.obs import obstacle_cells
    from beamng_tech_env.wrappers import bev_to_beams

    bev = draw_route_corridor(
        np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8), _corridor())
    assert not obstacle_cells(bev, BEV_N).any()
    # the corridor is not an obstacle, but it is the road the beams run on, so a
    # bearing that leaves it stops at its edge instead of reading the full range
    beams = bev_to_beams(bev)
    assert (0.0 < beams).all() and (beams < 1.0).all()
    # the street level the beams use is still the road, not the painted corridor
    assert road_levels(bev)[0] == BEV_ROAD_LEVEL


def test_reanchor_puts_a_legacy_bev_on_the_current_scale():
    """Recordings made before the height axis was centred on the street put the
    road at 0 with the whole range above it; re-anchoring halves the readings and
    adds the street level, so a curb stays a curb. A grid already on the current
    scale is returned untouched."""
    legacy = np.full((1, BEV_N, BEV_N), 0, np.uint8)
    legacy[0, 20, 32] = 13                       # a 15 cm curb on the old scale
    out = reanchor_bev(legacy)
    assert out[0, 0, 0] == BEV_ROAD_LEVEL
    assert out[0, 20, 32] == BEV_ROAD_LEVEL + BEV_CURB_LEVEL

    current = np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)
    current[0, 20, 32] = 200
    assert np.array_equal(reanchor_bev(current), current)
    # batched, and a frame that is all below the street still re-anchors once
    batch = np.stack([legacy, current])
    assert reanchor_bev(batch).shape == batch.shape
    assert reanchor_bev(batch)[1, 0, 0, 0] == BEV_ROAD_LEVEL


def test_the_corridor_batches_with_the_beams():
    bev = np.stack([np.full((1, BEV_N, BEV_N), BEV_ROAD_LEVEL, np.uint8)] * 3)
    out = draw_route_corridor(bev, _corridor())
    assert out.shape == (3, 1, BEV_N, BEV_N)
    assert (out[:, 0, 20:40, 32] == BEV_CORRIDOR_MIN).all()
    # a per-frame corridor works as well as a shared one
    out = draw_route_corridor(bev, np.stack([_corridor()] * 3))
    assert (out[:, 0, 20:40, 32] == BEV_CORRIDOR_MIN).all()
