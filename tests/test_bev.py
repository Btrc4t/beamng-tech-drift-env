"""Pure-math tests for the LiDAR bird's-eye view (``lidar_bev``).

These tests do not launch BeamNG.drive; they feed a synthetic point cloud to
``lidar_bev`` and check the height filtering: tunnel/overpass ceilings (returns
well above the car) must be dropped so they don't read as obstacles, while real
low obstacles (walls, curbs) and the road must be kept.
"""
import numpy as np
import pytest

from beamng_tech_env.core.array import to_cpu

from beamng_tech_env.core.constants import (
    BEV_MAX_HEIGHT,
    BEV_N,
    BEV_N_RAW,
    BEV_ROAD_LEVEL,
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
    lidar_bev,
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
    # a return well above BEV_MAX_HEIGHT (a tunnel/overpass ceiling) is dropped,
    # leaving the cell at the road level rather than a bright obstacle
    obs = render([[20.0, 5.0, 5.0]])
    r, c = obs_rc(20.0, 5.0)
    assert obs[r, c] == BEV_ROAD_LEVEL


def test_ceiling_does_not_override_road():
    # a cell with both a road return and a ceiling return must show the road,
    # not the ceiling (which would clamp to the max and read as an obstacle)
    obs = render([[10.0, 0.0, 0.0], [10.0, 0.0, 5.0]])
    r, c = obs_rc(10.0, 0.0)
    assert obs[r, c] == BEV_ROAD_LEVEL


def test_low_obstacle_is_kept():
    # a return at or below BEV_MAX_HEIGHT (a wall/curb) is a real obstacle and
    # must read brighter than the road
    obs = render([[-10.0, 0.0, 1.0]])
    r, c = obs_rc(-10.0, 0.0)
    assert obs[r, c] > BEV_ROAD_LEVEL


def test_tall_wall_is_kept():
    # a wall taller than BEV_MAX_HEIGHT still reads as an obstacle: it has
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
    # road level, not a bright obstacle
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
    from beamng_tech_env.core.array import np as bnp
    from beamng_tech_env.core.obs import car_bev_rotation, car_rotation
    a = np.deg2rad(30.0)
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
             "up": [0.0, np.sin(a), np.cos(a)]}
    R = bnp.asarray(car_bev_rotation(state), float)
    assert bnp.allclose(R[:, 2], [0.0, 0.0, 1.0])   # z = world up
    assert bnp.allclose(R[:, 0], [1.0, 0.0, 0.0])   # fwd = heading
    R_full = bnp.asarray(car_rotation(state), float)
    assert not bnp.allclose(R_full[:, 2], [0.0, 0.0, 1.0])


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
    from beamng_tech_env.core.array import np as bnp
    from beamng_tech_env.core.obs import car_bev_rotation
    slope = np.deg2rad(15.0)
    n = bnp.array([-np.sin(slope), 0.0, np.cos(slope)])   # road up in +X
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": n}
    R = bnp.asarray(car_bev_rotation(state, up=n), float)
    assert bnp.allclose(R[:, 2], n)                       # z = road normal
    # the forward is the heading projected onto the road surface plane
    assert bnp.allclose(R[:, 0], [np.cos(slope), 0.0, np.sin(slope)])
    # the default (no up) still pins z to the world up
    R_world = bnp.asarray(car_bev_rotation(state), float)
    assert bnp.allclose(R_world[:, 2], [0.0, 0.0, 1.0])


def test_bev_road_normal_makes_sloped_road_flat():
    # a road sloping up in +X at 15 deg: the road surface normal is
    # (-sin(15), 0, cos(15)). A point on the road surface ahead of the car
    # (10 m up the grade) has zero height along the road normal, so the
    # road-normal BEV reads it as road level; the world-up BEV reads it as a
    # tall obstacle (10*tan(15) above the car).
    from beamng_tech_env.core.array import np as bnp
    from beamng_tech_env.core.obs import car_bev_rotation
    slope = np.deg2rad(15.0)
    n = bnp.array([-np.sin(slope), 0.0, np.cos(slope)])
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": n}
    pts = bnp.array([[10.0, 0.0, 10.0 * np.tan(slope)]], bnp.float32)
    rel = pts - bnp.asarray(state["pos"], float)
    # road-normal up: the point is on the road surface -> z = 0 -> road level
    R_road = bnp.asarray(car_bev_rotation(state, up=n), float)
    z_road = rel @ R_road
    # world-up default: the point is 10*tan(15) above the car -> z > 0
    R_world = bnp.asarray(car_bev_rotation(state), float)
    z_world = rel @ R_world
    assert bnp.allclose(z_road[:, 2], 0.0, atol=1e-3)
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
    from beamng_tech_env.core.array import np as bnp
    from beamng_tech_env.core.obs import car_bev_rotation, wheel_plane_normal
    slope = np.deg2rad(15.0)
    t = np.tan(slope)
    up = wheel_plane_normal(_wheels([-t, t, -t, t]))
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": up}
    R = bnp.asarray(car_bev_rotation(state, up=up), float)
    pts = bnp.array([[10.0, 0.0, 10.0 * t]], bnp.float32)
    rel = pts - bnp.asarray(state["pos"], float)
    assert bnp.allclose((rel @ R)[:, 2], 0.0, atol=1e-3)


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
    assert pooled[0, 2, 2] == 1.0
    assert np.isnan(pooled[1, 2, 2])
    grid = np.full((BEV_N, BEV_N), 0.5, np.float32)
    assert np.array_equal(to_cpu(downscale_bev(grid)), grid)


def test_downscale_rejects_a_grid_that_does_not_divide():
    with pytest.raises(ValueError):
        downscale_bev(np.zeros((BEV_N + 1, BEV_N + 1)))
