"""Unit tests for the ultrasonic beams (no game needed)."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from beamng_tech_env.core.array import to_cpu
from beamng_tech_env.core.constants import (
    BEAM_FILL_MAX,
    BEAM_FRONT,
    BEAM_REAR,
    BEAM_SPREAD_FRONT,
    BEAM_SPREAD_REAR,
    BEV_AGGRESSIVE_LEVEL,
    BEV_N,
    BEV_ROAD_LEVEL,
    LIDAR_MAX_DIST,
    N_BEAMS,
)
from beamng_tech_env.core.obs import correct_lidar_bev, downscale_bev
from beamng_tech_env.wrappers import (
    BEAM_ANGLES,
    BeamsWrapper,
    beam_traced_bev,
    bev_to_beams,
    obs_to_beams,
)


def _bev(value=128):
    return np.full((1, BEV_N, BEV_N), value, dtype=np.uint8)


def test_all_road_reads_full_range():
    beams = bev_to_beams(_bev())
    assert beams.shape == (20,)
    assert np.all(beams == 1.0)


def test_forward_wall_distance():
    bev = _bev()
    # beam 10 points straight ahead (0 deg), so its ray runs down column 32
    # and crosses 10 m ahead at cell (row 24, col 32)
    bev[0, 24, 32] = 255
    beams = bev_to_beams(bev)
    # the ray enters the cell (center 9.375 m ahead) at some radius inside
    # the cell's extent
    assert abs(beams[10] - 9.375 / LIDAR_MAX_DIST) < (2 * LIDAR_MAX_DIST / BEV_N) / LIDAR_MAX_DIST
    # neighbouring beams miss the single cell, and so does the rear fan
    assert beams[9] == 1.0 and beams[11] == 1.0
    assert beams[0] == 1.0 and beams[-1] == 1.0


def test_return_in_car_region_is_an_obstacle():
    # the car is no longer painted or masked: a bright return in the car's
    # region (a wall right at the car's edge, its points just outside the
    # bounding box but in a footprint cell) reads as an obstacle
    bev = _bev()
    bev[0, 30, 31:33] = 255   # the front-edge wall's cells
    assert bev_to_beams(bev)[10] < 1.0


def test_center_cell_return_is_not_an_obstacle():
    # the beam ignores the cell it lands on (the grid center, where the car
    # is): a return in the car's own cell is not an obstacle, so an
    # obstacle-free frame with only that return reads full range
    bev = _bev()
    bev[0, 32, 32] = 200   # the grid-center cell (beam sample 0)
    assert np.all(bev_to_beams(bev) == 1.0)


def test_beam_hits_wall_at_car_edge():
    # the reported bug: a wall right at the car's front edge used to be
    # erased by the car paint, so the beams read full range; the
    # point-cloud filter keeps the wall's low points (below the body-height
    # z band) even though the wall is now inside the enlarged x/y box
    from beamng_tech_env.core.obs import bev_to_obs, lidar_bev
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
             "up": [0.0, 0.0, 1.0]}
    drift = {"angle": 0.0, "airSpeed": 50.0}
    # the wall face is 2.3 m ahead (inside the enlarged body box)
    wall = np.array([[2.3, y, z] for y in np.linspace(-6.0, 6.0, 49)
                     for z in (0.0, 0.5, 1.0)], dtype=np.float32)
    bev = bev_to_obs(downscale_bev(lidar_bev(wall, state, drift)))
    beams = bev_to_beams(bev)
    # the forward beams (10 at 0 deg, 9 at -12 deg) hit the wall near
    # its face, not full range
    assert beams[10] < 1.0 and beams[9] < 1.0
    assert abs(beams[10] - 2.3 / LIDAR_MAX_DIST) \
        < (2 * LIDAR_MAX_DIST / BEV_N) / LIDAR_MAX_DIST


def test_banked_road_is_not_an_obstacle():
    # the road tilts in the car frame (the vehicle banks while drifting): a
    # smooth gradient of road returns in the central band must not trigger
    bev = _bev()
    for r in range(27, 37):
        bev[0, r, 29:36] = 128 + (r - 27)             # 128..139
    assert np.all(bev_to_beams(bev) == 1.0)
    # a curb ~20 cm above the road, 9.4 m ahead, is an obstacle
    bev[0, 24, 31:34] = 160
    assert bev_to_beams(bev)[10] < 1.0


def test_batched_input():
    bev = _bev()
    bev[0, 24, 32] = 255
    batch = np.stack([bev, _bev()])
    beams = bev_to_beams(batch)
    assert beams.shape == (2, 20)
    assert abs(beams[0][10] - 9.375 / LIDAR_MAX_DIST) < (2 * LIDAR_MAX_DIST / BEV_N) / LIDAR_MAX_DIST
    assert np.all(beams[1] == 1.0)


def test_angle_coverage():
    """The fan sweeps the whole circle, mirrored left/right about the travel
    direction: BEAM_FRONT beams above the BEV horizon row, BEAM_REAR behind it.
    Both arcs are odd, so one beam points straight ahead and one straight back.
    """
    angles = to_cpu(BEAM_ANGLES)
    assert len(angles) == N_BEAMS == BEAM_FRONT + BEAM_REAR
    # mirror-symmetric about the travel axis: negating the fan gives the same
    # fan back (180 and -180 being the same ray)
    sweep = np.sort(angles % 360.0)
    np.testing.assert_allclose(sweep, np.sort((360.0 - sweep) % 360.0),
                               atol=1e-9)
    front = angles[np.abs(angles) < 90.0]
    assert len(front) == BEAM_FRONT
    assert front[BEAM_FRONT // 2] == 0.0
    assert np.allclose(np.diff(front), 180.0 / BEAM_FRONT)
    # the rear arc as one contiguous sweep from the left horizon to the right
    rear = np.sort((angles[np.abs(angles) > 90.0] + 360.0) % 360.0)
    assert len(rear) == BEAM_REAR
    assert rear[BEAM_REAR // 2] == 180.0
    assert np.allclose(np.diff(rear), 180.0 / BEAM_REAR)


def test_rear_beams_see_behind_the_car():
    """The rear beams close the 90-degree blind spot the -135..+135 fan left:
    a band of raised returns below the horizon row registers on every rear beam
    and on none of the front ones."""
    angles = to_cpu(BEAM_ANGLES)
    rear = [i for i, a in enumerate(angles) if abs(a) > 90.0]
    front = [i for i, a in enumerate(angles) if abs(a) < 90.0]
    assert len(rear) == BEAM_REAR and len(front) == BEAM_FRONT
    bev = _bev()
    bev[0, 34:42, :] = 200   # a wall spanning everything behind the car
    beams = bev_to_beams(bev)
    assert all(beams[i] < 1.0 for i in rear)
    assert all(beams[i] == 1.0 for i in front)


# -- beam_traced_bev (the BEV the beams imply) -----------------------------

def test_trace_fills_the_space_behind_a_surface():
    """A beam that hits a surface paints everything behind it, inside its
    footprint, as an obstacle; the open road in front is left alone."""
    raw = _bev()
    raw[0, 24, 29:34] = 160   # a curb ~9.4 m straight ahead
    traced = beam_traced_bev(raw)
    # straight ahead, past the curb: solid all the way to the edge of the grid
    assert traced[0, 23, 32] > BEV_ROAD_LEVEL
    assert traced[0, 5, 32] == 255
    # behind the curb but off the beam axis: still inside the widening footprint
    assert traced[0, 10, 28] == 255
    # the open road between the car and the curb is untouched
    assert np.all(traced[0, 30:40, 30:34] == BEV_ROAD_LEVEL)
    # the curb itself is never lowered by the fill
    assert traced[0, 24, 30] >= 160


def test_trace_footprint_widens_with_range():
    """The filled wedge grows with range at BEAM_SPREAD_DEG: the same lateral
    offset is outside the footprint near the surface and inside it further out."""
    raw = _bev()
    raw[0, 24, 29:34] = 255
    traced = beam_traced_bev(raw)
    assert traced[0, 24, 28] == BEV_ROAD_LEVEL   # 4.4 m off axis at 9.4 m range
    assert traced[0, 10, 28] == 255             # the same offset at 26.9 m


def test_trace_footprint_is_wider_behind_the_car():
    """The rear beams refract wider than the front ones: at the same range the
    same lateral offset sits inside a rear beam's shadow and outside a front
    beam's. Rows 12 and 51 are mirror images about the horizon row, so the two
    cells are 24.4 m from the car at 15.8 degrees off the beam axis - between
    the two spreads."""
    raw = _bev()
    raw[0, 24, 32] = 255   # straight ahead, 9.4 m out
    ahead = beam_traced_bev(raw)
    raw = _bev()
    raw[0, 39, 32] = 255   # straight back, 9.4 m out
    behind = beam_traced_bev(raw)
    assert ahead[0, 12, 26] == BEV_ROAD_LEVEL
    assert behind[0, 51, 26] == BEAM_FILL_MAX
    assert BEAM_SPREAD_REAR > BEAM_SPREAD_FRONT


def test_trace_never_paints_the_road_surface():
    """The fill respects the road grid the caller already has: cells the road
    network marks drivable keep the value the LiDAR saw, while the space beside
    them behind the wall is still filled."""
    raw = _bev()
    raw[0, 24, 20:44] = 255   # a wall spanning the grid, 9.4 m ahead
    road = np.zeros((BEV_N, BEV_N), float)
    road[:, 28:36] = 1.0      # the lane the car is on
    traced = beam_traced_bev(raw, road)
    # the road behind the wall stays road, the ground beside it does not
    assert np.all(to_cpu(traced[0, :24, 28:36]) == BEV_ROAD_LEVEL)
    assert np.all(to_cpu(traced[0, 10, 20:28]) == 255)
    # the wall itself is never lowered by the guard
    assert np.all(to_cpu(traced[0, 24, 20:44]) == 255)
    # a batch of frames shares one road grid
    batch = np.stack([raw, _bev()])
    out = beam_traced_bev(batch, road)
    assert out.shape == batch.shape
    assert np.all(to_cpu(out[0, :24, 28:36]) == BEV_ROAD_LEVEL)
    assert np.array_equal(to_cpu(out[1]), _bev())


def test_trace_covers_a_road_cut_off_from_the_car():
    """Only the road reaching the car is protected: a street the wall severs
    from the lane the car drives on is shadowed like any other ground, while
    the car's own road - ahead of the wall and behind it - keeps the value the
    LiDAR saw."""
    raw = _bev()
    raw[0, 24, :] = 255            # a wall all the way across, 9.4 m ahead
    road = np.zeros((BEV_N, BEV_N), float)
    road[:, 28:36] = 1.0           # the lane the car is on
    road[:20, 10:18] = 1.0         # a street beyond the wall, not touching it
    traced = beam_traced_bev(raw, road)
    assert np.all(to_cpu(traced[0, :24, 28:36]) == BEV_ROAD_LEVEL)
    assert np.all(to_cpu(traced[0, :20, 10:18]) == BEAM_FILL_MAX)
    # the open ground beside the severed street fills just the same
    assert np.array_equal(to_cpu(traced[0, :20, 10:18]),
                         to_cpu(traced[0, :20, 46:54]))
    # the wall itself is never lowered
    assert np.all(to_cpu(traced[0, 24, :]) == 255)


def test_trace_protects_the_whole_road_that_reaches_the_car():
    """Road connected to the car's lane stays protected even when it turns away
    and runs behind the wall: the guard follows the surface, not the row the
    car happens to sit in."""
    raw = _bev()
    raw[0, 24, :] = 255
    road = np.zeros((BEV_N, BEV_N), float)
    road[:, 28:36] = 1.0
    road[:20, 36:44] = 1.0         # the lane bends right, still one surface
    traced = beam_traced_bev(raw, road)
    assert np.all(to_cpu(traced[0, :20, 36:44]) == BEV_ROAD_LEVEL)
    assert np.all(to_cpu(traced[0, :20, 10:18]) == BEAM_FILL_MAX)


def test_trace_of_an_empty_grid_is_unchanged():
    """A beam that hits nothing fills nothing: an all-road BEV comes back
    unchanged, in its original shape."""
    bev = _bev()
    traced = beam_traced_bev(bev)
    assert traced.shape == bev.shape and traced.dtype == bev.dtype
    assert np.array_equal(to_cpu(traced), bev)


def test_trace_carries_the_hit_level_and_saturates():
    """The fill starts at the level of the surface the beam hit and climbs to
    full white with range; a return brighter than the fill is never lowered."""
    raw = _bev()
    raw[0, 24, 29:34] = 160
    traced = beam_traced_bev(raw)
    assert BEV_ROAD_LEVEL < traced[0, 23, 32] < 255
    assert np.all(traced[0, :20, 32] == 255)
    # batched input gives one traced grid per frame
    batch = np.stack([raw, _bev()])
    out = beam_traced_bev(batch)
    assert out.shape == batch.shape
    assert np.array_equal(to_cpu(out[1]), _bev())


def test_beams_read_the_traced_grid():
    """A beam whose own centre ray is clear still reads the shadow a neighbour
    cast, because the live beam channel is measured on the traced grid: a
    reading is the nearest thing inside the beam's wide footprint.

    The beam that made the shadow is unaffected - the fill starts at its hit -
    and beams far enough off the fan never see it."""
    raw = _bev()
    raw[0, 24, 29:34] = 160   # a curb ~9.4 m straight ahead
    hit = to_cpu(bev_to_beams(raw))
    traced = to_cpu(bev_to_beams(beam_traced_bev(raw)))
    assert traced[10] == hit[10]                  # the beam that hit the curb
    assert traced[8] < 1.0 and traced[12] < 1.0   # the 24-degree beams catch it
    assert traced[8] > traced[10]                 # caught at the wedge edge, further out
    assert np.all(traced[:4] == 1.0) and np.all(traced[13:] == 1.0)


# -- correct_lidar_bev (the road-corrected LiDAR) --------------------------

def _road_mask(rows=(20, 30), cols=(27, 37)):
    road = np.zeros((BEV_N, BEV_N), float)
    road[rows[0]:rows[1], cols[0]:cols[1]] = 1.0
    return road


def test_correct_lidar_bev_fills_road_surface():
    # road cells that read below the aggressive level become the road level
    bev = _bev(100)
    out = correct_lidar_bev(bev, _road_mask())
    assert (out[0, 20:30, 27:37] == BEV_ROAD_LEVEL).all()
    # off-road cells are untouched
    assert out[0, 0, 0] == 100
    assert out[0, -1, -1] == 100


def test_correct_lidar_bev_keeps_aggressive_obstacles():
    # a return above the aggressive level survives on the road
    bev = _bev(100)
    bev[0, 25, 32] = BEV_AGGRESSIVE_LEVEL + 1
    out = correct_lidar_bev(bev, _road_mask())
    assert out[0, 25, 32] == BEV_AGGRESSIVE_LEVEL + 1
    # a return at the aggressive level is still road surface
    bev = _bev(100)
    bev[0, 25, 32] = BEV_AGGRESSIVE_LEVEL
    out = correct_lidar_bev(bev, _road_mask())
    assert out[0, 25, 32] == BEV_ROAD_LEVEL


def test_correct_lidar_bev_no_road_mask():
    bev = _bev(100)
    assert np.array_equal(correct_lidar_bev(bev, None), bev)


def test_beams_on_corrected_lidar():
    road = np.ones((BEV_N, BEV_N), float)
    # a ~20 cm curb on the road (160) stops beam 10 uncorrected...
    bev = _bev(128)
    bev[0, 24, 31:34] = 160
    assert bev_to_beams(bev)[10] < 1.0
    # ...but the correction clears it (160 <= aggressive level): full range
    assert np.all(bev_to_beams(correct_lidar_bev(bev, road)) == 1.0)
    # an aggressive return (250) survives the correction and still stops it
    bev = _bev(128)
    bev[0, 24, 31:34] = 250
    assert bev_to_beams(correct_lidar_bev(bev, road))[10] < 1.0


# -- obs_to_beams (the (road-corrected) LiDAR BEV) -------------------------

def test_obs_to_beams_uses_lidar_bev():
    # a road-level LiDAR BEV reads full range, an all-obstacle BEV hits everywhere
    assert np.all(obs_to_beams({"bev": _bev(128)}) == 1.0)
    assert np.all(obs_to_beams({"bev": _bev(255)}) < 1.0)


def test_obs_to_beams_batched():
    # a batch of obs (each an array) gives (T, 20)
    obs = {"bev": np.stack([_bev(128), _bev(255)])}
    beams = obs_to_beams(obs)
    assert beams.shape == (2, 20)
    assert np.all(beams[0] == 1.0) and np.all(beams[1] < 1.0)


class _FakeEnv(gym.Env):
    observation_space = spaces.Dict({
        "rpm": spaces.Box(0.0, 1.0, (1,), np.float32),
        "drift_angle": spaces.Box(-1.0, 1.0, (1,), np.float32),
        "bev": spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
    })
    action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)

    def reset(self, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


def test_wrapper_swaps_bev_for_beams():
    env = BeamsWrapper(_FakeEnv())
    assert "bev" not in env.observation_space.spaces
    assert env.observation_space.spaces["beams"].shape == (20,)
    obs, _ = env.reset()
    assert "bev" not in obs and obs["beams"].shape == (20,)
    obs, _, _, _, _ = env.step(env.action_space.sample())
    assert "bev" not in obs and obs["beams"].shape == (20,)


def test_beams_of_a_stacked_bev_are_per_frame():
    """A frame-stacked BEV (frames, 64, 64) yields one 20-vector per frame.

    This is how the beams of a frame-stacked policy are rebuilt from the image
    the student sees: concatenated oldest frame first, the order SB3's
    VecFrameStack puts a stacked beams channel in.
    """
    single = np.zeros((BEV_N, BEV_N), np.uint8)
    single[20, 30] = 200
    other = np.zeros((BEV_N, BEV_N), np.uint8)
    other[40, 12] = 200
    stacked = np.stack([single, other])
    per_frame = np.concatenate([bev_to_beams(single), bev_to_beams(other)])
    np.testing.assert_allclose(bev_to_beams(stacked).reshape(-1), per_frame)
