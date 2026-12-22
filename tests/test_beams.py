"""Unit tests for the ultrasonic beams (no game needed)."""
import types

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from beamng_tech_env.core.constants import (
    BEAM_FRONT,
    BEAM_REAR,
    BEV_CORRIDOR_MIN,
    BEV_CURB_LEVEL,
    BEV_N,
    BEV_ROAD_LEVEL,
    LIDAR_MAX_DIST,
    N_BEAMS,
    QUANT_STEP_M,
    REAR_BEAMS,
)
from beamng_tech_env.core.obs import (
    correct_lidar_bev,
    downscale_bev,
    road_levels,
    road_surface_cells,
)
from beamng_tech_env.wrappers import (
    BEAM_ANGLES,
    BeamsWrapper,
    bev_to_beams,
    crop_bev,
    obs_to_beams,
    rear_beams,
    road_beams,
)

CELL = 2.0 * LIDAR_MAX_DIST / BEV_N   # the BEV's cell size, in metres
MID = BEV_N // 2                      # the grid cell the car sits in
AHEAD = int(np.argmin(np.abs(BEAM_ANGLES)))   # the beam pointing straight ahead


def _bev(value=BEV_ROAD_LEVEL):
    return np.full((1, BEV_N, BEV_N), value, dtype=np.uint8)


def _ahead(dist):
    """The (row, col) of the cell a point ``dist`` m straight ahead lands in.

    Mirrors the forward beam's own sampling, so an obstacle placed here is
    found by the beam pointing straight ahead (index BEAM_FRONT // 2).
    """
    return int((LIDAR_MAX_DIST - dist) / CELL), MID


def _cell_dist(row):
    """The distance ahead the centre of a grid row is (the ray enters the cell
    somewhere inside it, so the reading is only approximate to a cell)."""
    return LIDAR_MAX_DIST - (row + 0.5) * CELL


def test_all_road_reads_full_range():
    beams = bev_to_beams(_bev())
    assert beams.shape == (N_BEAMS,)
    assert np.all(beams == 1.0)


def test_a_beam_stops_where_the_road_raster_ends():
    # the corridor the route's road is rasterized with is how far a beam can
    # stretch: a bearing that runs off that road reports its edge, not the range
    bev = _bev()
    bev[0, 24:41, 30:35] = BEV_CORRIDOR_MIN     # the road, ending 11 rows ahead
    beams = bev_to_beams(bev)
    # the ray leaves the corridor 10.625 m out, and the ladder reads it as 10.6 m
    assert beams[AHEAD] == pytest.approx(10.6 / LIDAR_MAX_DIST)
    assert beams[AHEAD] < 1.0
    # a beam leaving the side of the road stops at that edge too
    assert 0.0 < beams[5] < 1.0
    # every bearing is cut, none reads the full range once it is off the road
    assert (beams < 1.0).all()


def test_an_obstacle_on_the_road_beats_the_road_edge():
    bev = _bev()
    bev[0, 24:41, 30:35] = BEV_CORRIDOR_MIN
    edge = bev_to_beams(bev)[AHEAD]
    row, col = _ahead(5.0)                      # a wall 5 m ahead, on the road
    bev[0, row, col] = 255
    beams = bev_to_beams(bev)
    assert beams[AHEAD] < edge
    # the wall's cell is 4.375 m out, reported as 4.3 m on the tenth metre ladder
    assert beams[AHEAD] == pytest.approx(4.3 / LIDAR_MAX_DIST)


def test_a_frame_without_a_road_raster_reads_full_range():
    # no route, no corridor: there is no road raster for the beams to stop at
    bev = _bev()
    bev[0, 10:20, 10:20] = BEV_CORRIDOR_MIN     # the corner only
    assert road_surface_cells(bev).any()
    frames = np.stack([_bev(), bev])
    assert np.all(bev_to_beams(frames)[0] == 1.0)
    assert np.all(bev_to_beams(frames)[1] < 1.0)


def test_forward_wall_distance():
    bev = _bev()
    # the straight-ahead beam crosses 10 m ahead in one grid cell
    row, col = _ahead(10.0)
    bev[0, row, col] = 255
    beams = bev_to_beams(bev)
    # the ray enters the cell at some radius inside the cell's extent
    assert abs(beams[AHEAD] - _cell_dist(row) / LIDAR_MAX_DIST) < 2 * CELL / LIDAR_MAX_DIST
    # neighbouring beams miss the single cell, and so does the rear fan
    assert beams[AHEAD - 1] == 1.0 and beams[AHEAD + 1] == 1.0
    assert beams[0] == 1.0 and beams[-1] == 1.0


def test_return_in_car_region_is_an_obstacle():
    # the car is no longer painted or masked: a bright return in the car's
    # region (a wall right at the car's edge, its points just outside the
    # bounding box but in a footprint cell) reads as an obstacle
    bev = _bev()
    bev[0, MID - 2, MID - 1:MID + 1] = 255   # the front-edge wall's cells
    assert bev_to_beams(bev)[AHEAD] < 1.0


def test_center_cell_return_is_not_an_obstacle():
    # the beam ignores the cell it lands on (the grid center, where the car
    # is): a return in the car's own cell is not an obstacle, so an
    # obstacle-free frame with only that return reads full range
    bev = _bev()
    bev[0, MID, MID] = 200   # the grid-center cell (beam sample 0)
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
    # the forward beams (the one at 0 deg and the one at -12 deg) hit the
    # wall near its face, not full range
    forward = AHEAD
    assert beams[forward] < 1.0 and beams[forward - 1] < 1.0
    assert abs(beams[forward] - 2.3 / LIDAR_MAX_DIST) < 2 * CELL / LIDAR_MAX_DIST


def test_banked_road_is_not_an_obstacle():
    # the road tilts in the car frame (the vehicle banks while drifting): a
    # smooth gradient of road returns in the central band, all of them below
    # the curb level, must not trigger
    bev = _bev()
    for i, r in enumerate(range(MID - 5, MID + 5)):
        bev[0, r, MID - 3:MID + 3] = i % BEV_CURB_LEVEL
    assert np.all(bev_to_beams(bev) == 1.0)
    # a curb ~20 cm above the road, 9.4 m ahead, is an obstacle. The gradient
    # fills the whole central band at this grid size, so the street level the
    # beams use is the band's median rather than the nominal road level, and
    # the curb has to clear that level by the curb margin
    row, col = _ahead(9.4)
    curb = int(road_levels(bev)[0]) + BEV_CURB_LEVEL + 1
    bev[0, row, col - 1:col + 2] = curb
    assert bev_to_beams(bev)[AHEAD] < 1.0
    assert curb > BEV_CURB_LEVEL   # still a curb, not a wall


def test_a_mid_scale_bev_reads_its_own_street_level():
    """A recording made before the BEV was anchored at the car has the road at
    mid-scale (128) instead of at 0, so nothing in its band sits below the road
    cap: the street level is then taken from the band itself, and a curb still
    shows up as an obstacle instead of the whole frame reading as one."""
    bev = _bev(128)
    assert road_levels(bev)[0] == 128
    assert np.all(bev_to_beams(bev) == 1.0)          # a plain road: nothing raised
    bev[0, *_ahead(10.0)] = 128 + BEV_CURB_LEVEL
    assert bev_to_beams(bev)[AHEAD] < 1.0            # the curb 10 m ahead counts


def test_batched_input():
    bev = _bev()
    bev[0, *_ahead(10.0)] = 255
    batch = np.stack([bev, _bev()])
    beams = bev_to_beams(batch)
    assert beams.shape == (2, N_BEAMS)
    row, _ = _ahead(10.0)
    assert abs(beams[0][AHEAD] - _cell_dist(row) / LIDAR_MAX_DIST) < 2 * CELL / LIDAR_MAX_DIST
    assert np.all(beams[1] == 1.0)


def test_angle_coverage():
    """The fan sweeps the whole circle, mirrored left/right about the travel
    direction: BEAM_FRONT beams above the BEV horizon row, BEAM_REAR behind it.
    Both arcs are odd, so one beam points straight ahead and one straight back.
    """
    angles = BEAM_ANGLES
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
    angles = BEAM_ANGLES
    rear = [i for i, a in enumerate(angles) if abs(a) > 90.0]
    front = [i for i, a in enumerate(angles) if abs(a) < 90.0]
    assert len(rear) == BEAM_REAR and len(front) == BEAM_FRONT
    bev = _bev()
    bev[0, MID + 2:MID + 10, :] = 200   # a wall spanning everything behind the car
    beams = bev_to_beams(bev)
    assert all(beams[i] < 1.0 for i in rear)
    assert all(beams[i] == 1.0 for i in front)


def test_a_cut_grid_reads_only_the_ground_it_kept():
    """The beams of a cut BEV sweep only the cells the cut left in it: a wall
    behind the car is simply not there for a forward-half grid."""
    full = _bev()
    full[0, MID + 2:MID + 10, :] = 200
    assert all(bev_to_beams(full)[i] < 1.0 for i in REAR_BEAMS)

    half = full[:, :BEV_N // 2, :]        # the rows --half-bev keeps
    assert np.all(bev_to_beams(half) == 1.0)
    quarter = half[:, :, BEV_N // 4:BEV_N - BEV_N // 4]   # and the middle columns
    assert np.all(bev_to_beams(quarter) == 1.0)


def test_rear_beams_are_the_rear_arc_of_the_grid():
    """rear_beams is the rear slice of the same fan, so a cut observation can
    carry what the dropped rows cannot show."""
    bev = _bev()
    bev[0, MID + 2:MID + 10, :] = 200
    np.testing.assert_allclose(rear_beams(bev),
                               bev_to_beams(bev)[REAR_BEAMS])
    assert len(REAR_BEAMS) == BEAM_REAR


def test_a_cut_grid_reads_the_ground_it_kept_unchanged():
    """The cut re-bases the beam samples onto the smaller grid, it does not move
    them: every ray that stays inside the forward half reads the same distance
    there as it does on the whole grid."""
    bev = _bev()
    bev[0, 24:41, 30:35] = BEV_CORRIDOR_MIN   # the road, up to the horizon row
    bev[0, *_ahead(10.0)] = 255               # a wall 10 m ahead of the car
    front = [i for i, angle in enumerate(BEAM_ANGLES) if abs(angle) < 90.0]
    np.testing.assert_allclose(bev_to_beams(crop_bev(bev, "half"))[front],
                               bev_to_beams(bev)[front], atol=1e-6)


# -- correct_lidar_bev (the road-corrected LiDAR) --------------------------

def _road_mask():
    road = np.zeros((BEV_N, BEV_N), float)
    road[MID - 10:MID, MID - 7:MID + 7] = 1.0
    return road


def test_correct_lidar_bev_fills_road_surface():
    # road cells that read below the curb level (a street-level leftover the
    # point-cloud pass missed) become the street level
    leftover = BEV_ROAD_LEVEL + BEV_CURB_LEVEL - 1
    bev = _bev(leftover)
    out = correct_lidar_bev(bev, _road_mask())
    assert (out[0, MID - 10:MID, MID - 7:MID + 7] == BEV_ROAD_LEVEL).all()
    # off-road cells are untouched
    assert out[0, 0, 0] == leftover
    assert out[0, -1, -1] == leftover


def test_correct_lidar_bev_keeps_curbs_and_walls():
    # a curb at the curb level survives the road correction, so it still
    # sticks out of the road
    leftover = BEV_ROAD_LEVEL + BEV_CURB_LEVEL - 1
    bev = _bev(leftover)
    bev[0, MID - 5, MID] = BEV_ROAD_LEVEL + BEV_CURB_LEVEL
    out = correct_lidar_bev(bev, _road_mask())
    assert out[0, MID - 5, MID] == BEV_ROAD_LEVEL + BEV_CURB_LEVEL
    # a tall obstacle too
    bev[0, MID - 5, MID] = 200
    out = correct_lidar_bev(bev, _road_mask())
    assert out[0, MID - 5, MID] == 200


def test_correct_lidar_bev_no_road_mask():
    bev = _bev(BEV_ROAD_LEVEL + BEV_CURB_LEVEL - 1)
    assert np.array_equal(correct_lidar_bev(bev, None), bev)


def test_beams_on_corrected_lidar():
    road = np.ones((BEV_N, BEV_N), float)
    # a curb on the road stops the forward beam uncorrected...
    bev = _bev()
    row, col = _ahead(9.4)
    bev[0, row, col - 1:col + 2] = BEV_ROAD_LEVEL + BEV_CURB_LEVEL
    assert bev_to_beams(bev)[AHEAD] < 1.0
    # ...and it survives the correction, so it still stops it
    assert bev_to_beams(correct_lidar_bev(bev, road))[AHEAD] < 1.0
    # street-level returns on the road are cleared by the correction: full range
    bev = _bev(BEV_ROAD_LEVEL + BEV_CURB_LEVEL - 1)
    assert np.all(bev_to_beams(correct_lidar_bev(bev, road)) == 1.0)


# -- obs_to_beams (the road by default, the LiDAR BEV with --lidar-beams) ---

def test_obs_to_beams_uses_lidar_bev():
    # with the flag: a street-level LiDAR BEV reads full range, an all-obstacle
    # BEV hits everywhere. Without it the beams read the road, and a grid with no
    # corridor painted on it has no road to cut them at all
    assert np.all(obs_to_beams({"bev": _bev()}, lidar=True) == 1.0)
    assert np.all(obs_to_beams({"bev": _bev(255)}, lidar=True) < 1.0)
    assert np.all(obs_to_beams({"bev": _bev(255)}) == 1.0)


def test_obs_to_beams_batched():
    # a batch of obs (each an array) gives (T, 20) either way
    obs = {"bev": np.stack([_bev(), _bev(255)])}
    beams = obs_to_beams(obs, lidar=True)
    assert beams.shape == (2, N_BEAMS)
    assert np.all(beams[0] == 1.0) and np.all(beams[1] < 1.0)
    assert obs_to_beams(obs).shape == (2, N_BEAMS)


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
    """A frame-stacked BEV (frames, BEV_N, BEV_N) yields one beam vector per frame.

    This is how the beams of a frame-stacked policy are rebuilt from the image
    the student sees: concatenated oldest frame first, the order SB3's
    VecFrameStack puts a stacked beams channel in.
    """
    single = np.zeros((BEV_N, BEV_N), np.uint8)
    single[MID - 4, MID + 2] = 200
    other = np.zeros((BEV_N, BEV_N), np.uint8)
    other[MID + 4, MID - 6] = 200
    stacked = np.stack([single, other])
    per_frame = np.concatenate([bev_to_beams(single), bev_to_beams(other)])
    np.testing.assert_allclose(bev_to_beams(stacked).reshape(-1), per_frame)


def test_agent_observation_channels_are_numpy():
    """Every channel the agent can read must be a plain numpy array.

    SB3 converts an episode's terminal observation with ``np.array``, so a
    non-numpy array reaching the observation crashes training.
    """
    from beamng_tech_env.core.obs import neutral_obs

    obs = neutral_obs()
    backend = {key: type(value).__name__ for key, value in obs.items()}
    assert all(isinstance(value, np.ndarray) for value in obs.values()), backend
    beams = obs_to_beams({"bev": np.zeros((BEV_N, BEV_N), np.uint8)})
    assert isinstance(beams, np.ndarray), type(beams).__name__


def test_beams_read_the_road_a_rig_carries():
    """The default beams are the road's own: a rig carrying the road's margin
    points gives, for every bearing, how far that bearing runs along the road
    before leaving it, cut at the LiDAR range.

    A road 8 m wide running from 10 m behind the car to 20 m in front of it cuts
    the beam pointing straight ahead at 20 m and the one 84 degrees to the left at
    the road's own edge, and nothing else is needed to compute them: there is no
    LiDAR in the picture.
    """
    view = {"edges": np.array([[[0.0, 4.0, 0.0], [0.0, -4.0, 0.0]],
                               [[20.0, 4.0, 0.0], [20.0, -4.0, 0.0]]]),
            "edges_back": np.array([[[-5.0, 4.0, 0.0], [-5.0, -4.0, 0.0]],
                                    [[-10.0, 4.0, 0.0], [-10.0, -4.0, 0.0]]]),
            "travel": np.array([1.0, 0.0, 0.0])}
    rig = types.SimpleNamespace(road_spine_view=lambda: view)
    beams = road_beams(rig)
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))
    side = int(np.argmin(np.abs(BEAM_ANGLES - 84.0)))
    assert beams[ahead] == pytest.approx(20.0 / LIDAR_MAX_DIST)
    assert beams[side] == pytest.approx(4.0 / LIDAR_MAX_DIST)  # 4.02 m, cut to 4 m
    assert road_beams(None) is None


def test_beams_are_reported_on_a_tenth_metre_ladder():
    """Every reading is a multiple of QUANT_STEP_M, the same grid the road's margin
    points sit on, and an edge moved by less than a step is invisible to the bearing
    that crosses it.
    """
    def _edges(width):
        return {"edges": np.array([[[0.0, width, 0.0], [0.0, -width, 0.0]],
                                   [[20.0, width, 0.0], [20.0, -width, 0.0]]]),
                "edges_back": np.array([[[0.0, width, 0.0], [0.0, -width, 0.0]]]),
                "travel": np.array([1.0, 0.0, 0.0])}

    def _rig(width):
        return types.SimpleNamespace(road_spine_view=lambda: _edges(width))

    side = int(np.argmin(np.abs(BEAM_ANGLES - 84.0)))
    # that bearing crosses the margin just past 4.1 m for both of these widths, so
    # the ladder reads them the same
    assert road_beams(_rig(4.1))[side] == pytest.approx(4.1 / LIDAR_MAX_DIST)
    assert road_beams(_rig(4.14))[side] == pytest.approx(4.1 / LIDAR_MAX_DIST)
    # a whole step further out is seen
    assert road_beams(_rig(4.2))[side] == pytest.approx(4.2 / LIDAR_MAX_DIST)
    narrow = road_beams(_rig(4.1))
    for beams in (narrow, bev_to_beams(_bev()), obs_to_beams({"bev": _bev()})):
        metres = beams * LIDAR_MAX_DIST
        on_ladder = metres / QUANT_STEP_M - np.round(metres / QUANT_STEP_M)
        assert np.all(np.abs(on_ladder) < 1e-3), beams  # float32 readings


def test_an_observation_with_no_road_reads_the_full_range():
    """Nothing to cut the beams: an env with no rig and no corridor painted on
    its BEV gives the full range, the way the raster always did."""
    assert np.all(obs_to_beams({}) == 1.0)
    assert np.all(obs_to_beams({"bev": _bev()}) == 1.0)
    assert np.all(obs_to_beams({}, lidar=True) == 1.0)


def test_the_beams_wrapper_follows_the_flag_not_the_observation():
    """The beams say the same thing whatever the observation carries.

    The same env, wrapped with and without --lidar-beams: the default reads the
    road the rig carries as geometry, the opt-in reads the LiDAR picture, and
    neither depends on whether the BEV image is still in the observation.
    """
    view = {"edges": np.array([[[0.0, 4.0, 0.0], [0.0, -4.0, 0.0]],
                               [[20.0, 4.0, 0.0], [20.0, -4.0, 0.0]]]),
            "edges_back": np.array([[[-5.0, 4.0, 0.0], [-5.0, -4.0, 0.0]]]),
            "travel": np.array([1.0, 0.0, 0.0])}
    bev = np.zeros((1, BEV_N, BEV_N), np.uint8)
    bev[0, MID - 10, MID] = 200       # a wall beside the road, off it

    class _Game(gym.Env):
        def __init__(self):
            super().__init__()
            self.rig = types.SimpleNamespace(road_spine_view=lambda: view)
            self.observation_space = spaces.Dict({
                "bev": spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8)})
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        def reset(self, seed=None, options=None):
            return {"bev": bev}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    road = BeamsWrapper(_Game()).reset()[0]["beams"]
    raster = BeamsWrapper(_Game(), lidar=True).reset()[0]["beams"]
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))
    assert road[ahead] == pytest.approx(20.0 / LIDAR_MAX_DIST)
    assert raster[ahead] < road[ahead]      # the wall the road beams ignore
