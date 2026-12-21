"""Pure observation math for the BeamNG.tech drift environments.

Everything in this module is a function of plain data (a State snapshot, a
point cloud, a drift reading) with no dependency on the game or on any
environment instance, so it can be unit-tested without launching BeamNG.tech
and reused by any environment that builds the same observation.
"""
import inspect
from functools import lru_cache

import numpy as np

from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    BEV_CORRIDOR_MAX,
    BEV_CORRIDOR_MIN,
    BEV_CURB_LEVEL,
    BEV_DOWN_RANGE,
    BEV_LEVELS,
    BEV_LEVELS_PER_M,
    BEV_MAX_HEIGHT,
    BEV_MIN_LEVEL,
    BEV_N,
    BEV_N_RAW,
    BEV_ROAD_LEVEL,
    BEV_ROAD_LIDAR_MAX,
    BEV_ROAD_Z_HALF,
    CAR_LEN,
    CAR_MASK_LAG_MAX,
    CAR_MASK_LAG_S,
    CAR_WID,
    CAR_Z_HI,
    CAR_Z_LO,
    DAMAGE_HIT_DELTA,
    DRIFT_ANGLE_SPEED_KPH,
    DRIFT_MAX_ANGLE,
    DRIFT_MIN_AIRSPEED,
    DRIFT_MIN_ANGLE,
    IMU_ACC_MAX,
    IMU_ANGVEL_MAX,
    LIDAR_MAX_DIST,
    TRAVEL_ALIGN_MIN_KPH,
)


def drift_from_state(state):
    """Per-vehicle drift telemetry from the State sensor, no game round trip.

    Mirrors the game's formulas (drift.lua:230-231): the drift angle is the
    absolute yaw difference between the velocity direction and the heading,
    signed by vel . (up x dir). The game's drift score is player-centric, so
    for a group of vehicles we compute a per-frame score proxy here instead.

    The angle is reported at any speed (0 at rest, where the velocity
    direction is undefined), but below DRIFT_ANGLE_SPEED_KPH it is scaled toward
    0 with the speed because the travel direction is unreliable. The BEV
    alignment damps it further below TRAVEL_ALIGN_MIN_KPH (see
    bev_rotation_angle).
    """
    vel = np.asarray(state["vel"], float)
    dirv = np.asarray(state["dir"], float)
    up = np.asarray(state["up"], float)
    speed_kph = float(np.linalg.norm(vel) * 3.6)
    if speed_kph > 0.0:
        d = dirv / np.linalg.norm(dirv)
        v = vel / np.linalg.norm(vel)
        # the game measures slip as a horizontal-plane (x, y) yaw difference
        # via atan2, not the full 3D angle (drift.lua:201-230); mirror that
        # exactly so the parity holds on slopes, where the 3D arccos would
        # pick up pitch
        yaw_diff = np.arctan2(d[1], d[0]) - np.arctan2(v[1], v[0])
        yaw_diff = (yaw_diff + np.pi) % (2.0 * np.pi) - np.pi
        angle = float(abs(np.degrees(yaw_diff)))
        sign = float(np.sign(np.dot(vel, np.cross(up, dirv))))
        # moving in reverse: the velocity has a backward component (the signed
        # angle is 0 for a straight reverse, so it can't be used for this)
        reversing = bool(np.dot(v, d) < 0.0)
    else:
        # at rest the velocity direction is undefined
        angle, sign, reversing = 0.0, 0.0, False
    if speed_kph < DRIFT_ANGLE_SPEED_KPH:
        angle *= speed_kph / DRIFT_ANGLE_SPEED_KPH
    is_drifting = (DRIFT_MIN_ANGLE < angle < DRIFT_MAX_ANGLE
                   and speed_kph > DRIFT_MIN_AIRSPEED)
    # per-frame score proxy, scaled so the reward stays in a similar range
    score_added = ((angle / DRIFT_MAX_ANGLE)
                   * (speed_kph / AIRSPEED_MAX_KPH) * 100.0
                   if is_drifting else 0.0)
    return {"angle": angle * sign, "airSpeed": speed_kph,
            "isDrifting": is_drifting, "scoreAdded": score_added,
            "reversing": reversing}


def car_rotation(state):
    """Rotation matrix whose COLUMNS are the car's [forward, left, up] axes in
    world space, built from the (normalised) dir and up vectors."""
    d = np.asarray(state["dir"], float)
    d /= np.linalg.norm(d)
    u = np.asarray(state["up"], float)
    u /= np.linalg.norm(u)
    left = np.cross(u, d)
    left /= np.linalg.norm(left)
    return np.stack([d, left, u], axis=1)  # columns [fwd, left, up]


def car_bev_rotation(state, up=None):
    """Rotation matrix whose COLUMNS are the BEV's [forward, left, up] axes in
    world space, with the up axis pinned to a fixed "up" instead of the car's
    up. By default the up is the WORLD up (gravity); pass ``up`` (e.g. the
    road surface normal at the car's position, see
    roads.Navigraph.road_normal_at) to align the BEV's z-axis with the road
    instead, so a sloped or banked road reads flat while body roll still does
    not tilt the height axis (the road is fixed, independent of the car's
    roll). The forward axis is the car's heading projected onto the plane
    perpendicular to ``up`` (the horizontal heading, yaw only, for world-up);
    the BEV grid rotation (the drift angle, see bev_rotation_angle) is applied
    on top of this in lidar_bev, as before. car_rotation (the full 3-D body
    rotation) is still used where the body frame is needed (derive_imu)."""
    d = np.asarray(state["dir"], float)
    u = (np.asarray(up, float) if up is not None
         else np.array([0.0, 0.0, 1.0]))
    un = float(np.linalg.norm(u))
    u = u / un if un >= 1e-6 else np.array([0.0, 0.0, 1.0])
    # the heading projected onto the plane perpendicular to up (for world-up
    # this is the horizontal heading, yaw only); the car's pitch relative to
    # the up is dropped
    fwd = d - float(d @ u) * u
    n = float(np.linalg.norm(fwd))
    if n < 1e-6:
        # heading (nearly) parallel to up: fall back to a fixed axis, then
        # project it onto the plane (keeps the frame orthonormal)
        ref = (np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9
               else np.array([0.0, 1.0, 0.0]))
        fwd = ref - float(ref @ u) * u
        fwd /= np.linalg.norm(fwd)
    else:
        fwd /= n
    left = np.cross(u, fwd)
    left /= np.linalg.norm(left)
    return np.stack([fwd, left, u], axis=1)


def wheel_plane_normal(positions):
    """The unit normal of the plane through the 4 wheel centers (the local
    road surface the wheels sit on), pointing up (positive z), or None when the
    positions are missing or the plane is degenerate.

    The wheels stay on the road even as the body rolls or pitches, so this
    normal is the local road normal - independent of body roll/pitch and
    measured where the car actually is. It is a better estimate of the road
    surface than the navigraph normal (a coarse average of the road graph's
    node normals): it follows the real slope and bank at the car's position.

    ``positions`` is a (4, 3) array of the wheel centers' world positions.

    The 4x3 SVD is tiny, so it is done on the CPU rather than in a
    vectorized pass that would cost a round trip per singular value.
    """
    w = np.asarray(positions, float)
    if w.shape != (4, 3):
        return None
    x = w - w.mean(axis=0)
    try:
        _, s, vt = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    # a degenerate plane (the wheels not on a common surface, e.g. airborne)
    # has a large smallest singular value; reject it
    if float(s[0]) < 1e-6 or float(s[-1]) > 0.5 * float(s[0]):
        return None
    n = vt[-1]
    if float(n[2]) < 0:
        n = -n
    return n


def drift_rotation(drift_angle_deg):
    """(cos, sin) of the grid->car-frame rotation at a drift angle: the BEV
    grid is aligned with the travel direction, so the car frame is rotated by
    pi/2 - slip relative to it."""
    slip = float(np.deg2rad(drift_angle_deg))
    th = 0.5 * np.pi - slip
    return np.cos(th), np.sin(th)


def bev_rotation_angle(drift, gear=0, damage_delta=0.0, prev_angle=None):
    """The BEV grid rotation (deg) for a drift reading: the drift angle,
    damped toward 0 below TRAVEL_ALIGN_MIN_KPH, or 0 while reversing in
    reverse gear.

    Below that speed the travel direction is unreliable, so only a fraction
    of the drift angle is applied (airSpeed / TRAVEL_ALIGN_MIN_KPH), ramping
    the grid from the car's heading to the travel direction as the speed
    builds up. While moving backwards in gear -1 the grid stays aligned with
    the car's heading (angle 0); moving backwards in any other gear (e.g.
    rolling back in 1st) keeps the alignment.

    On a step that registers a hit (``damage_delta`` at least
    DAMAGE_HIT_DELTA) the travel direction is unreliable in the same way -
    the car bounces and spins - so the rotation is not re-derived from the
    crash pose: ``prev_angle`` (the previous step's rotation) is reused
    unchanged. With no previous angle there is nothing to reuse, so the
    normal reading applies.
    """
    if damage_delta >= DAMAGE_HIT_DELTA and prev_angle is not None:
        return float(prev_angle)
    if drift.get("reversing", False) and int(gear) == -1:
        return 0.0
    angle = drift.get("angle", 0.0)
    airspeed = drift.get("airSpeed", 0.0)
    if airspeed <= TRAVEL_ALIGN_MIN_KPH:
        return angle * (airspeed / TRAVEL_ALIGN_MIN_KPH)
    return angle


def car_body_box(drift):
    """(m) half-extents of the car-body mask in the car frame: ``(forward,
    back, lateral)``.

    The ego footprint (CAR_LEN x CAR_WID) plus extra reach at the rear. The LiDAR
    cloud is read from shared memory and is up to one LiDAR update older than the
    pose the grid is built from, so at speed the body's own returns sit that much
    behind the pose and would leak into the grid as a phantom return behind the
    car (see CAR_MASK_LAG_S). The extra reach grows with speed, is capped, and
    moves to the front when reversing (then the body trails ahead of the pose);
    at rest the box is the plain footprint.
    """
    lag = min(CAR_MASK_LAG_MAX,
              float(drift.get("airSpeed", 0.0)) / 3.6 * CAR_MASK_LAG_S)
    if drift.get("reversing", False):
        return CAR_LEN / 2 + lag, CAR_LEN / 2, CAR_WID / 2
    return CAR_LEN / 2, CAR_LEN / 2 + lag, CAR_WID / 2


def lidar_bev(pc, state, drift, n=BEV_N_RAW, range_m=LIDAR_MAX_DIST, rot=None,
              gear=0, in_car_frame=False, rotation_angle=None, street_z=0.0):
    """Bird's eye view height grid: the car is in the center, the grid spans
    [-range_m, +range_m] around it, values are the highest LiDAR return per
    cell relative to the local street level (``street_z``, the z of the road
    surface under the car in the BEV frame), as the observation level (0..255)
    divided by 255. The street sits at BEV_ROAD_LEVEL (128): the axis reaches
    BEV_Z_RANGE metres above it and BEV_DOWN_RANGE metres below it, so a step is
    the same height on either side, and a deeper return reads the floor
    BEV_MIN_LEVEL (48) instead of the bottom of the scale - the values below it
    are reserved for markers such as the painted route line. The road surface the
    point-cloud pass has dropped reads the street level, so whatever stands above
    it - a curb, a wall, another car - is brighter, and anything the cloud sees
    below the street (a ditch, the ground under a bridge) is darker. Returns higher than
    BEV_MAX_HEIGHT (above the top of the range: tunnel/overpass ceilings) are
    dropped so they don't read as obstacles. The grid is aligned with the
    travel direction (rotated by the drift angle, damped toward the car's
    heading below TRAVEL_ALIGN_MIN_KPH - see bev_rotation_angle). The car is
    not painted: its own body returns (the roof LiDAR catches the car, mostly
    the rear) are dropped at the point-cloud stage by the body box, so a wall
    right at the car's edge keeps its points (outside the box) and the beams
    (wrappers.bev_to_beams) read the grid as-is, with no car mask. The box is
    wide in x/y and narrow in z (CAR_Z_LO..CAR_Z_HI, the body height the roof
    LiDAR sees), so the roof line, the spoiler and the rear window are cut while
    the road and the low parts of an obstacle that passes through the footprint
    keep their points; anything outside the footprint is untouched. At speed the
    box reaches further to the rear (see car_body_box), because the cloud is a
    little older than the pose the grid is built from and the body's trailing
    edge would otherwise show up as a phantom return behind the car.

    ``rotation_angle`` (deg) overrides the grid rotation when the caller
    already has this step's angle (the rig caches it per step, the damage
    freeze included); it is derived from ``drift`` and ``gear`` when omitted.

    ``n`` is the grid size: the default is the LiDAR's own BEV_N_RAW grid. The
    observation is built by binning the cloud straight at BEV_N (see core.rig
    and :func:`downscale_bev`): pooling a finer grid takes the highest return in
    every block, and every finer cell sits inside exactly one coarser cell, so
    binning at the coarser size gives the same grid without building the fine one.

    ``street_z`` is the z of the local street level (the road surface under the
    car) in the BEV frame, metres relative to the car's position; 0 (the
    default) means the car's own height is the zero of the range, which is what
    the offline tests and the off-road case use.
    """
    angle = (float(rotation_angle) if rotation_angle is not None
             else bev_rotation_angle(drift, gear))
    c, s = drift_rotation(angle)

    pc = np.asarray(pc, float)
    out = np.full((n, n), np.nan, np.float32)
    if pc.size == 0:
        return out
    if in_car_frame:
        # the points are already in the car frame and the car body is already
        # removed (rig._remove_road_surface): skip the transform and the
        # car-body mask
        x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    else:
        # the BEV rotation (world-up by default; the rig passes the road
        # normal, see car_bev_rotation), so body roll does not tilt the
        # height axis
        R = rot if rot is not None else car_bev_rotation(state)
        p = (pc - np.asarray(state["pos"], float)) @ R   # [fwd, left, up]
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        # drop the car's own body returns in the car frame: wide in x/y
        # (covers the full LiDAR-visible body) but narrow in z (the body
        # height), so the road and low obstacles just outside the box keep
        # their points
        fwd_lim, back_lim, lat_lim = car_body_box(drift)
        in_car = ((x <= fwd_lim) & (x >= -back_lim) & (np.abs(y) <= lat_lim)
                  & (z >= CAR_Z_LO) & (z <= CAR_Z_HI))
        x, y, z = x[~in_car], y[~in_car], z[~in_car]
    if x.size == 0:
        return out
    dx, dy = x * c - y * s, x * s + y * c
    ix = ((dx + range_m) * n / (2 * range_m)).astype(int)
    iy = ((dy + range_m) * n / (2 * range_m)).astype(int)
    m = (ix >= 0) & (iy >= 0) & (ix < n) & (iy < n) & (z <= street_z + BEV_MAX_HEIGHT)
    cell = (n - 1 - iy[m]) * n + ix[m]
    # the height as an observation level, floored at BEV_MIN_LEVEL so a LiDAR
    # reading can never reach the values the route line is painted with. It is
    # kept in the grid's own dtype: maximum.at only runs its fast loop when the
    # values match the array it scatters into, and a float64 value into a
    # float32 array makes it cast element by element
    h = np.clip((z[m] - street_z + BEV_DOWN_RANGE) * BEV_LEVELS_PER_M
                + BEV_MIN_LEVEL, BEV_MIN_LEVEL, BEV_LEVELS).astype(np.float32) / BEV_LEVELS
    # max height per cell in one O(N) pass via an unbuffered ufunc;
    # ~3-4x faster than argsort + unique + reduceat on a full point cloud
    out_flat = np.full(n * n, -np.inf, np.float32)
    np.maximum.at(out_flat, cell, h)
    out_flat[out_flat == -np.inf] = np.nan
    return out_flat.reshape(n, n)


def downscale_bev(grid, n=BEV_N):
    """Downscale a finer BEV grid to the observation size, block by block.

    grid: an (m, m) BEV height grid (or a batch of them, (..., m, m)) in the
    [0, 1] range with NaN for "no LiDAR return", as lidar_bev returns; m must
    be a multiple of n. Every output cell is the highest return in its block:
    max-pooling keeps a thin wall that only covers part of a cell, which an
    average would wash out, and a block with no return at all stays NaN (empty).
    """
    grid = np.asarray(grid)
    if grid.ndim < 2 or grid.shape[-1] != grid.shape[-2]:
        raise ValueError(f"expected a square BEV grid, got {grid.shape}")
    if grid.shape[-1] % n:
        raise ValueError(f"cannot pool a {grid.shape[-1]}x{grid.shape[-1]} "
                         f"BEV into {n}x{n} evenly")
    k = grid.shape[-1] // n
    if k == 1:
        return grid
    blocks = grid.reshape(grid.shape[:-2] + (n, k, n, k))
    # NaN means "no return", so a block counts only if it holds at least one,
    # and the fill keeps the grid's dtype so the pooling stays in one pass
    pooled = np.where(np.isfinite(blocks),
                      blocks, np.asarray(-np.inf, blocks.dtype)).max(axis=(-1, -3))
    return np.where(np.isfinite(pooled), pooled, np.nan)


def bev_to_obs(grid):
    """[0, 1] float BEV grid (NaN = no LiDAR return) -> the uint8 observation.

    Empty cells become the street level (BEV_ROAD_LEVEL, the middle of the
    scale); a leading channel dim is added so SB3's CombinedExtractor sees a
    3-D image space and runs a CNN on the BEV instead of flattening it.
    """
    grid = np.nan_to_num(grid, nan=BEV_ROAD_LEVEL / BEV_LEVELS)
    return (np.clip(grid, 0.0, 1.0) * BEV_LEVELS).round().astype(np.uint8)[None, ...]


def reanchor_bev(bev):
    """Move a recorded BEV onto the current, street-centred height axis.

    Recordings made before the height axis was centred on the street put the
    road at 0 with the whole range above it, so every reading sits in the lower
    half of the scale. Halving the readings and adding the street level puts
    them where the current pipeline expects them (128 = the street, an obstacle
    above it, ground below it), and a grid whose most common value is already
    the street level is returned as it is, so re-anchoring a current BEV costs
    nothing but the check. ``bev`` is a uint8 (1, n, n) BEV or a batch of them.
    """
    bev = np.asarray(bev)
    grid = bev_grid(bev)
    if grid.shape[-1] * grid.shape[-2] == 0:
        return bev
    cells = grid.shape[-1] * grid.shape[-2]
    frames = grid.reshape(-1, cells)
    # each frame is judged on its own, so a batch mixing old and new recordings
    # only re-anchors the old ones
    legacy = [np.bincount(frame, minlength=256).argmax() < BEV_ROAD_LEVEL
              for frame in frames]
    out = frames.copy()
    out[legacy] = BEV_ROAD_LEVEL + frames[legacy] // 2
    out = out.astype(np.uint8).reshape(grid.shape)
    return out[..., None, :, :] if bev.ndim == 4 else out[None, ...]


def correct_lidar_bev(bev, road):
    """The road-corrected LiDAR BEV: the road network flattens the street level
    on the road surface, everything else stays as the LiDAR saw it.

    Every cell the road mask marks drivable whose reading is below the curb
    level (empty, or a road-surface leftover the point-cloud pass missed) is
    set to the street level; a reading at or above it - a curb, a wall's base,
    another car - is kept, so curbs still stick out of the road. Off-road cells
    are untouched. ``bev`` is a uint8 LiDAR BEV ((1, n, n) or (n, n)); ``road``
    a road mask (1.0 = drivable, same grid convention as the LiDAR BEV) or None
    (no correction, ``bev`` returned as-is). The route corridor is painted after
    this (see :func:`draw_route_corridor`), so it is never flattened away, and
    the beams are computed on the result (wrappers.bev_to_beams).
    """
    if road is None:
        return bev
    bev = np.asarray(bev)
    road = np.asarray(road, float)
    if road.ndim == 3 and road.shape[0] == 1:
        road = road[0]
    fill = (road > 0.5) & (bev < BEV_ROAD_LEVEL + BEV_CURB_LEVEL)
    return np.where(fill, BEV_ROAD_LEVEL, bev).astype(bev.dtype, copy=False)


# how far a cell's reading can sit from the nominal street level and still be
# the road itself: a metre either side covers a sloping or banked street, while
# a wall, a ceiling or the ground under a bridge sits outside it
_LEVEL_WINDOW = int(BEV_LEVELS_PER_M)


@lru_cache(maxsize=None)
def _center_band(rows, cols):
    """A (rows, cols) mask of the cells within 8 m ahead and 4 m to the side of
    the car: the band whose returns give the street level.

    A grid is the full BEV_N grid, the raw BEV_N_RAW point-cloud grid, or a cut
    of the first (see wrappers.crop_bev), which keeps the same cells and only
    drops rows or columns, so the band is the same physical ground on any of
    them. A cut that dropped the rows behind the car has no band there.
    """
    grid_n = BEV_N_RAW if max(rows, cols) > BEV_N else BEV_N
    cell = 2.0 * LIDAR_MAX_DIST / grid_n
    left = -LIDAR_MAX_DIST + (np.arange(cols) + 0.5) * cell
    forward = LIDAR_MAX_DIST - (np.arange(rows) + 0.5) * cell
    return (np.abs(forward)[:, None] < 8.0) & (np.abs(left)[None, :] < 4.0)


def bev_grid(bev):
    """The BEV as a CPU numpy grid without its leading channel dim.

    (1, n, n) -> (n, n), batched (..., 1, n, n) -> (..., n, n). The beam math is
    a handful of arrays this small, so plain numpy is enough."""
    return bev[..., 0, :, :] if (bev.ndim >= 3 and bev.shape[-3] == 1) else bev


def road_levels(grid):
    """Per-frame street level (one per BEV): the median of the road-like returns
    in the central band around the car.

    The street sits in the middle of the scale (BEV_ROAD_LEVEL), but a road that
    banks or slopes under the car returns a little above or below it, so the
    beams use the band's own median rather than the nominal level. A cell more
    than a metre off that level is a wall, a ceiling or the ground under a
    bridge rather than the street, and the painted route corridor
    (BEV_CORRIDOR_MIN..BEV_CORRIDOR_MAX) marks road under the car, so both count
    as the street level here.
    """
    band = grid[..., _center_band(grid.shape[-2], grid.shape[-1])]
    band = np.where((band >= BEV_CORRIDOR_MIN) & (band <= BEV_CORRIDOR_MAX),
                    BEV_ROAD_LEVEL, band)
    road_like = np.abs(band - BEV_ROAD_LEVEL) <= _LEVEL_WINDOW
    return np.median(np.where(road_like, band, BEV_ROAD_LEVEL), axis=-1)


def draw_route_corridor(bev, corridor):
    """Stamp the road the route runs on onto the BEV as the corridor gradient.

    ``corridor`` is a uint8 (n, n) grid of levels (roads.RoadSurface.corridor_grid:
    BEV_CORRIDOR_MIN on the centerline, BEV_CORRIDOR_MAX at the edge of the road,
    0 off it), or a matching batch of them. Where the road raster and the LiDAR
    disagree the raster wins: a cell on the route's road is stamped whatever it
    reads up to BEV_ROAD_LIDAR_MAX (140, about 0.3 m above the street), so a
    stray return, a low curb or a road-surface leftover over the street is
    flattened to the road. Only a reading above that keeps its LiDAR value, so
    the corridor still shows what stands higher than a curb on the route. A cell
    deeper than half the street's Z band, BEV_ROAD_Z_BAND metres centred on the
    frame's street level, is left alone too: a route running on an elevated
    street (a bridge, a ramp) is not the ground under it. ``bev`` is a uint8
    (1, n, n) BEV or a batch of them; the result has the same shape.
    """
    bev = np.asarray(bev)
    grid = bev_grid(bev)
    levels = np.asarray(corridor, np.uint8)
    if levels.ndim == 2 and grid.ndim == 3:
        levels = np.broadcast_to(levels, grid.shape)
    street = road_levels(grid)[..., None, None]
    painted = ((levels > 0) & (grid >= street - BEV_ROAD_Z_HALF)
               & (grid <= BEV_ROAD_LIDAR_MAX))
    out = grid.copy()
    out[painted] = levels[painted]
    return out[..., None, :, :] if bev.ndim == 4 else out[None, ...]


def obstacle_cells(bev, n=BEV_N_RAW):
    """The cells of a BEV that read at least BEV_CURB_HEIGHT above the street
    level, as a boolean grid in the BEV's (row = forward, col = the car's left)
    convention.

    This is what a beam stops at: curbs, sidewalks, walls and anything else the
    point cloud returns above the street. ``bev`` is the
    0-255 observation grid, either the raw 256x256 one the cloud is binned into
    or the 64x64 image the policy sees - a grid smaller than ``n`` is upscaled
    cell by cell, so a coarse cell lights every fine cell it pooled. Batched
    grids keep their leading axes."""
    grid = bev_grid(np.asarray(bev))
    raised = grid >= road_levels(grid)[..., None, None] + BEV_CURB_LEVEL
    if n != grid.shape[-1]:
        step = n // grid.shape[-1]
        raised = np.repeat(np.repeat(raised, step, axis=-2), step, axis=-1)
    return raised


def road_surface_cells(bev):
    """The cells the route's road is rasterized on, as a boolean grid in the
    BEV's (row = forward, col = the car's left) convention.

    These are the cells stamped with the corridor band (BEV_CORRIDOR_MIN to
    BEV_CORRIDOR_MAX), so the surface the beams are measured against is the same
    road the corridor shows and the on-road test believes in. A frame with no
    corridor painted at all (no route planned) has no rasterized road, and reads
    all False: there is then nothing for a beam to stop at."""
    grid = bev_grid(np.asarray(bev))
    return (grid >= BEV_CORRIDOR_MIN) & (grid <= BEV_CORRIDOR_MAX)


def reset_is_eval():
    """True when reset() runs inside SB3's evaluate_policy: the eval callback
    reuses this env, so those resets interrupt the training episode and are
    not episode terminations."""
    frame = inspect.currentframe()
    while frame is not None:
        if frame.f_code.co_name == "evaluate_policy":
            return True
        frame = frame.f_back
    return False


def derive_imu(prev, state):
    """Accel and angular velocity from two consecutive State snapshots.

    Stateless form of the per-step IMU derivation (the caller owns the
    previous snapshot). Channels are in the car frame with the [fwd, left, up]
    axis order: acc = [longitudinal, lateral, vertical] (kinematic d(vel)/dt,
    so no gravity offset in the vertical channel, unlike the raw IMU),
    angvel = [roll, pitch, yaw] rates in rad/s.

    ``prev`` is a dict with ``vel``/``dir``/``up``/``time`` (or ``None`` for
    the first step). Returns (acc, angvel) as float32 arrays, clipped to the
    sensor limits.
    """
    if prev is None:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    dt = float(state["time"]) - float(prev["time"])
    if dt < 0.04:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)

    R = car_rotation(state)
    v_car = R.T @ np.asarray(state["vel"], float)
    v_car_prev = car_rotation(prev).T @ np.asarray(prev["vel"], float)
    acc = (v_car - v_car_prev) / dt

    dR = R.T @ car_rotation(prev)
    skew = 0.5 * np.array([
        dR[2, 1] - dR[1, 2],
        dR[0, 2] - dR[2, 0],
        dR[1, 0] - dR[0, 1],
    ])
    theta = float(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    if theta > 1e-4:
        angvel = skew * (theta / np.sin(theta)) / dt
    else:
        angvel = skew / dt

    acc = np.clip(acc / IMU_ACC_MAX, -1.0, 1.0)
    angvel = np.clip(angvel / IMU_ANGVEL_MAX, -1.0, 1.0)
    return acc.astype(np.float32), angvel.astype(np.float32)


def state_snapshot(state):
    """Copy the fields of a State snapshot that the derived IMU needs.

    ``vehicle.state`` is mutated in place by the next sensor poll, so a
    reference would make the previous snapshot identical to the current one
    (dt = 0); copy the fields instead.
    """
    return {
        "vel": np.array(state["vel"], float),
        "dir": np.array(state["dir"], float),
        "up": np.array(state["up"], float),
        "time": float(state["time"]),
    }


def neutral_obs():
    """A zeroed observation with the BEV at the street level, used to end an
    episode when a recovery leaves no usable sensor data.

    Every channel is a plain numpy array, like the env's other observations.
    """
    obs = {
        "rpm":         np.zeros(1, dtype=np.float32),
        "imu_acc":     np.zeros(3, dtype=np.float32),
        "imu_angvel":  np.zeros(3, dtype=np.float32),
        "drift_angle": np.zeros(1, dtype=np.float32),
        "airspeed":    np.zeros(1, dtype=np.float32),
        "is_shifting": np.zeros(1, dtype=np.float32),
        "gear":        np.zeros(1, dtype=np.float32),
        "ffb":         np.zeros(1, dtype=np.float32),
        "steering":    np.zeros(1, dtype=np.float32),
        "bev":         bev_to_obs(np.full((BEV_N, BEV_N),
                                         BEV_ROAD_LEVEL / 255.0, np.float32)),
    }
    return {k: v for k, v in obs.items()}
