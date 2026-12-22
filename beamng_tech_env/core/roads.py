"""Road-geometry math for the road sensor: derive a road BEV from the game's
road data.

The primary source is the **full navigraph**, fetched once from the game
(``GetRoadGraph``) and cached in memory (:class:`Navigraph`): it is the whole
road network (every segment, with its half-width), so ``Navigraph.to_bev``
rasterizes the complete road around the car - including the road *behind* it
and intersecting roads - with no per-step game round trip. It covers tunnels.
Only segments at the car's height (within ``ROAD_BEV_Z_TOL``) are rasterized,
so overpasses and roads under bridges do not appear in the BEV.
``get_navigraph`` fetches it once per process and caches it.

Two secondary sources are kept. A per-vehicle ``beamngpy.sensors.RoadsSensor``
gives the road the vehicle is on as parametric cubic curves (centerline +
left/right edges); ``roadsensor_polylines`` / ``roadsensor_to_bev`` consume a
reading. The **DecalRoad** network (``scenario.get_road_network``) is a dict of
roads with sampled ``edges`` (left/middle/right cross-sections);
``RoadNetwork`` / ``roads_to_bev`` consume it; it does not include tunnels.
The world frame is X/Y horizontal, Z up (the State sensor's spawn up is
``[0, 0, 1]``).

Route planning defers to the game's own pathfinding: ``plan_route_game`` runs
the game's ``map.getPointToPointPath`` (the same function the in-game route
planner and navigation use, with the game's parameters) via a single
``QueueLuaCommandGE`` round trip and builds a :class:`Route` from the planned
node positions, so the route follows exactly the road sections the in-game
navigation would. ``display_route_game`` shows that route in-game with the
game's own navigation (``core_groundMarkers.setPath``): there is no in-memory
route planner, the graph the :class:`Navigraph` keeps is only used to rank the
pins an episode's route is built between by road distance (``road_distances``,
``pin_road_distances``): the env drops pins on the network's road centerlines
(``route_pins``) and the game plans a leg from one to the next. The one
exception is a walked route (``walk_route``), which traces connected road
sections turn by turn over that graph instead of asking the game to pathfind
between two ends. A
:class:`Route` carries its dense 3D centerline, its waypoints (evenly spaced
targets plus one at every planned node), its length, and the distance from a
world position to the nearest waypoint.

All BEVs share one grid convention (matching the LiDAR BEV): row 0 = forward,
col 0 = the car's left, 1.0 = drivable. Everything here is a function of plain
data, so it can be unit-tested without launching BeamNG.tech. The road grid is
the road-surface reference: it marks the road cells of the road-corrected LiDAR
BEV (obs.correct_lidar_bev) and gives the debug window its road surface
outlines and centerline. The planned route's road is rasterized the same way
(:meth:`RoadSurface.corridor_grid`) so it can be painted onto that BEV as a
corridor gradient (obs.draw_route_corridor).
"""
import heapq
import math

import numpy as np

from beamng_tech_env.core.constants import (
    BEV_CORRIDOR_MAX,
    BEV_CORRIDOR_MIN,
    BEV_N,
    BRAKE_ACCEL,
    CORNER_LAT_ACCEL,
    CORNER_READ_M,
    IDEAL_SPEED_MAX_KPH,
    IDEAL_SPEED_MIN_KPH,
    LIDAR_MAX_DIST,
    LOOKAHEAD_MAX_M,
    LOOKAHEAD_MIN_M,
    ON_ROAD_TOL,
    PIN_MIN_SEGMENT,
    PIN_SPACING,
    ROAD_BEV_Z_TOL,
    ROAD_SURFACE_TOL,
    ROUTE_DIVERGENCE_MAX,
    ROUTE_DOUBLE_ARC,
    ROUTE_DOUBLE_DIST,
    ROUTE_DOUBLE_RUN,
    ROUTE_DOUBLE_SAMPLE,
    ROUTE_DOUBLE_TURN_ANGLE,
    ROUTE_DOUBLE_Z_TOL,
    ROUTE_HOP_LEG_LIMIT,
    ROUTE_LEG_LIMIT,
    ROUTE_MEMORY_AHEAD_M,
    ROUTE_MEMORY_BEHIND_M,
    ROUTE_MIN_LEG_ARC,
    ROUTE_MIN_LENGTH,
    ROUTE_ORIENT_DIST,
    ROUTE_PROGRESS_END_MARGIN,
    ROUTE_PROGRESS_MAX_DIST,
    ROUTE_PROGRESS_TIE_DIST,
    ROUTE_PROGRESS_TRACK_WINDOW,
    ROUTE_PROGRESS_TRAVEL_MIN_SPEED,
    ROUTE_STITCH_MAX,
    ROUTE_SURFACE_CELL,
    ROUTE_SURFACE_DEFAULT_HALF_WIDTH,
    ROUTE_SURFACE_MERGE,
    ROUTE_WALK_ACROSS_DEG,
    ROUTE_WALK_ATTEMPTS,
    ROUTE_WALK_CROSSING_NODE_M,
    ROUTE_WALK_CROSSING_Z_M,
    ROUTE_WALK_JUNCTION_DEG,
    ROUTE_WALK_LENGTH,
    ROUTE_WALK_MAX_SECTIONS,
    ROUTE_WALK_MAX_TURN_DEG,
    ROUTE_WALK_MIN_ACCEPT_M,
    ROUTE_WALK_MIN_TURN_RADIUS_M,
    ROUTE_WALK_PARALLEL_DEG,
    ROUTE_WALK_PARALLEL_GAP_M,
    ROUTE_WALK_STRAIGHT_DEG,
    TURN_AHEAD_M,
    WAYPOINT_DEBUG_MAX_DIST,
    WAYPOINT_MERGE_DIST,
)
from beamng_tech_env.core.obs import bev_rotation_angle, drift_from_state

# the grid axes a caller that gives no heading gets: the world X and Y axes
_WORLD_FWD = np.array([1.0, 0.0, 0.0])
_WORLD_LEFT = np.array([0.0, 1.0, 0.0])


def car_grid_axes(state, gear=0, drift=None, angle=None):
    """The world vectors for the road BEV's grid axes (fwd = grid "up",
    left = grid "right"), aligned the same way the LiDAR BEV is (travel
    direction, damped toward the heading below TRAVEL_ALIGN_MIN_KPH, the
    heading when reversing in gear -1 - see obs.bev_rotation_angle).

    ``drift`` (a drift_from_state reading) may be passed by a caller that
    already has one to skip a second drift_from_state - that call does H2D
    copies of the State vectors and a sync, so recomputing it here would
    double that cost. ``angle`` (deg) overrides the rotation outright when the
    caller already has this step's value (the rig caches it per step, the
    damage freeze included); it is derived from ``drift`` and ``gear`` when
    omitted."""
    dirv = np.asarray(state["dir"], float)
    dirv /= np.linalg.norm(dirv)
    up = np.asarray(state["up"], float)
    up /= np.linalg.norm(up)
    left = np.cross(up, dirv)
    left /= np.linalg.norm(left)
    if angle is None:
        if drift is None:
            drift = drift_from_state(state)
        theta = np.deg2rad(bev_rotation_angle(drift, gear))
    else:
        theta = np.deg2rad(float(angle))
    fwd = np.cos(theta) * dirv + np.sin(theta) * left
    left_grid = np.cross(up, fwd)
    left_grid /= np.linalg.norm(left_grid)
    return fwd, left_grid


class RoadNetwork:
    """A cached, vectorized view of a ``get_road_network`` result.

    The fetch itself (``beamng.scenario.get_road_network``) takes ~1.5 s on
    west_coast_usa, so it is done once and this object is reused across
    steps; per-step ``nearby`` is a single vectorized distance op over all
    edge points, not a per-road Python loop.
    """

    def __init__(self, road_spec):
        self._roads = {}
        self._ids = []
        pts, idx = [], []
        for road_id, road in road_spec.items():
            left, middle, right = road_edge_arrays(road)
            if left.shape[0] == 0:
                continue
            i = len(self._ids)
            self._ids.append(road_id)
            self._roads[i] = {
                "id": road_id,
                "left": left,
                "middle": middle,
                "right": right,
                "half_width": 0.5 * np.linalg.norm(left - right, axis=1),
            }
            pts.append(np.vstack((left, middle, right)))
            idx.append(np.full(3 * left.shape[0], i, np.int32))
        if pts:
            self._pts = np.concatenate(pts, axis=0)
            self._road_idx = np.concatenate(idx)
        else:
            self._pts = np.empty((0, 3), float)
            self._road_idx = np.empty((0,), np.int32)

    def nearby(self, pos, limit_m=LIDAR_MAX_DIST, z_tol=ROAD_BEV_Z_TOL):
        """The roads that come within ``limit_m`` of ``pos`` (horizontal X/Y
        distance to any edge node, within ``z_tol`` of its height) as a list
        of per-road dicts in the ``nearby_road_edges`` format. Intersecting
        roads are included: a road counts if *any* of its nodes is within the
        limit. The height filter keeps other levels of the network (overpasses
        and roads under bridges) out of the BEV."""
        pos = np.asarray(pos, float)
        if self._pts.shape[0] == 0:
            return []
        d2 = ((self._pts[:, 0] - pos[0]) ** 2
              + (self._pts[:, 1] - pos[1]) ** 2)
        dz = np.abs(self._pts[:, 2] - pos[2])
        near = np.unique(self._road_idx[(d2 <= limit_m * limit_m) & (dz <= z_tol)])
        return [self._roads[int(i)] for i in near]


def nearby_road_edges(road_spec, pos, limit_m=LIDAR_MAX_DIST,
                      z_tol=ROAD_BEV_Z_TOL):
    """The roads of a ``get_road_network`` result that come within ``limit_m``
    of ``pos`` (horizontal X/Y distance to any edge node, within ``z_tol`` of
    its height).

    This is not just the road the car is on: a road counts if *any* of its
    edge nodes is within the limit, so intersecting roads (whose nodes reach
    into the limit) are included too. Returns a list of dicts, one per nearby
    road: ``{"id", "left", "middle", "right", "half_width"}`` where the
    arrays are (N, 3) and ``half_width`` is (N,) = half the left-right edge
    distance per cross-section (the local road half-width).

    Convenience wrapper over ``RoadNetwork`` (which caches the per-road
    arrays when the same network is queried repeatedly).
    """
    return RoadNetwork(road_spec).nearby(pos, limit_m, z_tol)


def road_edge_arrays(road):
    """One road's ``edges`` ({"left","middle","right"} triplet list) -> three
    (N, 3) float arrays (left, middle, right), aligned per cross-section.

    A road without edges gives three empty (0, 3) arrays.
    """
    edges = road.get("edges") or []
    if not edges:
        empty = np.empty((0, 3), float)
        return empty, empty, empty
    left = np.array([e["left"] for e in edges], float)
    middle = np.array([e["middle"] for e in edges], float)
    right = np.array([e["right"] for e in edges], float)
    return left, middle, right


# the (rows, cols) float32 meshgrid per grid size n, cached: the rasterizer
# rebuilds it on every call, but it depends only on n
_RASTER_GRIDS = {}


def _rasterize_centerline(mids, hws, pos, n, range_m, fwd, left):
    """Rasterize centerline points (``mids``: (N, 2), ``hws``: (N,) local
    half-widths) onto an (n, n) grid centered on the car. A cell is drivable
    (1.0) if its center is within the local half-width of any centerline
    point, else 0.0.

    Grid convention (matches the LiDAR BEV): row 0 = forward (``fwd``), col 0
    = the car's left (``left``).

    The union test is one (n, n, N) pass: the squared gap from every cell to
    every sample, minus the sample's half-width squared, min over the samples
    (a cell is painted when that min is <= 0). A few large async kernels with
    no per-sample Python loop and no boolean-index syncs. The result is
    accurate to the sampling spacing (well below the cell size).
    """
    mids = np.asarray(mids, float)
    hws = np.asarray(hws, float)
    pos = np.asarray(pos, float)
    fwd = np.asarray(fwd, float)
    left = np.asarray(left, float)
    if mids.shape[0] == 0:
        return np.zeros((n, n), float)
    cell = 2.0 * range_m / n
    # sample centers in grid units: col 0 = far left (+left), row 0 = forward
    d = mids - pos[:2]
    col0 = (range_m - d @ left[:2]) / cell - 0.5
    row0 = (range_m - d @ fwd[:2]) / cell - 0.5
    # integer stamp radius per sample; drop samples whose disk is fully
    # outside the grid (they can paint no cell)
    R = np.ceil(hws / cell).astype(np.int64)
    keep = ((row0 + R >= 0) & (row0 - R < n)
            & (col0 + R >= 0) & (col0 - R < n))
    if not keep.any():
        return np.zeros((n, n), float)
    row0, col0, hws = (x.astype(np.float32) for x in
                      (row0[keep], col0[keep], hws[keep]))
    # the exact union test: a cell is drivable when its center is within the
    # half-width of any sample (the min over samples of the squared gap to the
    # sample's disk is <= 0). The (n, n, N) temporaries are unavoidable here,
    # and float32 keeps them cheap: the grid units are small, so the precision
    # loss is far below the cell size
    grid = _RASTER_GRIDS.get(n)
    if grid is None:
        grid = np.meshgrid(np.arange(n, dtype=np.float32),
                           np.arange(n, dtype=np.float32), indexing="ij")
        _RASTER_GRIDS[n] = grid
    rows, cols = grid
    dr = rows[:, :, None] - row0[None, None, :]   # (n, n, N)
    dc = cols[:, :, None] - col0[None, None, :]   # (n, n, N)
    d2 = (dr * dr + dc * dc) * (cell * cell)                    # (n, n, N)
    ok = (d2 - (hws * hws)[None, None, :]).min(axis=2) <= 0.0   # (n, n)
    return ok.astype(float)



















def roads_to_bev(roads, pos, n=BEV_N, range_m=LIDAR_MAX_DIST,
                 fwd=None, left=None):
    """Rasterize the nearby roads onto an (n, n) grid centered on the car.

    The grid spans [-range_m, +range_m] around the car in the frame given by
    the world vectors ``fwd`` (grid "up", row 0) and ``left`` (grid "left",
    column 0 - matching the LiDAR BEV) - pass the car's heading axes for a
    car-aligned grid, or rotated axes to match the LiDAR BEV's travel-direction
    alignment. Defaults to the world X (fwd) and Y (left) axes.

    A cell is drivable (1.0) if it is within the local half-width of any
    nearby road's centerline, else 0.0.
    """
    pos = np.asarray(pos, float)
    fwd = _WORLD_FWD if fwd is None else np.asarray(fwd, float)
    left = _WORLD_LEFT if left is None else np.asarray(left, float)
    fwd = fwd / np.linalg.norm(fwd)
    left = left / np.linalg.norm(left)
    if not roads or all(r["middle"].shape[0] == 0 for r in roads):
        return np.zeros((n, n), float)
    mids = np.concatenate([r["middle"][:, :2] for r in roads])
    hws = np.concatenate([r["half_width"] for r in roads])
    return _rasterize_centerline(mids, hws, pos, n, range_m, fwd, left)


def _resample_polyline(pts, granularity):
    """Densely resample a 2D polyline (``pts``: (N, 2)) by arc length.

    Returns ``(points, s)``: (granularity+1, 2) points evenly spaced along the
    polyline, and their (granularity+1,) arc-length positions."""
    pts = np.asarray(pts, float)
    seg = np.diff(pts, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    total = float(seglen.sum())
    if total < 1e-9:
        return np.tile(pts[0], (granularity + 1, 1)), np.zeros(granularity + 1)
    cum = np.concatenate([np.array([0.0]), np.cumsum(seglen)])
    s = np.linspace(0.0, total, granularity + 1)
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    local = np.clip((s - cum[idx]) / np.maximum(seglen[idx], 1e-9), 0.0, 1.0)
    return pts[idx] + local[:, None] * seg[idx], s


def _edge_half_width(reading, granularity):
    """The mean centerline-to-edge distance of the reading's left/right edge
    cubics (the segment ahead of the vehicle), or NaN if the edges are not
    usable (not sampled yet, or the car is off the navigraph)."""
    def curve2d(uA, uB, uC, uD, vA, vB, vC, vD, x0, y0):
        p = np.linspace(0.0, 1.0, granularity + 1)
        p2 = p * p
        p3 = p2 * p
        u = uA + p * uB + p2 * uC + p3 * uD
        v = vA + p * vB + p2 * vC + p3 * vD
        return np.stack([u + x0, v + y0], axis=1)

    r = reading
    le = curve2d(r["uAofLeftRE"], r["uBofLeftRE"], r["uCofLeftRE"], r["uDofLeftRE"],
                 r["vAofLeftRE"], r["vBofLeftRE"], r["vCofLeftRE"], r["vDofLeftRE"],
                 r["xStartL"], r["yStartL"])
    re = curve2d(r["uAofRightRE"], r["uBofRightRE"], r["uCofRightRE"], r["uDofRightRE"],
                 r["vAofRightRE"], r["vBofRightRE"], r["vCofRightRE"], r["vDofRightRE"],
                 r["xStartR"], r["yStartR"])
    if not (np.isfinite(le).all() and np.isfinite(re).all()):
        return float("nan")
    return float(0.5 * np.mean(np.linalg.norm(le - re, axis=1)))


def roadsensor_polylines(reading, granularity=200):
    """Discretize a RoadsSensor reading into world polylines for the road
    ribbon.

    The reading (``beamngpy.sensors.RoadsSensor.poll``) carries the four
    navigraph nodes bracketing the vehicle (``xP0onCL..zP3onCL``; P0 is the
    node nearest the car, P3 the farthest ahead - the sensor sets trailing
    nodes to NaN when fewer than four exist) plus parametric cubics for the
    left/right road edges. The centerline is the straight polyline through the
    nodes (the true navigraph geometry - unlike the single-segment centerline
    cubic it also covers the segment the vehicle is currently on, which is
    where the car sits), and the left/right edges are that polyline offset by
    the local half-width (the mean centerline-to-edge distance of the edge
    cubics). This is the navigraph road the vehicle is on - unlike the
    DecalRoad network it covers tunnels. Returns ``(centerline, left_edge,
    right_edge)``, each a ``(granularity+1, 3)`` array; three empty ``(0, 3)``
    arrays when the reading has no valid geometry (the sensor has not sampled
    yet, or the car is off the navigraph).
    """
    r = reading
    nodes = np.array([
        [r["xP0onCL"], r["yP0onCL"], r["zP0onCL"]],
        [r["xP1onCL"], r["yP1onCL"], r["zP1onCL"]],
        [r["xP2onCL"], r["yP2onCL"], r["zP2onCL"]],
        [r["xP3onCL"], r["yP3onCL"], r["zP3onCL"]],
    ], float)
    # the sensor sets trailing nodes to NaN when fewer than four exist: keep
    # the longest leading run of finite nodes
    keep = 0
    for finite in np.isfinite(nodes).all(axis=1):
        if not finite:
            break
        keep += 1
    if keep < 2:
        empty = np.empty((0, 3), float)
        return empty, empty, empty
    nodes = nodes[:keep]

    half_width = _edge_half_width(r, granularity)
    if not np.isfinite(half_width) or half_width <= 0:
        empty = np.empty((0, 3), float)
        return empty, empty, empty

    center, s = _resample_polyline(nodes[:, :2], granularity)
    node_cum = np.concatenate([np.array([0.0]), np.cumsum(
        np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1))])
    z = np.interp(s, node_cum, nodes[:, 2])

    # local unit direction and its left normal (left of travel)
    d = np.gradient(center, axis=0)
    dlen = np.linalg.norm(d, axis=1, keepdims=True)
    dlen[dlen < 1e-9] = 1.0
    d = d / dlen
    leftn = np.stack([-d[:, 1], d[:, 0]], axis=1)

    left = center + leftn * half_width
    right = center - leftn * half_width
    return (np.column_stack([center, z]), np.column_stack([left, z]),
            np.column_stack([right, z]))


def roadsensor_to_bev(reading, pos, n=BEV_N, range_m=LIDAR_MAX_DIST,
                      fwd=None, left=None, granularity=200):
    """Rasterize a RoadsSensor reading's road ribbon onto an (n, n) grid
    centered on the car.

    Same grid convention as ``roads_to_bev`` (row 0 = forward, col 0 = the
    car's left, defaulting to world X/Y). A cell is drivable (1.0) if it is
    within the local half-width of the road centerline
    (``roadsensor_polylines``), else 0.0. The source is the navigraph (via the
    RoadsSensor), so tunnels - absent from the DecalRoad network - are
    covered.
    """
    pos = np.asarray(pos, float)
    fwd = _WORLD_FWD if fwd is None else np.asarray(fwd, float)
    left = _WORLD_LEFT if left is None else np.asarray(left, float)
    fwd = fwd / np.linalg.norm(fwd)
    left = left / np.linalg.norm(left)

    centerline, left_edge, right_edge = roadsensor_polylines(reading, granularity)
    if centerline.shape[0] == 0:
        return np.zeros((n, n), float)
    mids = centerline[:, :2]
    hws = 0.5 * np.linalg.norm(left_edge[:, :2] - right_edge[:, :2], axis=1)
    return _rasterize_centerline(mids, hws, pos, n, range_m, fwd, left)


def _segment_steps(a, b, spacing, max_seglen=None):
    """The parameters (0..1) at which every segment ``a[i] -> b[i]`` is sampled,
    about ``spacing`` metres of arc apart.

    Every segment is sampled at the densest rate needed (the ``max_k`` of the
    longest input segment), so shorter segments are over-sampled (harmless - the
    rasterizer is accurate to the sampling spacing, well below the cell size) and
    no per-segment Python loop is needed.

    ``max_seglen`` (metres) is the longest segment's length; None (the default)
    computes it from the inputs. The per-step callers pass None: the global
    network max would set the sampling density from the longest road in the whole
    map (a 460 m highway) and over-sample the short nearby segments 10x+ (3690
    samples where 360 suffice), and the one sync is far cheaper than that
    over-sampling."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape[0] == 0:
        return np.empty(0, float)
    if max_seglen is None:
        max_seglen = float(np.linalg.norm(b - a, axis=1).max())
    return np.linspace(0.0, 1.0, max(2, int(np.ceil(max_seglen / spacing)) + 1))


def _lerp_segments(a, b, t):
    """The value each per-segment array takes at the parameters ``t``: ``a[i]``
    at one end of segment ``i``, ``b[i]`` at the other, varied linearly along it.
    ``a`` and ``b`` are (N, ...) and the result is (N, len(t), ...)."""
    return a[:, None, :] + t[None, :, None] * (b[:, None, :] - a[:, None, :])


def _sample_segments(a, b, ha, hb, spacing, max_seglen=None):
    """Sample each segment (``a[i]`` -> ``b[i]``, half-width ``ha[i]`` ->
    ``hb[i]``) into a dense centerline + local half-width, ~``spacing`` arc
    length between points (the half-width varies linearly along the segment).

    Returns ``(mids (N, 2), hws (N,))`` over all segments."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ha = np.asarray(ha, float)
    hb = np.asarray(hb, float)
    if a.shape[0] == 0:
        return np.empty((0, 2), float), np.empty(0, float)
    t = _segment_steps(a, b, spacing, max_seglen)
    mids = _lerp_segments(a[:, :2], b[:, :2], t).reshape(-1, 2)
    hws = _lerp_segments(ha[:, None], hb[:, None], t).reshape(-1)
    return mids, hws

def _point_seg_dist_2d(p, a, b):
    """The distance from point ``p`` (2-D) to each segment ``a[i] -> b[i]``
    (``a`` and ``b`` are (N, 2) arrays): the shortest point-to-segment
    distance (clamped to the segment, not the infinite line through it). Runs
    vectorized over ``a`` and ``b``."""
    p = np.asarray(p, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ab = b - a                                              # (N, 2)
    l2 = (ab * ab).sum(axis=1)                              # (N,)
    t = np.clip(((p[None, :] - a) * ab).sum(axis=1)
                    / np.maximum(l2, 1e-12), 0.0, 1.0)  # (N,)
    closest = a + t[:, None] * ab                           # (N, 2)
    return np.hypot(*(p[None, :] - closest).T)          # (N,)


def _line_angle(a, b):
    """The angle (deg) between two lines, 0 when they point the same way and
    90 when they cross, whichever way each of them is turned."""
    ang = abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0],
                                      a[0] * b[0] + a[1] * b[1])))
    return 180.0 - ang if ang > 90.0 else ang


def _segments_cross(a, b, c, d, z_tol):
    """True when the segment ``a``->``b`` meets ``c``->``d`` strictly inside both,
    at heights within ``z_tol`` of each other there.

    A meeting at an end of either segment is a shared node or a touching corner,
    not two surfaces crossing, so only interior crossings count."""
    d1x, d1y = b[0] - a[0], b[1] - a[1]
    d2x, d2y = d[0] - c[0], d[1] - c[1]
    den = d1x * d2y - d1y * d2x
    if abs(den) < 1e-12:
        return False
    ex, ey = c[0] - a[0], c[1] - a[1]
    t = (ex * d2y - ey * d2x) / den
    u = (ex * d1y - ey * d1x) / den
    if not 0.15 < t < 0.85 or not 0.15 < u < 0.85:
        return False
    z1 = a[2] + t * (b[2] - a[2])
    z2 = c[2] + u * (d[2] - c[2])
    return abs(z1 - z2) <= z_tol


def _flat_normals(a, b):
    """The flat (unbanked) surface normal per segment: the cross product of
    the segment direction and the horizontal left (unit, since both are unit
    and perpendicular). It follows the longitudinal slope but not the lateral
    bank - the fallback when the navigraph carries no node normals. Runs on
    the active backend (the inputs are converted)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ab = b - a
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    ab_dir = ab / np.sqrt(l2)[:, None]
    d2 = ab[:, :2] / np.maximum(np.hypot(ab[:, 0], ab[:, 1]), 1e-9)[:, None]
    leftn3d = np.stack([-d2[:, 1], d2[:, 0],
                        np.zeros(a.shape[0], dtype=ab.dtype)], axis=1)
    return np.cross(ab_dir, leftn3d)


class Navigraph:
    """A cached, vectorized view of the full navigraph road network.

    Fetched once from the game (a single ``GetRoadGraph`` tcom round trip,
    ~0.3 s on west_coast_usa) and reused across steps; per-step ``to_bev`` is
    a vectorized proximity filter + rasterization with no game round trip.
    Unlike the per-vehicle RoadsSensor it covers the whole network - the road
    behind the car, intersecting roads, and tunnels - so the road BEV is
    complete, not just the segment ahead.
    """

    def __init__(self, data):
        self._build(data)

    @classmethod
    def from_beamng(cls, bng):
        """Fetch the full navigraph from a running game (one tcom round trip).

        The scenario must be loaded (the navigraph is built when the level
        loads). ``bng`` is a connected ``beamngpy.BeamNGpy``."""
        from beamngpy.connection.comm_base import CommBase
        data = CommBase._send_recv(bng.connection, "GetRoadGraph")["data"]
        return cls(data)

    def _build(self, data):
        graph = data["graph"]
        coords = data["coords"]
        widths = data["widths"]
        node_normals = data.get("normals") or {}

        def _pt(p, node):
            if p is not None:
                return (p["x"], p["y"], p["z"])
            c = coords[node]
            return (c[0], c[1], c[2])

        def _nrm(node):
            n = node_normals.get(node)
            if n is None:
                return None
            n = np.asarray(n, float)
            nrm = float(np.linalg.norm(n))
            if nrm < 1e-9:
                return None
            return (float(n[0] / nrm), float(n[1] / nrm), float(n[2] / nrm))

        # the graph's nodes in a stable order: the routing graph below is built
        # over them, and each road segment keeps the indices of the two nodes it
        # joins, so a pin dropped on it can be ranked by its road distance
        node_names = sorted(coords)
        node_index = {n: i for i, n in enumerate(node_names)}

        # the graph is directed (each undirected edge appears twice, once per
        # direction); dedupe on eId (falling back to the node pair)
        seen = set()
        a_list, b_list, ha_list, hb_list, n_list = [], [], [], [], []
        na_list, nb_list = [], []
        for a, nbrs in graph.items():
            for b, e in nbrs.items():
                key = e.get("eId")
                if key is None:
                    key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                in_node = e.get("inNode", a)
                out_node = e.get("outNode", b)
                a_list.append(_pt(e.get("inPos"), in_node))
                b_list.append(_pt(e.get("outPos"), out_node))
                ha_list.append(e.get("inRadius", widths.get(in_node, 0.0)))
                hb_list.append(e.get("outRadius", widths.get(out_node, 0.0)))
                n_list.append((_nrm(in_node), _nrm(out_node)))
                na_list.append(node_index.get(in_node, -1))
                nb_list.append(node_index.get(out_node, -1))
        self.a = np.array(a_list, float)
        self.b = np.array(b_list, float)
        self.hw_a = np.array(ha_list, float)
        self.hw_b = np.array(hb_list, float)
        self.max_hw = float(max(self.hw_a.max(), self.hw_b.max())) \
            if self.a.shape[0] else 0.0
        # the road surface normal per segment: the navigraph carries a
        # per-node surface normal (data["normals"]), which captures the
        # lateral bank the flat ribbon cannot; the segment normal is the
        # average of its endpoint node normals (re-normalised), the flat
        # normal when either node lacks one
        self.normal = (self._segment_normals(self.a, self.b, n_list)
                       if self.a.shape[0] else np.empty((0, 3), float))
        # the two graph nodes each road segment joins, as indices into
        # _route_coords (-1 when the edge names a node the coords table lacks)
        self.seg_nodes = (np.array(list(zip(na_list, nb_list)), np.int64)
                         if self.a.shape[0] else np.empty((0, 2), np.int64))
        # the routing graph: a CSR adjacency over the graph's nodes, with the
        # per-edge fields graphpath.getPath uses for its costs (len, oneWay,
        # inNode). It is what road_distances walks to rank the candidate route
        # pins by road distance; the routes themselves come from the game
        # (plan_route_game)
        self._route_nodes = node_names
        self._route_coords = np.array(
            [coords[n] for n in node_names], float)
        counts = np.array(
            [len(graph.get(n, ())) for n in node_names], np.int64)
        indptr = np.concatenate(
            ([0], np.cumsum(counts))).astype(np.int64)
        ecount = int(indptr[-1])
        indices = np.empty(ecount, np.int64)
        edge_len = np.empty(ecount, float)
        edge_oneway = np.empty(ecount, bool)
        edge_innode = np.empty(ecount, np.int64)
        cursor = indptr[:-1].copy()
        for n in node_names:
            i = node_index[n]
            for j, e in graph.get(n, {}).items():
                k = int(cursor[i])
                cursor[i] = k + 1
                indices[k] = node_index[j]
                edge_len[k] = float(e.get("len", 0.0))
                edge_oneway[k] = bool(e.get("oneWay"))
                edge_innode[k] = node_index.get(e.get("inNode", n), i)
        self._route_csr_indptr = indptr
        self._route_csr_indices = indices
        self._route_edge_len = edge_len
        self._route_edge_oneway = edge_oneway
        self._route_edge_innode = edge_innode
        # the python-list form of the CSR, built lazily by _dijkstra (list
        # indexing in the per-edge hot path beats numpy scalar indexing)
        self._route_lists = None
        # the edges that cross another road with no node at the crossing, built
        # once by _crossing_edges when a walk first asks for it
        self._cross_cache = None
        # whether each graph edge is a drivable road, remembered once tested: a
        # walk looks at the same junction over and over as it backtracks, and the
        # spawn pins are tested against the same edges
        self._link_cache = {}

    @staticmethod
    def _segment_normals(a, b, node_normals):
        """The per-segment road surface normal: the average of the two
        endpoint node normals, re-normalised; the flat (unbanked) normal
        (see _flat_normals) when either node lacks one. The per-node math is
        plain numpy (the normals are small python tuples from the game), so
        so no per-segment round trip."""
        flat = _flat_normals(a, b)
        out = np.empty_like(flat)
        for i, (na, nb) in enumerate(node_normals):
            if na is None or nb is None:
                out[i] = flat[i]
                continue
            n = np.asarray(na, float) + np.asarray(nb, float)
            nrm = float(np.linalg.norm(n))
            out[i] = n / nrm if nrm > 1e-9 else flat[i]
        return out

    @property
    def num_segments(self):
        """The number of undirected road segments in the network."""
        return int(self.a.shape[0])

    def world_span(self):
        """The world-coordinate span of the road network as per-axis
        (min, max) tuples, parsed once from the segment endpoints and
        cached: the min/max of all endpoints, extended by the network's max
        half-width so the whole road surface (not just the centerlines)
        lies inside the span. None when the network is empty."""
        span = getattr(self, "_world_span", None)
        if span is None:
            if self.a.shape[0] == 0:
                return None
            a, b, _, _ = self._arrays()
            lo = np.minimum(a, b).min(axis=0) - self.max_hw
            hi = np.maximum(a, b).max(axis=0) + self.max_hw
            span = (lo, hi)
            self._world_span = span
        return span

    def normalize_world(self, vec, center=True):
        """Normalize a world vector (x, y, z) to [-1, 1] per axis using the
        cached world span (world_span): with center (the default, a
        position) the network's center maps to 0 - (vec - center) /
        half-span; without (a displacement, e.g. a delta between two
        positions) the scale only - vec / half-span. Clipped to [-1, 1]
        (a position off the network, or a displacement longer than the
        half-span, clamps to the edge). [NaN, NaN, NaN] when the network is
        empty (no span)."""
        span = self.world_span()
        if span is None:
            return [float("nan")] * 3
        lo, hi = span
        vec = np.asarray(vec, float)
        half = np.maximum((hi - lo) / 2.0, 1e-9)
        if center:
            vec = vec - (lo + hi) / 2.0
        return np.clip(vec / half, -1.0, 1.0).tolist()

    def _arrays(self):
        """The segment endpoint/half-width arrays on the active backend (the
        network may hold numpy data, e.g. when built outside :meth:`__init__`)."""
        return (np.asarray(self.a, float), np.asarray(self.b, float),
                np.asarray(self.hw_a, float), np.asarray(self.hw_b, float))

    def nearby(self, pos, limit_m=LIDAR_MAX_DIST, z_tol=ROAD_BEV_Z_TOL):
        """A boolean mask of the segments whose point nearest the car is within
        ``limit_m + max_hw`` (horizontal X/Y) of ``pos`` and within ``z_tol`` of
        its height - the same filter ``to_bev`` uses. The height is evaluated at
        the near point (not the endpoints or midpoint), so a sloped road that
        passes through the car's height is kept everywhere along it: sampling
        the z at the endpoints/midpoint opens dead zones on a long grade, where
        all the samples sit above or below the car even though the road under it
        is at the car's height. The height filter keeps other levels of the
        network (overpasses, roads under bridges) out of the BEV."""
        pos = np.asarray(pos, float)
        if self.a.shape[0] == 0:
            return np.zeros(0, bool)
        a, b, _, _ = self._arrays()
        # the point of each segment nearest the car (horizontally): the clamped
        # parameter t of the closest point, then the 3-D point at that t
        ab = b - a
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((pos[None, :2] - a[:, :2]) * ab[:, :2]).sum(axis=1)
                    / l2, 0.0, 1.0)
        near_pt = a + t[:, None] * ab                 # (N, 3)
        lim = limit_m + self.max_hw
        near = ((near_pt[:, 0] - pos[0]) ** 2
                + (near_pt[:, 1] - pos[1]) ** 2) <= lim * lim
        zok = np.abs(near_pt[:, 2] - pos[2]) <= z_tol
        return near & zok

    def to_bev(self, pos, n=BEV_N, range_m=LIDAR_MAX_DIST, fwd=None, left=None,
               z_tol=ROAD_BEV_Z_TOL, merge_margin=0.0, sel=None, node_tol=0.5):
        """Rasterize the navigraph segments near the car onto an (n, n) grid.

        Same grid convention as ``roads_to_bev`` (row 0 = forward, col 0 = the
        car's left). The nearby segments (see :meth:`nearby` - within the
        horizontal limit *and* ``z_tol`` of the car's height, so overpasses
        and roads under bridges are excluded) are rasterized exactly: a cell
        is drivable when its center lies inside one of the nearby ribbons -
        between the segment's ends along its axis and no further from that axis
        than the local half-width (see :meth:`road_surface_grid`).

        Segments jointed at a node are mitred along their axes first (see
        :meth:`_joint_extensions`), so the wedge their square caps leave at an
        angled joint is painted and a road reads as one surface through the
        joint rather than as separate ribbons with gaps at the nodes.

        ``merge_margin`` (metres) grows each surface's half-width before
        rasterizing, so surfaces less than ``2 * merge_margin`` apart merge
        into one (the lane dividers fill in); 0.0 (the default) rasterizes the
        unmerged surfaces.

        ``sel`` is a precomputed nearby-segment mask (see :meth:`nearby`, the
        same ``range_m`` / ``z_tol`` as here): the per-step callers share one
        mask across their queries instead of recomputing it. Returns a float
        (n, n) grid, 1.0 for a drivable cell and 0.0 for a cell that is not
        road; the boolean form is :meth:`road_surface_grid`."""
        return self.road_surface_grid(pos, fwd, left, n, range_m, z_tol,
                                     node_tol, merge_margin, sel).astype(float)

    def road_surface_grid(self, pos, fwd=None, left=None, n=BEV_N,
                         range_m=LIDAR_MAX_DIST, z_tol=ROAD_BEV_Z_TOL,
                         node_tol=0.5, merge_margin=0.0, sel=None):
        """The road surface near ``pos``, rasterized onto the BEV grid.

        The same nearby segments as :meth:`to_bev`, mitred at their joints (see
        :meth:`_joint_extensions`): a cell is road when its center lies inside
        one of the nearby ribbons - between the segment's ends along its axis
        and no further from that axis than the local half-width. Returns an
        (n, n) boolean array in the BEV's (row, col) convention (row 0 =
        forward, col 0 = the car's left), all False when no segment is nearby.

        ``cell = 2 * range_m / n`` metres is the resolution the raster is built
        at, and :meth:`surface_outlines` draws these ribbons. Each ribbon is
        tested only against the cells its bounding box covers, so the cost
        follows the road area rather than the number of cells times the number
        of ribbons."""
        pos = np.asarray(pos, float)
        fwd = _WORLD_FWD if fwd is None else np.asarray(fwd, float)
        left = _WORLD_LEFT if left is None else np.asarray(left, float)
        fwd = fwd / np.linalg.norm(fwd)
        left = left / np.linalg.norm(left)
        if sel is None:
            sel = self.nearby(pos, range_m, z_tol)
        a, b, ha, hb = self._surface_ribbons(sel, node_tol, merge_margin)
        if a.shape[0] == 0:
            return np.zeros((n, n), bool)
        cell = 2.0 * range_m / n
        fwd2, left2 = fwd[:2], left[:2]
        det = fwd2[0] * left2[1] - fwd2[1] * left2[0]
        if abs(det) < 1e-12:
            return np.zeros((n, n), bool)   # the car's axes project to a line
        # the forward and left projection of every cell center
        axis = range_m - cell * (np.arange(n) + 0.5)
        grid = np.zeros((n, n), bool)
        for i in range(a.shape[0]):
            ax, ay = a[i]
            bx, by = b[i]
            dx, dy = bx - ax, by - ay
            length = max(float(np.hypot(dx, dy)), 1e-9)
            ux, uy = dx / length, dy / length            # the ribbon's axis
            nx, ny = -uy, ux                            # ... and its left normal
            hia, hib = ha[i], hb[i]
            px0, py0 = pos[0], pos[1]
            # the ribbon's four corners, projected onto the grid axes: the
            # half-width at each end, so the box really contains a tapered ribbon
            corners = ((ax + nx * hia, ay + ny * hia),
                       (ax - nx * hia, ay - ny * hia),
                       (bx + nx * hib, by + ny * hib),
                       (bx - nx * hib, by - ny * hib))
            fa = [((cx - px0) * fwd2[0] + (cy - py0) * fwd2[1])
                  for cx, cy in corners]
            fb = [((cx - px0) * left2[0] + (cy - py0) * left2[1])
                  for cx, cy in corners]
            rows = np.floor((range_m - np.array(fa)) / cell)
            cols = np.floor((range_m - np.array(fb)) / cell)
            r0, r1 = max(int(rows.min()), 0), min(int(rows.max()) + 1, n)
            c0, c1 = max(int(cols.min()), 0), min(int(cols.max()) + 1, n)
            if r0 >= r1 or c0 >= c1:
                continue
            # the cell center is the point whose forward/left projections are
            # (fa, fb): the two grid axes are the car's axes flattened onto the
            # ground, so on a pitched car that point is not fa * fwd + fb * left
            fa_c = axis[r0:r1][:, None]
            fb_c = axis[c0:c1][None, :]
            rx = pos[0] + (left2[1] * fa_c - fwd2[1] * fb_c) / det - ax
            ry = pos[1] + (fwd2[0] * fb_c - left2[0] * fa_c) / det - ay
            t = (rx * ux + ry * uy) / length
            off = np.abs(rx * nx + ry * ny)
            grid[r0:r1, c0:c1] |= ((t >= 0.0) & (t <= 1.0)
                                   & (off <= hia + (hib - hia) * t))
        return grid

    def _surface_ribbons(self, sel, node_tol, merge_margin):
        """The nearby segments as ribbons, mitred at their joints.

        Returns ``(a, b, ha, hb)`` - the 2-D endpoints and half-widths of every
        ribbon in the ``sel`` mask - with each end that touches another
        segment's end pushed along its own axis by the amount
        :meth:`_joint_extensions` computes, so the wedge an angled joint leaves
        between the two square caps is covered. ``merge_margin`` (m) is added
        to every half-width first. Empty arrays when no segment is nearby."""
        if sel is None or not sel.any():
            return (np.zeros((0, 2), float), np.zeros((0, 2), float),
                    np.zeros(0, float), np.zeros(0, float))
        idx = np.flatnonzero(sel)
        a, b, ha, hb = self._arrays()
        a = np.asarray(a[idx], float)[:, :2]
        b = np.asarray(b[idx], float)[:, :2]
        ha = np.asarray(ha[idx], float) + merge_margin
        hb = np.asarray(hb[idx], float) + merge_margin
        ext_a, ext_b = self._joint_extensions(a, b, ha, hb, node_tol)
        ab = b - a
        length = np.maximum(np.linalg.norm(ab, axis=1), 1e-9)
        along = ab / length[:, None]
        taper = (hb - ha) / length                    # half-width per metre
        return (a - ext_a[:, None] * along, b + ext_b[:, None] * along,
                ha - ext_a * taper, hb + ext_b * taper)



    def to_bev_height(self, pos, n=BEV_N, range_m=LIDAR_MAX_DIST, fwd=None,
                      left=None, span_m=20.0, z_tol=None):
        """The road network as a 0-255 BEV channel that also encodes the
        height of each road segment, on the same grid as :meth:`to_bev`
        (row 0 = forward, col 0 = the car's left).

        A cell is filled when it is drivable (within the local half-width of
        a nearby segment, the same rasterization as :meth:`to_bev`). Its
        value is the height of the nearest painting sample, encoded relative
        to the car: the road under the car (at the car's height) is the
        middle of the range, and ``-span_m`` / ``+span_m`` metres (default
        20) are 0 / 255, i.e. ``(dz / span_m + 1) * 127.5`` clamped to
        [0, 255] (``dz`` the sample's height minus the car's). Non-drivable
        cells are 0.0. The result is a float (n, n) grid in [0, 255] (cast
        to uint8 for an observation channel).

        ``z_tol`` (metres) is the vertical tolerance of the segment filter;
        None (the default) uses ``span_m``: a segment further away than the
        encoding span would clamp to 0/255 anyway, so it is dropped.
        """
        pos = np.asarray(pos, float)
        fwd = _WORLD_FWD if fwd is None else np.asarray(fwd, float)
        left = _WORLD_LEFT if left is None else np.asarray(left, float)
        fwd = fwd / np.linalg.norm(fwd)
        left = left / np.linalg.norm(left)
        if z_tol is None:
            z_tol = span_m
        sel = self.nearby(pos, range_m, z_tol)
        if not sel.any():
            return np.zeros((n, n), float)
        spacing = range_m / n   # ~one cell between samples
        a, b, ha, hb = self._arrays()
        aa, bb = a[sel], b[sel]
        # the same dense centerline as to_bev, plus each sample's height
        # (linear along the segment)
        t = _segment_steps(aa, bb, spacing)
        mids = _lerp_segments(aa[:, :2], bb[:, :2], t).reshape(-1, 2)
        hws = _lerp_segments(ha[sel][:, None], hb[sel][:, None], t).reshape(-1)
        zs = _lerp_segments(aa[:, 2:3], bb[:, 2:3], t).reshape(-1)
        cell = 2.0 * range_m / n
        # sample centers in grid units (col 0 = far left, row 0 = forward)
        d = mids - pos[:2]
        col0 = (range_m - d @ left[:2]) / cell - 0.5
        row0 = (range_m - d @ fwd[:2]) / cell - 0.5
        R = np.ceil(hws / cell).astype(np.int64)
        keep = ((row0 + R >= 0) & (row0 - R < n)
                & (col0 + R >= 0) & (col0 - R < n))
        if not keep.any():
            return np.zeros((n, n), float)
        row0, col0, hws, zs = row0[keep], col0[keep], hws[keep], zs[keep]
        # one (n, n, N) pass: the gap of every cell to every sample's disk;
        # a cell is drivable when the min gap is <= 0, and its height is the
        # nearest painting sample's (the argmin of the gap)
        rows, cols = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        dr = rows.astype(float)[:, :, None] - row0[None, None, :]
        dc = cols.astype(float)[:, :, None] - col0[None, None, :]
        gap = ((dr * dr + dc * dc) * (cell * cell)
               - (hws * hws)[None, None, :])
        ok = gap.min(axis=2) <= 0.0
        dz = zs[gap.argmin(axis=2)] - pos[2]
        val = np.clip((dz / span_m + 1.0) * 127.5, 0.0, 255.0)
        return np.where(ok, val, 0.0)

    def road_surface_mask(self, pc, pos, tol=ROAD_SURFACE_TOL, sel=None):
        """A boolean mask of the points of ``pc`` (N, 3, world coords) that are
        within ``tol`` of the road surface (the nearby segments' ribbons) - the
        LiDAR returns to drop from the point cloud so the BEV reads the road as
        empty (road level) and only the obstacles (returns above the road) as
        returns.

        The distance from a point to a segment's ribbon: the point is projected
        onto the segment's centerline (the clamped parameter t), and the
        distance is the gap along the road surface normal when the point is
        within the local half-width (directly above/below the road), else the
        3-D distance to the nearest edge (the point is off the road). The gap
        is measured along the surface normal (the surface "up"), not world Z:
        the car and its roof LiDAR are inclined relative to the road (the
        suspension, acceleration, braking and drifting tilt the car, and the
        road itself is sloped or banked), so the car's Z axis is aligned to the
        road's for the measurement. The ribbon is banked: the surface normal is
        the navigraph's per-segment normal (the average of its endpoint node
        normals - it captures the lateral bank on curves), and the lateral
        direction is the in-surface direction perpendicular to the segment
        (the flat unbanked ribbon when the navigraph lacks node normals). The
        mask is True for the points whose minimum distance over the nearby
        segments (see :meth:`nearby`) is <= ``tol``. All-False when the point
        cloud is empty or no segment is nearby.

        ``sel`` is a precomputed nearby-segment mask (see :meth:`nearby`, the
        same LIDAR_MAX_DIST / ROAD_BEV_Z_TOL filter as here): the per-step
        callers share one mask across their queries instead of recomputing
        it."""
        pc = np.ascontiguousarray(np.asarray(pc, dtype=np.float32))
        pos = np.asarray(pos, float)
        n = pc.shape[0]
        if n == 0 or self.a.shape[0] == 0:
            return np.zeros(n, bool)
        if sel is None:
            sel = self.nearby(pos, LIDAR_MAX_DIST, ROAD_BEV_Z_TOL)
        if not sel.any():
            return np.zeros(n, bool)
        # vectorized (N, M) pass
        a, b, ha, hb = (x[sel].astype(np.float32) for x in self._arrays())
        normal = np.asarray(self.normal[sel], np.float32)       # (M, 3)
        ab = b - a                                                    # (M, 3)
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)                 # (M,)
        # the surface "up": the road surface normal (the navigraph's, banked;
        # the flat cross-product normal when the navigraph lacks it). The car
        # and its roof LiDAR are inclined relative to the road (suspension,
        # acceleration, braking, drifting, and the road's own slope/bank), so
        # the gap is measured along this normal, not world Z: the car's Z
        # axis is aligned to the road's for the measurement.
        ab_dir = ab / np.sqrt(l2)[:, None]                            # (M, 3)
        # the in-surface lateral direction: perpendicular to the segment
        # direction and to the surface normal
        lat = np.cross(ab_dir, normal)
        lat = lat / np.maximum(np.linalg.norm(lat, axis=1)[:, None], 1e-9)
        # per-segment dot products: every per-(point, segment) quantity is the
        # point's dot product with a per-segment vector minus one of these, so
        # the (N, M) pass is (N, K) @ (K, M) matmuls that touch only (N, M)
        # arrays (the explicit-broadcast form materialises (N, M, 3) temps)
        a_ab = (a * ab).sum(axis=1)                                   # (M,)
        a_lat = (a * lat).sum(axis=1)                                 # (M,)
        ab_lat = (ab * lat).sum(axis=1)                               # (M,)
        a_normal = (a * normal).sum(axis=1)                           # (M,)
        ab_normal = (ab * normal).sum(axis=1)                         # (M,)
        t = np.clip((pc @ ab.T - a_ab[None, :]) / l2[None, :],
                    0.0, 1.0)                                         # (N, M)
        d_lat = (pc @ lat.T - a_lat[None, :]
                 - t * ab_lat[None, :])                               # (N, M)
        d_perp = np.abs(pc @ normal.T - a_normal[None, :]
                        - t * ab_normal[None, :])                     # (N, M)
        hw = ha[None, :] + t * (hb[None, :] - ha[None, :])            # (N, M)
        # distance to the ribbon: the lateral excess is 0 inside the
        # half-width, so hypot(max(|d_lat|-hw, 0), d_perp) covers both the
        # on-ribbon case (d_perp) and the off-ribbon edge case in one form -
        # no where(), which would evaluate both branches for every pair
        dist = np.hypot(np.maximum(np.abs(d_lat) - hw, 0.0), d_perp)  # (N, M)
        return dist.min(axis=1) <= tol

    def is_on_road(self, pos, tol=ON_ROAD_TOL, sel=None):
        """Whether ``pos`` is on the road (a plain bool): True when the car is
        on a street - the horizontal distance from ``pos`` to the nearest
        nearby segment's centerline minus that segment's local half-width is
        <= ``tol`` (i.e. within ``tol`` of the road surface).

        The tolerance is needed because the navigraph represents the road as
        individual lanes whose road surface is continuous: a car on the
        surface at a lane divider (between two lane ribbons) or straddling the
        road edge (the state pos is the car's center, ~half a car width from
        the wheels) is still on-road. The height filter (see :meth:`nearby`)
        keeps other levels of the network out: a car under an overpass is on
        its own road, not on the overpass.

        False when the network is empty or no segment is nearby (off-road).
        Pure in-memory computation (the navigraph is cached), one small sync.
        ``sel`` is a precomputed nearby-segment mask (see :meth:`nearby`, the
        same LIDAR_MAX_DIST / ROAD_BEV_Z_TOL filter as here): the per-step
        callers share one mask across their queries instead of recomputing
        it.
        The reward's off-road penalty uses it (see rig.on_road); it is not an
        observation channel.
        """
        pos = np.asarray(pos, float)
        if self.a.shape[0] == 0:
            return False
        if sel is None:
            sel = self.nearby(pos, LIDAR_MAX_DIST, ROAD_BEV_Z_TOL)
        if not sel.any():
            return False
        a, b, ha, hb = self._arrays()
        a, b, ha, hb = a[sel], b[sel], ha[sel], hb[sel]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((pos[None, :2] - a[:, :2]) * ab[:, :2]).sum(axis=1)
                    / l2, 0.0, 1.0)                                   # (M,)
        closest = a[:, :2] + t[:, None] * ab[:, :2]                   # (M, 2)
        d = np.hypot(pos[0] - closest[:, 0], pos[1] - closest[:, 1])  # (M,)
        hw = ha + t * (hb - ha)                                       # (M,)
        return bool((d - hw).min() <= tol)

    def _seg_grid(self, cell=20.0):
        """{cell row, cell col: [segment indices]} - every segment filed into
        each ``cell`` metre cell its bounding box touches, built once and
        cached.

        The half-width lookups along a route only need the handful of segments
        around a point, and this is how they find them without scanning the
        whole network for every metre of every route."""
        grid = getattr(self, "_seg_grid_cache", None)
        if grid is None:
            grid = {}
            for i in range(self.a.shape[0]):
                ax, ay = self.a[i][0], self.a[i][1]
                bx, by = self.b[i][0], self.b[i][1]
                for row in range(int(math.floor(min(ay, by) / cell)),
                                 int(math.floor(max(ay, by) / cell)) + 1):
                    for col in range(int(math.floor(min(ax, bx) / cell)),
                                     int(math.floor(max(ax, bx) / cell)) + 1):
                        grid.setdefault((row, col), []).append(i)
            self._seg_grid_cache = grid
        return grid

    def road_half_width_at(self, pos, cell=20.0, rings=2):
        """The half-width (m) of the road at a world position: the local
        half-width (interpolated between its endpoints) of the nearest
        segment, measured as the smallest gap between the position and a
        segment's ribbon. NaN when nothing is within ``rings`` cells of it.

        Only the segments in the ``rings`` cell ring around the position are
        tested (see :meth:`_seg_grid`), so this is cheap enough to run for
        every metre of a route when the route is planned."""
        pos = np.asarray(pos, float)
        grid = self._seg_grid(cell)
        row = int(math.floor(pos[1] / cell))
        col = int(math.floor(pos[0] / cell))
        found = []
        for ring in range(rings + 1):
            for dr in range(-ring, ring + 1):
                for dc in range(-ring, ring + 1):
                    if ring and abs(dr) != ring and abs(dc) != ring:
                        continue   # already looked at in an inner ring
                    found.extend(grid.get((row + dr, col + dc), ()))
            if found:
                break
        if not found:
            return float("nan")
        idx = np.asarray(found, np.int64)
        a, b, ha, hb = self._arrays()
        a, b, ha, hb = a[idx], b[idx], ha[idx], hb[idx]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((pos[None, :2] - a[:, :2]) * ab[:, :2]).sum(axis=1)
                    / l2, 0.0, 1.0)
        closest = a[:, :2] + t[:, None] * ab[:, :2]
        gap = np.hypot(pos[0] - closest[:, 0], pos[1] - closest[:, 1]) - \
            (ha + t * (hb - ha))
        i = int(np.argmin(gap))
        return float(ha[i] + t[i] * (hb[i] - ha[i]))

    def road_normal_at(self, pos, tol=ON_ROAD_TOL, sel=None):
        """The road surface normal at ``pos`` (the nearest on-road segment's
        normal, the same segment :meth:`is_on_road` tests), or None when the
        car is off-road (no segment within ``tol``) or the network is empty.

        The normal is the navigraph's per-segment surface normal (the average
        of the endpoint node normals, which captures the lateral bank on
        curves; the flat cross-product normal when the navigraph lacks node
        normals). It is the BEV's up axis when on-road (see
        rig.VehicleRig._bev_up), so the BEV's z-axis follows the road's slope
        and bank (a sloped road reads flat) while staying independent of the
        car's body roll (the road is fixed, unlike the car's up).

        ``sel`` is a precomputed nearby-segment mask (see :meth:`nearby`, the
        same LIDAR_MAX_DIST / ROAD_BEV_Z_TOL filter as here): the per-step
        callers share one mask across their queries instead of recomputing
        it."""
        pos = np.asarray(pos, float)
        if self.a.shape[0] == 0:
            return None
        if sel is None:
            sel = self.nearby(pos, LIDAR_MAX_DIST, ROAD_BEV_Z_TOL)
        if not sel.any():
            return None
        a, b, ha, hb = self._arrays()
        a, b, ha, hb = a[sel], b[sel], ha[sel], hb[sel]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((pos[None, :2] - a[:, :2]) * ab[:, :2]).sum(axis=1)
                    / l2, 0.0, 1.0)
        closest = a[:, :2] + t[:, None] * ab[:, :2]
        d = np.hypot(pos[0] - closest[:, 0], pos[1] - closest[:, 1])
        hw = ha + t * (hb - ha)
        gap = d - hw
        i = int(np.argmin(gap))
        if gap[i] > tol:
            return None
        return np.asarray(self.normal[sel][i], float)

    def surface_height_at(self, pos, up, tol=ON_ROAD_TOL, sel=None):
        """The signed height (m, measured along ``up``) of the road surface
        directly under ``pos``, or None when the car is off the network.

        ``up`` is the BEV's z axis (the road normal when on-road), so this is
        the street level the BEV's height range starts from: the surface at the
        car, not the average of every road return in range - on a grade those
        are metres above or below the surface the car sits on, and averaging
        them shifts the whole height scale.

        ``sel`` is a precomputed nearby-segment mask (see :meth:`nearby`).
        """
        pos = np.asarray(pos, float)
        up = np.asarray(up, float)
        if self.a.shape[0] == 0:
            return None
        if sel is None:
            sel = self.nearby(pos, LIDAR_MAX_DIST, ROAD_BEV_Z_TOL)
        if not sel.any():
            return None
        a, b, ha, hb = self._arrays()
        a, b, ha, hb = a[sel], b[sel], ha[sel], hb[sel]
        normal = np.asarray(self.normal[sel], float)
        ab = b - a
        l2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((pos[None, :2] - a[:, :2]) * ab[:, :2]).sum(axis=1)
                    / l2, 0.0, 1.0)                                   # (M,)
        closest = a[:, :2] + t[:, None] * ab[:, :2]                   # (M, 2)
        d = np.hypot(pos[0] - closest[:, 0], pos[1] - closest[:, 1])  # (M,)
        hw = ha + t * (hb - ha)                                       # (M,)
        gap = d - hw
        i = int(np.argmin(gap))
        if gap[i] > tol:
            return None
        n = normal[i]
        along_up = float(up @ n)
        if abs(along_up) < 1e-6:
            return None   # the surface is edge-on to the BEV up axis
        point = a[i] + t[i] * ab[i]
        return float(((point - pos) @ n) / along_up)

    def surface_outlines(self, pos, fwd, left, n=BEV_N, range_m=LIDAR_MAX_DIST,
                         z_tol=ROAD_BEV_Z_TOL, node_tol=0.5):
        """The edge outlines of the road surface that ``to_bev`` rasterizes
        for ``pos`` (the same nearby segments), in grid (row, col) units:
        row 0 = forward, col 0 = left, continuous cell coordinates with the
        car at (n/2, n/2) - the same axes and grid as ``to_bev``.

        Returns one ``(outline, active)`` tuple per segment edge (the left
        edge, then the right edge, per segment). ``outline`` is a (K, 2) float
        array clipped to the [0, n] grid (a road leaving the BEV range is
        drawn along the panel edge); ``active`` is True when the edge belongs
        to the road surface the car is closest to (see
        :meth:`_closest_surface_mask`) and False for the other nearby
        surfaces. Segments jointed at a node are mitred along their axes (see
        :meth:`_joint_extensions`), so the drawn outline is continuous through
        a joint. Empty when no segment is nearby (nothing alters the BEV)."""
        pos_c = np.asarray(pos, float)
        fwd_c = (np.asarray(fwd, float) if fwd is not None
                 else np.ones(3))
        left_c = (np.asarray(left, float) if left is not None
                  else np.array([0.0, 1.0, 0.0]))
        fwd_c = fwd_c / np.linalg.norm(fwd_c)
        left_c = left_c / np.linalg.norm(left_c)
        sel = self.nearby(pos, range_m, z_tol)
        if not sel.any():
            return []
        idx = np.flatnonzero(sel)
        active = self._closest_surface_mask(pos, idx, node_tol)
        idx_c = idx
        active_c = active
        cell = 2.0 * range_m / n
        spacing = range_m / n   # ~one cell between samples, as in to_bev
        a_all, b_all, ha_all, hb_all = (x for x in self._arrays())
        ext_a, ext_b = self._joint_extensions(a_all[idx][:, :2], b_all[idx][:, :2],
                                             np.asarray(ha_all[idx], float),
                                             np.asarray(hb_all[idx], float),
                                             node_tol)
        outlines = []
        for j, i in enumerate(idx_c):
            i = int(i)
            a, b = a_all[i], b_all[i]
            d = b - a
            seglen = float(np.linalg.norm(d))
            if seglen < 1e-9:
                continue
            span = seglen + ext_a[j] + ext_b[j]
            k = max(2, int(np.ceil(span / spacing)) + 1)
            t = np.linspace(-ext_a[j] / seglen, 1.0 + ext_b[j] / seglen, k)
            mids = a[:2] + t[:, None] * (b[:2] - a[:2])
            hw = ha_all[i] + t * (hb_all[i] - ha_all[i])
            d2 = d[:2] / seglen
            leftn = np.array([-float(d2[1]), float(d2[0])])
            for edge in (mids + leftn * hw[:, None], mids - leftn * hw[:, None]):
                dp = edge - pos_c[:2]
                row = (range_m - dp @ fwd_c[:2]) / cell
                col = (range_m - dp @ left_c[:2]) / cell
                outlines.append((np.stack([row, col], axis=1).clip(0.0, float(n)),
                                 bool(active_c[j])))
        return outlines

    @staticmethod
    def _joint_extensions(aa, bb, ha, hb, node_tol):
        """How far each ribbon ``(aa, bb, ha, hb)`` reaches past each of its
        ends where it is jointed to another ribbon at the same node.

        Two ribbons that meet at a navigraph node are capped square to their
        own axes, so where they meet at an angle the union misses a thin wedge
        at the joint: a beam running along the road then stops at the end of
        the first ribbon instead of continuing into the next. Extending a
        ribbon past a jointed end by the neighbour's half-width times the sine
        of the joint angle covers that wedge - the missed area is bounded by
        the two caps and the two lateral edges, and every point of it is at
        most that far past one of the caps along its ribbon's axis. A node whose
        two ends are not exactly at the same point leaves a strip between the
        caps the mitring alone does not reach, so an end also reaches as far as
        the other end of the joint lies along its axis. Ends that touch no
        other end (a dead end) get no extension.

        Returns ``(ext_a, ext_b)`` in metres, one per ribbon.
        """
        n = len(aa)
        axis = bb - aa
        length = np.maximum(np.linalg.norm(axis, axis=1), 1e-9)
        along = axis / length[:, None]
        ends = np.stack((aa, bb), axis=1)      # ends[s, 0] = a end, ends[s, 1] = b end
        hws = np.stack((ha, hb), axis=1)
        ext = np.zeros((n, 2), float)
        flat = ends.reshape(-1, 2)
        d2 = ((flat[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2)
        for i, j in zip(*np.nonzero(np.triu(d2 <= node_tol * node_tol, 1))):
            si, ei = divmod(i, 2)
            sj, ej = divmod(j, 2)
            # the two ends of a joint need not land on the same point, and the
            # strip between their caps is covered by neither ribbon, so each
            # one reaches toward the other end along its own axis
            for s, e, (os, oe) in ((si, ei, (sj, ej)), (sj, ej, (si, ei))):
                outward = along[s] if e else -along[s]
                ext[s, e] = max(ext[s, e],
                                float((ends[os, oe] - ends[s, e]) @ outward))
            sine = abs(float(along[si, 0] * along[sj, 1]
                             - along[si, 1] * along[sj, 0]))
            if sine > 1e-12:
                ext[si, ei] = max(ext[si, ei], hws[sj, ej] * sine)
                ext[sj, ej] = max(ext[sj, ej], hws[si, ei] * sine)
        # a tapering ribbon pinches to zero width the further past its end one
        # goes, so keep the extension inside the ribbon
        pinch = np.maximum(np.abs(ha - hb), 1e-9)
        ext[:, 0] = np.minimum(ext[:, 0], ha * length / pinch)
        ext[:, 1] = np.minimum(ext[:, 1], hb * length / pinch)
        return ext[:, 0], ext[:, 1]




    def _surface_components(self, idx, node_tol=0.5):
        """Group the segments in ``idx`` into road surfaces: two segments are on
        the same surface when they share an endpoint (within ``node_tol`` - a
        navigraph node) and membership is transitive, so a road is a chain of
        segments through its nodes. Returns a label per entry of ``idx`` (idx[k]
        carries component comp[k]): one label per road, and separate labels for
        a parallel street or a road that crosses without sharing a node."""
        n = len(idx)
        if n == 0:
            return np.zeros(0, int)
        # the union-find is a Python loop with per-step scalar syncs, which is
        # far faster on the CPU: move the (small) segment endpoints to numpy
        a, b, _, _ = self._arrays()
        a2 = a[idx][:, :2]
        b2 = b[idx][:, :2]
        # the segment endpoints, a/b interleaved (ends2[2s] = seg s start,
        # ends2[2s + 1] = seg s end)
        ends2 = np.stack((a2, b2), axis=1).reshape(-1, 2)  # (2n, 2)
        parent = np.arange(2 * n)

        def find(x):
            x = int(x)
            while int(parent[x]) != x:
                parent[x] = int(parent[int(parent[x])])
                x = int(parent[x])
            return x

        # merge endpoints that are the same navigraph node (within node_tol)
        d2 = ((ends2[:, None, :] - ends2[None, :, :]) ** 2).sum(axis=2)
        nz = np.nonzero(np.triu(d2 <= node_tol * node_tol, 1))
        for i, j in zip(nz[0].tolist(), nz[1].tolist()):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
        # a segment joins its two endpoints into one surface
        for s in range(n):
            ra, rb = find(2 * s), find(2 * s + 1)
            if ra != rb:
                parent[ra] = rb
        return np.array([find(2 * s) for s in range(n)])

    def _closest_surface_mask(self, pos, idx, node_tol=0.5):
        """A boolean mask (one per segment in ``idx``) that is True for the
        segments of the road surface the car (``pos``) is closest to.

        The nearby segments are grouped into road surfaces (see
        :meth:`_surface_components`). The closest surface is the one with the
        segment nearest the car (the min point-to-segment distance). On a
        single road every segment is on the closest surface (all True); with
        several nearby roads (a parallel road, an intersection) only the road
        the car is on is True."""
        comp = self._surface_components(idx, node_tol)
        if comp.size == 0:
            return np.zeros(0, bool)
        a, b, _, _ = self._arrays()
        dists = _point_seg_dist_2d(np.asarray(pos, float)[:2],
                                   a[idx][:, :2], b[idx][:, :2])
        return comp == comp[int(np.argmin(dists))]


    def _nearest_node(self, pos):
        """The index of the graph node nearest world position ``pos`` (3D
        distance, so a car on an overpass snaps to the overpass, not the
        road below)."""
        pos = np.asarray(pos, float)
        d2 = ((self._route_coords - pos) ** 2).sum(axis=1)
        return int(np.argmin(d2))

    def nearest_segment(self, pos):
        """The index of the road section nearest world position ``pos`` (3D
        distance, so a position under an overpass belongs to the overpass, not
        the road below it), or -1 when the network has no sections."""
        pos = np.asarray(pos, float)
        if self.a.shape[0] == 0:
            return -1
        ab = self.b - self.a
        ap = pos - self.a
        denom = np.maximum((ab * ab).sum(axis=1), 1e-9)
        t = np.clip((ap * ab).sum(axis=1) / denom, 0.0, 1.0)
        d2 = ((ap - t[:, None] * ab) ** 2).sum(axis=1)
        return int(np.argmin(d2))

    def on_segment(self, pos, seg, tol=ON_ROAD_TOL):
        """Whether world position ``pos`` sits on road section ``seg``: within
        ``tol`` metres outside the ribbon running between that section's
        endpoints. Unlike :meth:`is_on_road`, which asks whether a point is on
        *any* road, this asks whether it is still on one particular section -
        used to tell how far a walked route runs along the section its spawn pin
        sits on before reaching the next one (see
        envs.beamng_tech.BeamNGTechEnv._plan_walk_route)."""
        if seg < 0 or self.a.shape[0] == 0:
            return False
        pos = np.asarray(pos, float)
        a, b = self.a[seg], self.b[seg]
        ab = b - a
        l2 = float((ab * ab).sum())
        if l2 < 1e-12:
            return float(np.linalg.norm(pos - a)) <= tol
        t = np.clip(float(np.dot(pos - a, ab)) / l2, 0.0, 1.0)
        d = float(np.linalg.norm(pos - (a + t * ab)))
        hw = float(self.hw_a[seg] + t * (self.hw_b[seg] - self.hw_a[seg]))
        return d - hw <= tol

    def _routing_lists(self):
        """The routing graph as python lists - adjacency offsets, neighbour node
        indices, per-edge lengths, one-way flags and in-nodes - built once from
        the CSR arrays and cached, since list indexing in the per-edge hot path
        beats numpy scalar indexing (see :meth:`road_distances` and
        :meth:`walk_route`)."""
        if self._route_lists is None:
            self._route_lists = (
                self._route_csr_indptr.tolist(),
                self._route_csr_indices.tolist(),
                self._route_edge_len.tolist(),
                self._route_edge_oneway.tolist(),
                self._route_edge_innode.tolist())
        return self._route_lists

    @staticmethod
    def _road_dir_at(coords, indptr, indices, node, back):
        """The direction of the road running through ``node``, from its arms (the
        one back to ``back`` excluded): the bisector of the two arms most in line
        with each other. None where the node is a junction - there the walk has a
        choice of roads, so it is not mid-road on one - and None where the node has
        only one arm left, since the edge being looked at is then that road
        continuing rather than a link laid between two roads.
        """
        arms = []
        for k in range(indptr[node], indptr[node + 1]):
            w = int(indices[k])
            if (min(node, w), max(node, w)) == back:
                continue
            dx = float(coords[w][0] - coords[node][0])
            dy = float(coords[w][1] - coords[node][1])
            ln = math.hypot(dx, dy)
            if ln > 1e-6:
                arms.append((dx / ln, dy / ln))
        if len(arms) < 2:
            return None
        best = None
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                off = _line_angle(arms[i], arms[j])
                if best is None or off < best[0]:
                    best = (off, arms[i], arms[j])
        if best[0] > ROUTE_WALK_JUNCTION_DEG:
            return None
        ax, ay = best[1]
        bx, by = best[2]
        sx, sy = ax - bx, ay - by
        ln = math.hypot(sx, sy)
        return (ax, ay) if ln < 1e-9 else (sx / ln, sy / ln)

    def _is_unreachable_link(self, coords, indptr, indices, node, v, edge):
        """True when the graph edge between ``node`` and ``v`` is not a road the
        car can drive on.

        The answer is remembered per edge (``_link_cache``): a walk tests the same
        junction over and over as it backtracks.

        The navigraph joins roads that lie near each other whether or not anything
        drivable connects them: the two carriageways of a divided road, a street and
        the one beside it, a link drawn clean over a road it never meets. A walk
        that takes one leaves the road it was on for one it cannot reach and the
        episode is unsolvable from there. Two shapes of edge are dropped:

        * a rung between two roads running side by side - the edge meets both ends
          mid-road rather than at a junction, the roads there point the same way,
          the edge runs across the gap instead of along either road, and the roads
          are further apart than a lane (see :meth:`_road_dir_at`);
        * an edge that crosses another road at the same height where the graph has
          no node, so the two surfaces never meet (see :meth:`_crossing_edges`).

        An edge in line with the road at either of its ends is that road continuing,
        so it is kept however the other end looks."""
        cache = getattr(self, "_link_cache", None)
        if cache is None:
            cache = self._link_cache = {}
        if edge in cache:
            return cache[edge]
        dx = float(coords[v][0] - coords[node][0])
        dy = float(coords[v][1] - coords[node][1])
        ln = math.hypot(dx, dy)
        if ln <= 1e-6:
            cache[edge] = False
            return False
        link = (dx / ln, dy / ln)
        # an arm in line with the edge at either end is that road continuing, so the
        # edge is a road rather than a link laid between two roads
        for end, other in ((node, v), (v, node)):
            for k in range(indptr[end], indptr[end + 1]):
                w = int(indices[k])
                if w == other:
                    continue
                ex = float(coords[w][0] - coords[end][0])
                ey = float(coords[w][1] - coords[end][1])
                el = math.hypot(ex, ey)
                if el > 1e-6 and _line_angle(link, (ex / el, ey / el)) \
                        < ROUTE_WALK_ACROSS_DEG:
                    cache[edge] = False
                    return False
        here = self._road_dir_at(coords, indptr, indices, node, edge)
        there = self._road_dir_at(coords, indptr, indices, v, edge)
        if here is not None and there is not None \
                and _line_angle(here, there) <= ROUTE_WALK_PARALLEL_DEG:
            # the average keeps the test the same whichever end the walk is
            # standing at; a rung meets its roads at any angle short of running
            # along one of them, square on included
            off = (_line_angle(here, link) + _line_angle(there, link)) / 2.0
            if off >= ROUTE_WALK_ACROSS_DEG:
                if (min(abs(dx * here[1] - dy * here[0]),
                        abs(dx * there[1] - dy * there[0]))
                        >= ROUTE_WALK_PARALLEL_GAP_M):
                    cache[edge] = True
                    return True
        if edge in self._crossing_edges(coords):
            cache[edge] = True
            return True
        cache[edge] = False
        return False

    def _node_cells(self, cell=50.0):
        """The graph nodes bucketed by the grid square they sit in, so the node a
        pin stands on is a lookup in the squares around it rather than a scan of
        the whole network."""
        cells = getattr(self, "_node_cell_grid", None)
        if cells is None:
            cells = {}
            for i, c in enumerate(self._route_coords):
                cells.setdefault((int(float(c[0]) // cell),
                                  int(float(c[1]) // cell)), []).append(i)
            self._node_cell_grid = cells
        return cells

    def _node_near(self, pos, cell=50.0):
        """The index of the graph node nearest the world position ``pos``, or -1
        when there is no node at all.

        A pin dropped on a road segment sits between that segment's two endpoint
        nodes, so the squares around it normally hold one; the search widens when
        the pin lies on a segment too long for a node to be near it."""
        coords = self._route_coords
        if coords.shape[0] == 0:
            return -1
        cells = self._node_cells(cell)
        gx = int(float(pos[0]) // cell)
        gy = int(float(pos[1]) // cell)
        px, py = float(pos[0]), float(pos[1])
        best, best_d = -1, float("inf")
        radius = 1
        while best < 0 and radius <= 12:
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for i in cells.get((gx + dx, gy + dy), ()):
                        d = (float(coords[i][0]) - px) ** 2 \
                            + (float(coords[i][1]) - py) ** 2
                        if d < best_d:
                            best_d, best = d, i
            radius += 1
        return best

    def _road_reachable_from(self, node, limit):
        """The metres of road a walk starting at graph node ``node`` could ever
        cover: the road it can reach along the links it is allowed to take, with a
        one-way road only walkable the way it points.

        The search stops as soon as ``limit`` metres have been found, so this is a
        cheap test of whether a spawn has enough road around it rather than a full
        sweep of the network. Reachable road is not the same as walkable road: a
        walk never takes an edge twice, so this is the most any walk from ``node``
        could cover."""
        coords = self._route_coords
        indptr, indices = self._route_csr_indptr, self._route_csr_indices
        oneway, innode = self._route_edge_oneway, self._route_edge_innode
        walked = set()
        stack = [node]
        metres = 0.0
        while stack and metres < limit:
            u = stack.pop()
            for k in range(indptr[u], indptr[u + 1]):
                v = int(indices[k])
                if oneway[k] and int(innode[k]) != u:
                    continue
                edge = (u, v) if u < v else (v, u)
                if edge in walked:
                    continue
                walked.add(edge)
                if self._is_unreachable_link(coords, indptr, indices, u, v, edge):
                    continue
                metres += math.hypot(coords[v][0] - coords[u][0],
                                     coords[v][1] - coords[u][1])
                stack.append(v)
        return metres

    def walkable_pin_indices(self, min_metres=ROUTE_WALK_MIN_ACCEPT_M):
        """The indices into :meth:`route_pins` a walked route can start from.

        A pin is dropped when the road it sits on holds too little road the walk is
        allowed to take: a street the graph only joins to the network by a rung
        between two carriageways (see :meth:`_is_unreachable_link`), or a stretch
        the one-way roads only lead into and never out of. Starting there leaves the
        episode a route a few tens of metres long, so the spawn is drawn from these
        pins instead. Cached per ``min_metres``; empty when nothing qualifies, in
        which case the caller uses every pin."""
        cache = getattr(self, "_walkable_pin_indices", None)
        if cache is None:
            cache = self._walkable_pin_indices = {}
        if min_metres in cache:
            return cache[min_metres]
        coords, indptr, indices = (self._route_coords, self._route_csr_indptr,
                                   self._route_csr_indices)
        pins = self.route_pins()
        keep = []
        for i, pos in enumerate(pins):
            node = self._node_near(pos)
            if node < 0:
                continue
            # a pin dropped in the middle of a link the walk would never take has
            # no road under it; one at either end of that link sits on a real road
            seg = int(self._pin_seg[i])
            other = self._node_near(self.b[seg])
            if other >= 0 and other != node and self._is_unreachable_link(
                    coords, indptr, indices, node, other,
                    (min(node, other), max(node, other))):
                near = min(math.hypot(pos[0] - self.a[seg][0],
                                      pos[1] - self.a[seg][1]),
                           math.hypot(pos[0] - self.b[seg][0],
                                      pos[1] - self.b[seg][1]))
                if near > 0.5:
                    continue
            if self._road_reachable_from(node, min_metres) < min_metres:
                continue
            keep.append(i)
        cache[min_metres] = np.array(keep, np.int64)
        return cache[min_metres]

    def _crossing_edges(self, coords):
        """The graph edges that cross another road with no graph node at the
        crossing, cached as a set of ``(lo, hi)`` node pairs.

        Roads that meet do so at a node, so an edge passing over another at the same
        height with nothing where they cross is the graph joining two roads the car
        cannot get between. One road going over another is a real road, so a
        crossing only counts when the two segments are within
        ``ROUTE_WALK_CROSSING_Z_M`` of each other there. Edges are bucketed by the
        grid cells their bounding box covers and only pairs sharing a cell are
        tested, so this is a one-off pass over the network rather than a per-edge
        scan."""
        cache = getattr(self, "_cross_cache", None)
        if cache is not None:
            return cache
        indptr, indices = self._route_csr_indptr, self._route_csr_indices
        cell = ROUTE_WALK_CROSSING_NODE_M * 20.0
        grid = {}
        edges = []
        for n in range(len(indptr) - 1):
            for k in range(indptr[n], indptr[n + 1]):
                v = int(indices[k])
                if v <= n:
                    continue
                x1, y1 = float(coords[n][0]), float(coords[n][1])
                x2, y2 = float(coords[v][0]), float(coords[v][1])
                edges.append((n, v, x1, y1, x2, y2,
                              float(coords[n][2]), float(coords[v][2])))
                i = len(edges) - 1
                for gx in range(int(min(x1, x2) // cell),
                                int(max(x1, x2) // cell) + 1):
                    for gy in range(int(min(y1, y2) // cell),
                                    int(max(y1, y2) // cell) + 1):
                        grid.setdefault((gx, gy), []).append(i)
        found = set()
        for i, (n, v, x1, y1, x2, y2, z1, z2) in enumerate(edges):
            d1x, d1y = x2 - x1, y2 - y1
            gx0 = int(min(x1, x2) // cell)
            gx1 = int(max(x1, x2) // cell)
            gy0 = int(min(y1, y2) // cell)
            gy1 = int(max(y1, y2) // cell)
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for j in grid.get((gx, gy), ()):
                        if j <= i:
                            continue
                        n2, v2, x1_, y1_, x2_, y2_, z1_, z2_ = edges[j]
                        if n2 == n or n2 == v or v2 == n or v2 == v:
                            continue
                        d2x, d2y = x2_ - x1_, y2_ - y1_
                        den = d1x * d2y - d1y * d2x
                        if abs(den) < 1e-12:
                            continue
                        ex, ey = x1_ - x1, y1_ - y1
                        t = (ex * d2y - ey * d2x) / den
                        u = (ex * d1y - ey * d1x) / den
                        # a crossing at an end of either segment is a shared node
                        # or a touching corner, not two roads that never meet
                        if not (0.15 < t < 0.85 and 0.15 < u < 0.85):
                            continue
                        px, py = x1 + t * d1x, y1 + t * d1y
                        if abs((z1 + t * (z2 - z1)) - (z1_ + u * (z2_ - z1_))) \
                                > ROUTE_WALK_CROSSING_Z_M:
                            continue
                        near = ((coords[:, 0] - px) ** 2
                                + (coords[:, 1] - py) ** 2).min()
                        if math.sqrt(near) > ROUTE_WALK_CROSSING_NODE_M:
                            found.add((n, v))
                            found.add((n2, v2))
        self._cross_cache = found
        return found

    def _crosses_walked(self, segs, grid, cell, node, v):
        """True when the edge ``node`` -> ``v`` runs over a stretch of road the
        walk has already walked.

        The walk never steps onto the same section twice, but its route can still
        cross itself: a section leaving the junction it stands on may meet one it
        walked a while back. A route drawn that way has the car drive a line that
        doubles over ground it has been over, so the walk does not take it.
        """
        coords = self._route_coords
        a = (float(coords[node][0]), float(coords[node][1]),
             float(coords[node][2]))
        b = (float(coords[v][0]), float(coords[v][1]), float(coords[v][2]))
        for gx in range(int(min(a[0], b[0]) // cell),
                        int(max(a[0], b[0]) // cell) + 1):
            for gy in range(int(min(a[1], b[1]) // cell),
                            int(max(a[1], b[1]) // cell) + 1):
                for i in grid.get((gx, gy), ()):
                    if _segments_cross(segs[i][0], segs[i][1], a, b,
                                       ROUTE_WALK_CROSSING_Z_M):
                        return True
        return False

    def _walk_choices(self, node, heading, indptr, indices, oneway, innode,
                      used, straight_deg, max_turn_deg, rng, in_len=0.0,
                      segs=None, grid=None, cell=60.0):
        """The roads open to a walk standing at ``node``, best first.

        A walk that came in on ``heading`` (a (x, y) vector, or None for the
        walk's first step) takes a left or a right turn at the junction: an edge
        whose heading is at least ``straight_deg`` away from the one it came in
        on (and no sharper than ``max_turn_deg``, which would be a U-turn back
        along the road just walked). When a junction has no turn left, the walk
        carries straight on along the road it is on rather than stopping, so a
        road built from many short sections end to end is still walked whole.
        A turn needs room to be made: an arc turning ``ang`` degrees at radius r
        runs r * ang metres of road, so a junction whose sections are shorter than
        that at ``ROUTE_WALK_MIN_TURN_RADIUS_M`` is a corner cut into too little
        space, and is not an option either. Edges already walked, edges that point
        the wrong way along
        a one-way road, and edges that only link two roads running side by side or
        cross a road where no node joins the two (see :meth:`_is_unreachable_link`)
        are not options at all. A road the walk can go on along from the junction it
        reaches comes before one that ends there, so the walk does not walk into a
        dead end it has to stop at; within each group the order is random.
        """
        coords = self._route_coords
        turns, straights, dead_ends = [], [], []
        for k in range(indptr[node], indptr[node + 1]):
            v = int(indices[k])
            edge = (min(node, v), max(node, v))
            if edge in used:
                continue
            # a one-way edge can only be walked the way it points
            if oneway[k] and innode[k] == v:
                continue
            dx = float(coords[v][0] - coords[node][0])
            dy = float(coords[v][1] - coords[node][1])
            if math.hypot(dx, dy) < 1e-6:
                continue
            # the graph also links roads that are not joined, which are no roads
            if self._is_unreachable_link(coords, indptr, indices, node, v, edge):
                continue
            # a section running over one the walk already walked would fold the
            # route back over ground the car has been over
            if segs and self._crosses_walked(segs, grid, cell, node, v):
                continue
            if heading is None:
                ang = 0.0
            else:
                hx, hy = heading
                ang = abs(math.degrees(
                    math.atan2(hx * dy - hy * dx, hx * dx + hy * dy)))
                # a turn this sharp is a U-turn onto the road just walked,
                # which is neither a left nor a right turn
                if ang > max_turn_deg:
                    continue
                # a turn is only drivable if the road on either side of the
                # junction is long enough to carry it: an arc turning ang degrees
                # at radius r runs r * ang metres of road, so a section shorter
                # than that is a corner cut into too little space for the car
                turn_room = ROUTE_WALK_MIN_TURN_RADIUS_M * math.radians(ang)
                if heading is not None and ang > 0.1 \
                        and min(in_len, math.hypot(dx, dy)) < turn_room:
                    continue
            # how many roads the walk could go on along from ``v``, the one it
            # arrived on excluded: none means the road ends there
            exits = 0
            for kk in range(indptr[v], indptr[v + 1]):
                w = int(indices[kk])
                other = (min(v, w), max(v, w))
                if other in used or other == edge:
                    continue
                if oneway[kk] and innode[kk] == w:
                    continue
                if self._is_unreachable_link(coords, indptr, indices, v, w, other):
                    continue
                exits += 1
            if exits == 0:
                dead_ends.append((ang, v, edge))
            elif heading is None or ang >= straight_deg:
                turns.append((ang, v, edge))
            else:
                straights.append((ang, v, edge))
        for group in (turns, straights, dead_ends):
            rng.shuffle(group)
        return turns + straights + dead_ends

    def walk_route(self, start, length=ROUTE_WALK_LENGTH, rng=None,
                   sections=ROUTE_WALK_MAX_SECTIONS,
                   straight_deg=ROUTE_WALK_STRAIGHT_DEG,
                   max_turn_deg=ROUTE_WALK_MAX_TURN_DEG):
        """Walk connected road sections from world position ``start`` (snapped to
        the node nearest it), turning left or right at every junction, until
        ``length`` metres of road have been walked.

        Unlike every other route here, this one is built in memory from the
        navigraph graph instead of planned by the game. At the junction the walk
        stands on, every edge not walked yet (and not pointing the wrong way along
        a one-way road) whose heading is at least ``straight_deg`` away from the
        heading the walk came in on, and no sharper than ``max_turn_deg``, is a
        left or a right turn, and the walk takes one of them. A junction with no
        turn left is not a stop: the walk carries straight on along the road it is
        on, so a road made of many short sections end to end is walked whole. When
        that road ends too, the walk steps back to the last junction with a road
        still open and continues from there, so it fills in around itself rather
        than giving up early. Edges that only link two roads running side by side
        or cross a road the graph never joins (see :meth:`_is_unreachable_link`) are
        never walked, since the car cannot get from one road to the other, and
        neither is one that crosses a section the walk has already walked, or a
        turn with too little road on either side of the junction to make it. It never
        walks the same road twice, and it stops once ``sections`` sections have been
        walked. A walk that still runs out of road is retried from the same start
        with a fresh random order (``ROUTE_WALK_ATTEMPTS`` times), the longest being
        the one returned.

        Returns ``(path, arc)``: ``path`` is the ordered world positions walked
        through (``start`` first, then one per junction), and ``arc[i]`` the metres
        of road walked to reach ``path[i]`` - the arc lengths at which the sections
        of a walked route end."""
        coords = self._route_coords
        start = tuple(float(c) for c in start)
        if coords.shape[0] < 2:
            return [start], [0.0]
        indptr, indices, _lens, oneway, innode = self._routing_lists()
        rng = np.random.default_rng() if rng is None else rng
        start_node = self._nearest_node(start)
        section_limit = max(1, int(sections))
        # how many junctions one walk may visit while looking for a long enough
        # route, so a network with no route of the wanted length is given up on
        # rather than searched exhaustively
        try_limit = 8 * section_limit
        best = None
        for _ in range(ROUTE_WALK_ATTEMPTS):
            path, arc = [start], [0.0]
            used = set()
            # the sections walked, and the grid cells their bounding boxes fall
            # in, so a new one is only tested for crossing the ones near it
            segs = []
            cells = {}
            cell = ROUTE_WALK_CROSSING_NODE_M * 20.0
            # one level per stretch of road the walk is on: the junction it
            # stands on, the heading it came in on, and the roads still open
            # there, best first
            levels = [[start_node, None,
                       self._walk_choices(start_node, None, indptr, indices,
                                         oneway, innode, used, straight_deg,
                                         max_turn_deg, rng, 0.0, segs, cells,
                                         cell)]]
            walked = []
            total = 0.0
            tries = 0
            longest = None  # the walk's furthest point, before any backtracking
            while (total < length and len(path) - 1 < section_limit
                   and tries < try_limit):
                level = levels[-1]
                if not level[2]:
                    # this junction has no road left to walk: step back one
                    # section and continue from the junction behind it
                    if len(levels) == 1:
                        break
                    levels.pop()
                    back = walked.pop()
                    used.remove(back)
                    p0, p1 = segs.pop()
                    for gx in range(int(min(p0[0], p1[0]) // cell),
                                    int(max(p0[0], p1[0]) // cell) + 1):
                        for gy in range(int(min(p0[1], p1[1]) // cell),
                                        int(max(p0[1], p1[1]) // cell) + 1):
                            cells[(gx, gy)].pop()
                    path.pop()
                    arc.pop()
                    total = arc[-1]
                    continue
                tries += 1
                # the choices are ordered best first, so the walk takes the front
                # one: a turn, then the road straight on, then a dead end
                _ang, v, edge = level[2].pop(0)
                used.add(edge)
                walked.append(edge)
                nxt = (float(coords[v][0]), float(coords[v][1]), float(coords[v][2]))
                prev = path[-1]
                total += math.dist(prev, nxt)
                path.append(nxt)
                arc.append(total)
                segs.append((prev, nxt))
                idx = len(segs) - 1
                for gx in range(int(min(prev[0], nxt[0]) // cell),
                                int(max(prev[0], nxt[0]) // cell) + 1):
                    for gy in range(int(min(prev[1], nxt[1]) // cell),
                                    int(max(prev[1], nxt[1]) // cell) + 1):
                        cells.setdefault((gx, gy), []).append(idx)
                if longest is None or total > longest[1][-1]:
                    longest = (list(path), list(arc))
                heading = (float(coords[v][0] - coords[level[0]][0]),
                           float(coords[v][1] - coords[level[0]][1]))
                levels.append([v, heading,
                               self._walk_choices(v, heading, indptr, indices,
                                                  oneway, innode, used,
                                                  straight_deg, max_turn_deg, rng,
                                                  math.hypot(*heading), segs, cells,
                                                  cell)])
            if longest is not None and (best is None
                                        or longest[1][-1] > best[1][-1]):
                best = longest
            if longest is not None and longest[1][-1] >= length:
                break
        if best is None:
            return [start], [0.0]
        return best

    def road_distances(self, start, dir_mult=1.0):
        """The shortest road distance (metres) from world position ``start``
        to every graph node, as a (n,) float array (inf where unreachable): a
        full Dijkstra on the CSR routing graph, with the game's one-way direction
        penalty (``dir_mult``) on the per-edge cost. ``start`` is snapped to its
        nearest node. Only used to rank the candidate route pins by how far away
        they are on the network, so the env plans toward a far pin (a short route
        is unlikely); the route itself is always planned by the game (see
        :func:`plan_route_game`), apart from a walked route (see
        :meth:`walk_route`)."""
        if self._route_coords.shape[0] == 0:
            return np.empty(0, float)
        indptr, indices, lens, oneway, innode = self._routing_lists()
        n = len(indptr) - 1
        s = self._nearest_node(start)
        mult = float(dir_mult) if dir_mult else 1.0
        dist = [float("inf")] * (n + 1)
        dist[s] = 0.0
        heap = [(0.0, s)]
        while heap:
            c, u = heapq.heappop(heap)
            if c > dist[u]:
                continue
            for k in range(indptr[u], indptr[u + 1]):
                v = indices[k]
                coeff = mult if (oneway[k] and innode[k] == v) else 1.0
                nc = c + lens[k] * coeff
                if nc < dist[v]:
                    dist[v] = nc
                    heapq.heappush(heap, (nc, v))
        return np.asarray(dist, float)

    def route_pins(self):
        """The positions a route pin can be dropped on: every road segment
        longer than PIN_MIN_SEGMENT, sampled every PIN_SPACING metres along its
        centerline (both ends included). Built once and cached as an (P, 3)
        array of world positions; alongside it each pin keeps the segment it
        sits on (``_pin_seg``), its metres along that segment (``_pin_off``),
        the segment's length (``_pin_len``) and its direction (``_pin_dir``),
        which is the heading a car dropped there faces.
        """
        pins = getattr(self, "_pins", None)
        if pins is not None:
            return pins
        if self.a.shape[0] == 0:
            self._pins = np.empty((0, 3), float)
            self._pin_seg = np.empty(0, np.int64)
            self._pin_off = np.empty(0, float)
            self._pin_len = np.empty(0, float)
            self._pin_dir = np.empty((0, 3), float)
            return self._pins
        seg_len = np.linalg.norm(self.b - self.a, axis=1)
        seg = np.nonzero(seg_len >= PIN_MIN_SEGMENT)[0]
        counts = (seg_len[seg] // PIN_SPACING).astype(np.int64) + 1
        total = int(counts.sum())
        if total == 0:
            self._pins = np.empty((0, 3), float)
            self._pin_seg = np.empty(0, np.int64)
            self._pin_off = np.empty(0, float)
            self._pin_len = np.empty(0, float)
            self._pin_dir = np.empty((0, 3), float)
            return self._pins
        seg = np.repeat(seg, counts)
        offs = np.concatenate([np.arange(c, dtype=float) for c in counts])
        offs *= PIN_SPACING
        span = self.b[seg] - self.a[seg]
        self._pin_seg = seg
        self._pin_off = offs
        self._pin_len = seg_len[seg]
        self._pins = self.a[seg] + span * (offs / self._pin_len)[:, None]
        norm = np.linalg.norm(span, axis=1)
        self._pin_dir = span / norm[:, None]
        return self._pins

    def pin_road_distances(self, start, dir_mult=1.0):
        """The road distance (metres) from world position ``start`` to every
        route pin (see :meth:`route_pins`): the Dijkstra distance to the pin's
        segment endpoint (road_distances) plus the pin's offset along that
        segment, taking whichever end is nearer. inf where neither endpoint is
        reachable. The offset is measured straight along the segment and
        ignores one-way direction, so this is an approximation - good enough to
        rank pins by how far off they are, not to plan a route with.
        """
        pins = self.route_pins()
        if pins.shape[0] == 0:
            return np.empty(0, float)
        node_dist = self.road_distances(start, dir_mult)
        if node_dist.size == 0:
            return np.full(pins.shape[0], float("inf"))
        ends = self.seg_nodes[self._pin_seg]
        last = node_dist.shape[0] - 1
        dists = []
        for col in (0, 1):
            idx = ends[:, col]
            known = idx >= 0
            dists.append(np.where(known, node_dist[np.clip(idx, 0, last)],
                                  float("inf")))
        return np.minimum(dists[0] + self._pin_off,
                          dists[1] + self._pin_len - self._pin_off)

    def save(self, path):
        """Persist the network (segments + routing graph) to a compressed
        .npz (so it is fetched from the game only once, even across
        processes)."""
        np.savez_compressed(path, a=self.a, b=self.b,
                            hw_a=self.hw_a, hw_b=self.hw_b,
                            normal=self.normal,
                            seg_nodes=self.seg_nodes,
                            route_coords=self._route_coords,
                            route_indptr=self._route_csr_indptr,
                            route_indices=self._route_csr_indices,
                            route_len=self._route_edge_len,
                            route_oneway=self._route_edge_oneway,
                            route_innode=self._route_edge_innode)

    @classmethod
    def load(cls, path):
        """Load a network saved by :meth:`save` (no game needed). A file saved
        before the surface normals were added (no "normal" key) loads with the
        flat (unbanked) normals as the fallback; a file saved before the
        routing graph was added loads with an empty one (road_distances then
        finds no reachable nodes)."""
        with np.load(path) as z:
            nav = cls.__new__(cls)
            nav.a = z["a"]
            nav.b = z["b"]
            nav.hw_a = z["hw_a"]
            nav.hw_b = z["hw_b"]
            nav.max_hw = float(max(nav.hw_a.max(), nav.hw_b.max())) \
                if nav.a.shape[0] else 0.0
            try:
                nav.seg_nodes = z["seg_nodes"]
            except KeyError:  # a file saved before the pins were added
                nav.seg_nodes = np.full((nav.a.shape[0], 2), -1, np.int64)
            try:
                nav.normal = z["normal"]
            except KeyError:  # a file saved before the normals were added
                nav.normal = _flat_normals(nav.a, nav.b)
            try:
                        # the routing graph stays on the CPU (road_distances runs its
                # Dijkstra in plain python)
                nav._route_coords = z["route_coords"]
                nav._route_csr_indptr = z["route_indptr"]
                nav._route_csr_indices = z["route_indices"]
                nav._route_edge_len = z["route_len"]
                nav._route_edge_oneway = z["route_oneway"]
                nav._route_edge_innode = z["route_innode"]
            except KeyError:  # saved before the routing graph was added
                nav._route_coords = np.empty((0, 3), float)
                nav._route_csr_indptr = np.empty(0, np.int64)
                nav._route_csr_indices = np.empty(0, np.int64)
                nav._route_edge_len = np.empty(0, float)
                nav._route_edge_oneway = np.empty(0, bool)
                nav._route_edge_innode = np.empty(0, np.int64)
            nav._route_nodes = [str(i) for i in range(
                nav._route_coords.shape[0])]
            nav._route_lists = None
            nav._cross_cache = None
            nav._link_cache = {}
            return nav


def polyline_distances(pts, points, chunk=1024):
    """The distance (metres) from each of the (M, 3) ``points`` to the polyline
    ``pts`` (N, 3): the distance to the nearest segment, clamped to its ends.
    Computed in chunks of ``chunk`` points so a long recording checked against
    a long route stays memory-friendly."""
    pts = np.asarray(pts, float)
    points = np.asarray(points, float)
    if pts.shape[0] == 0 or points.shape[0] == 0:
        return np.full(points.shape[0], float("nan"))
    if pts.shape[0] == 1:
        return np.linalg.norm(points - pts[0], axis=1)
    seg = pts[1:] - pts[:-1]
    seg2 = (seg * seg).sum(axis=1)
    seg2 = np.where(seg2 <= 1e-12, 1e-12, seg2)
    out = np.empty(points.shape[0], float)
    for i in range(0, points.shape[0], chunk):
        block = points[i:i + chunk]
        t = (((block[:, None, :] - pts[:-1][None, :, :]) * seg[None, :, :])
             .sum(axis=2) / seg2[None, :])
        t = np.clip(t, 0.0, 1.0)
        closest = pts[:-1][None, :, :] + t[:, :, None] * seg[None, :, :]
        out[i:i + chunk] = np.linalg.norm(closest - block[:, None, :],
                                             axis=2).min(axis=1)
    return out


class RoadSurface:
    """The road a route runs on, rasterized into square cells.

    The route's centerline is widened sideways to the half-width of the road
    every centerline metre sits on (the navigraph's lane edges), giving a
    ribbon that follows the road. Filling that ribbon ``merge / 2`` wider than
    the road makes two patches closer than ``merge`` metres into one surface:
    the gap between the lanes a street is made of, or between two stretches of
    the same road, fills in, while anything wider stays separate ground. Cells
    are kept as merged column runs per row, and every cell knows the centerline
    metre it sits beside and its signed sideways distance from that metre in
    metres.

    Those distances are what :meth:`corridor_grid` turns into the gradient
    painted on the BEV, measured over each BEV cell: the cell the line runs
    through sits at the start of the band and the cells reaching the road's edge
    at its end, so the corridor reads BEV_CORRIDOR_MIN on the centerline,
    BEV_CORRIDOR_MAX at the edge of the road, and shades between the two
    in between (see :func:`obs.draw_route_corridor`). A point test is a row
    lookup plus a bisect, and the whole surface costs a fraction of the grid its
    bounding box would.

    Built once when the route is created (see :meth:`Route.road_surface`); the
    only per-step work is :meth:`contains` and the BEV raster.
    """

    _KEY_SCALE = 1 << 32  # room for the column of a run below the row

    def __init__(self, centerline, half_widths, cell=ROUTE_SURFACE_CELL,
                 merge=ROUTE_SURFACE_MERGE):
        pts = np.asarray(centerline, float)[:, :2]
        half = np.asarray(half_widths, float)
        if pts.shape[0] < 2:
            raise ValueError(
                "a road surface needs at least two centerline points")
        if half.shape[0] != pts.shape[0]:
            raise ValueError(
                "a road surface needs one half-width per centerline point")
        self.cell = float(cell)
        self.merge = float(merge)
        # a missing or zero width is not a road: fall back to a street-wide
        # default instead of a surface the car can never be on
        half = np.where(np.isfinite(half) & (half > 0.0), half,
                        ROUTE_SURFACE_DEFAULT_HALF_WIDTH)
        seg = np.diff(pts, axis=0)
        seglen = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        # the unit left normal of every centerline metre: unit, so a half-width
        # is metres of road and not a multiple of the metre's length
        self.pts, self.seg, self.seglen = pts, seg, seglen
        # the arc length at the start of every centerline metre, so a BEV cell
        # can be asked which stretch of the route it belongs to
        self.arc = np.concatenate(([0.0], np.cumsum(seglen)))
        self.total = float(self.arc[-1])
        self.normal = np.stack([-seg[:, 1], seg[:, 0]], axis=1) / seglen[:, None]
        self.half = half
        # filling the ribbon this much wider than the road is what merges the
        # patches closer than ``merge`` apart into one surface, while the
        # gradient still measures distance against the road's real half-width
        self.wide = half + self.merge / 2.0
        self.x0 = float(pts[:, 0].min()) - self.cell
        self.y0 = float(pts[:, 1].min()) - self.cell
        runs = self._merge_runs(self._fill())
        self.rows = {}
        for row, items in runs.items():
            starts = np.array([c0 for c0, _, _, _ in items], np.int64)
            ends = np.array([c1 for _, c1, _, _ in items], np.int64)
            offsets = np.zeros(len(items), np.int64)
            if len(items) > 1:
                offsets[1:] = np.cumsum(ends[:-1] - starts[:-1])
            self.rows[row] = (starts, ends, offsets,
                              np.concatenate([m for _, _, m, _ in items])
                              .astype(np.int32),
                              np.concatenate([d for _, _, _, d in items])
                              .astype(np.float32))
        self.num_cells = sum(int((ends - starts).sum())
                             for starts, ends, _, _, _ in self.rows.values())
        # every run of every row in one array ordered by (row, start), so a BEV
        # cell's run is one bisect over a flat key instead of a walk down the
        # row dict: the row and the column are packed into a single int64, the
        # row in the high bits, and a key lands inside a run only when it is at
        # most ``run length`` past that run's start
        ordered = sorted(self.rows)
        keys, lengths, metres, distances = [], [], [], []
        for row in ordered:
            row_starts, row_ends, _, row_metres, row_distances = self.rows[row]
            keys.append(row * self._KEY_SCALE + row_starts)
            lengths.append(row_ends - row_starts)
            # the row's per-cell metres and distances are already in run order,
            # so the runs stay contiguous in the flattened arrays
            metres.append(row_metres)
            distances.append(row_distances)
        self._flat_keys = np.concatenate(keys)
        self._flat_lengths = np.concatenate(lengths)
        self._flat_offsets = np.cumsum(self._flat_lengths) - self._flat_lengths
        self._flat_metres = np.concatenate(metres)
        self._flat_dists = np.concatenate(distances)

    def _fill(self):
        """Scanline-fill the ribbon at the sideways distance ``self.wide`` from
        the centerline, as {row: [(col0, col1, metre), ...]}: the columns of a
        grid row the ribbon covers and the index of the centerline metre the run
        comes from. The per-cell distance is worked out in :meth:`_merge_runs`,
        so the fill does not materialize an array per run.

        Each metre of the centerline is a trapezoid between its left and right
        edge points; every row the trapezoid covers is spanned by the x where
        the row's centre line crosses its sides."""
        runs = {}
        pts, wide = self.pts, self.wide
        cell, x0, y0 = self.cell, self.x0, self.y0
        for i in range(self.seg.shape[0]):
            p0, p1 = pts[i], pts[i + 1]
            w0, w1 = wide[i], wide[i + 1]
            nrm = self.normal[i]
            quad = ((p0[0] + nrm[0] * w0, p0[1] + nrm[1] * w0),
                    (p1[0] + nrm[0] * w1, p1[1] + nrm[1] * w1),
                    (p1[0] - nrm[0] * w1, p1[1] - nrm[1] * w1),
                    (p0[0] - nrm[0] * w0, p0[1] - nrm[1] * w0))
            row0 = int((min(q[1] for q in quad) - y0) // cell)
            row1 = int((max(q[1] for q in quad) - y0) // cell)
            if row1 < row0:
                continue
            ys = y0 + (np.arange(row0, row1 + 1) + 0.5) * cell
            lo = np.full(ys.shape[0], np.inf)
            hi = np.full(ys.shape[0], -np.inf)
            for k in range(4):
                ax, ay = quad[k]
                bx, by = quad[(k + 1) % 4]
                dy = by - ay
                if abs(dy) < 1e-12:
                    continue          # the row never crosses a horizontal side
                if dy > 0:
                    inside = (ay <= ys) & (ys < by)
                else:
                    inside = (by <= ys) & (ys < ay)
                x = ax + (ys - ay) / dy * (bx - ax)
                np.minimum(lo, np.where(inside, x, np.inf), out=lo)
                np.maximum(hi, np.where(inside, x, -np.inf), out=hi)
            crossed = np.isfinite(lo) & np.isfinite(hi)
            if not crossed.any():
                continue
            rows = np.arange(row0, row1 + 1)[crossed]
            col0 = np.floor((lo[crossed] - x0) / cell).astype(np.int64)
            col1 = np.floor((hi[crossed] - x0) / cell).astype(np.int64) + 1
            keep = col1 > col0
            if not keep.any():
                continue
            for row, c0, c1 in zip(rows[keep].tolist(), col0[keep].tolist(),
                                   col1[keep].tolist()):
                runs.setdefault(row, []).append((c0, c1, i))
        return runs

    def _merge_runs(self, runs):
        """Runs of the same row that touch or overlap joined into one, keeping
        for every cell the patch whose centerline is nearest to it.

        Each merged span is filled in one vectorized pass: every cell of the span
        is measured against each centerline metre whose run covers it, and the
        metre with the smallest sideways distance is the one kept. Doing it per
        span rather than per run keeps the merge linear in the number of cells
        instead of quadratic in the length of the runs being joined."""
        out = {}
        pts, normal = self.pts, self.normal
        cell, x0, y0 = self.cell, self.x0, self.y0
        for row, items in runs.items():
            items.sort(key=lambda run: (run[0], run[1]))
            spans = []
            for index, (col0, col1, _) in enumerate(items):
                if spans and col0 <= spans[-1][1]:
                    spans[-1][1] = max(spans[-1][1], col1)
                    spans[-1][2].append(index)
                else:
                    spans.append([col0, col1, [index]])
            cy = y0 + (row + 0.5) * cell
            merged = []
            for span0, span1, indices in spans:
                starts = np.array([items[j][0] for j in indices], np.int64)
                ends = np.array([items[j][1] for j in indices], np.int64)
                metres = np.array([items[j][2] for j in indices], np.int32)
                lengths = ends - starts
                total = int(lengths.sum())
                # the columns of every run laid end to end: a run's cells are its
                # own columns, not an offset into the span, so overlapping runs
                # keep their columns instead of drifting
                cols = np.repeat(starts, lengths) + (
                    np.arange(total) - np.repeat(np.cumsum(lengths) - lengths,
                                                 lengths))
                metre = np.repeat(metres, lengths)
                cx = x0 + (cols + 0.5) * cell
                signed = ((cx - pts[metre, 0]) * normal[metre, 0]
                          + (cy - pts[metre, 1]) * normal[metre, 1]
                          ).astype(np.float32)
                order = np.argsort(np.abs(signed), kind="stable")
                kept, first = np.unique(cols[order], return_index=True)
                chosen = order[first]
                merged.append((int(span0), int(span1),
                              metre[chosen].astype(np.int32),
                              signed[chosen]))
            out[row] = merged
        return out
    def _cell(self, x, y):
        """(row key, run index, position in the run, column) of the cell covering
        (x, y), or None when the surface does not reach it."""
        key = int((float(y) - self.y0) // self.cell)
        entry = self.rows.get(key)
        if entry is None:
            return None
        col = int((float(x) - self.x0) // self.cell)
        i = int(np.searchsorted(entry[0], col, side="right")) - 1
        # the row can hold several runs (a route that doubles back across the
        # same grid row), so the bound is the end of the run the column falls in
        if i < 0 or col >= entry[1][i]:
            return None
        return key, i, entry[2][i] + col - entry[0][i], col

    def contains(self, pos):
        """True when the world position ``pos`` (x, y[, z]) sits on the surface."""
        return self._cell(float(pos[0]), float(pos[1])) is not None

    def _reach(self, pos):
        """(signed sideways distance in metres from the centerline, the road's
        reach there) for a world point, or None when the surface does not cover
        it.

        The reach is the road's half-width plus the merge margin, how far the
        surface actually extends. The distance starts from the point's cell and
        is moved along the normal of the centerline metre that cell belongs to,
        so it is the distance of the point itself, not of the cell's centre."""
        found = self._cell(float(pos[0]), float(pos[1]))
        if found is None:
            return None
        row, _, k, col = found
        metre = self.rows[row][3][k]
        nrm = self.normal[metre]
        away = (self.rows[row][4][k]
                + (pos[0] - (self.x0 + (col + 0.5) * self.cell)) * nrm[0]
                + (pos[1] - (self.y0 + (row + 0.5) * self.cell)) * nrm[1])
        p0 = self.pts[metre]
        along = np.clip((pos[0] - p0[0]) * self.seg[metre, 0]
                        + (pos[1] - p0[1]) * self.seg[metre, 1],
                        0.0, self.seglen[metre])
        width = (self.half[metre]
                 + (self.half[metre + 1] - self.half[metre]) * along
                 / self.seglen[metre])
        return float(away), float(width + self.merge / 2.0)

    def offset_at(self, pos, cell=0.0):
        """How far the world point ``pos`` is from the route centerline as a
        fraction of the road's reach there: 0 on the line, 1 at the edge of the
        road, None when the surface does not cover the point.

        ``cell`` is the width of the square the point stands for, so a square
        the centerline runs through counts as 0 and one reaching the edge as 1;
        0 (the default) treats the point as itself."""
        reach = self._reach(pos)
        if reach is None:
            return None
        return float(self._fraction(abs(reach[0]), reach[1], cell))

    @staticmethod
    def _fraction(away, limit, cell):
        """Where a square of width ``cell`` whose middle sits ``away`` metres
        sideways from the centerline falls within a road reaching ``limit``: 0
        for one the line runs through, 1 for one reaching the road's edge, and
        the fraction between them for everything in between.

        A cell counts by its sides, not its middle, so the corridor's ends are
        the cells the line and the edge actually fall in however the grid lands.
        """
        half = cell / 2.0
        span = np.maximum(limit - 2.0 * half, half)
        return np.clip((away - half) / span, 0.0, 1.0)

    def _grid_offsets(self, pos, fwd, left, n, range_m, s=None):
        """The surface on the BEV grid as (mask, offset), both (n, n): mask is
        True where a BEV cell reaches the route's road, offset how far that cell
        sits from the centerline as a fraction of the road's reach.

        Each cell is sampled at its middle and at the corner nearest the line,
        so the corridor's ends are exact whatever way the grid falls: a cell the
        centerline runs through reads 0 and the outermost cell touching the road
        reads 1. Of the two samples, the one nearer the line is the cell's
        distance, and both are looked up in a single bisect pass each over the
        flattened runs, so the whole raster is a handful of array operations.
        """
        cell = 2.0 * range_m / n
        half = cell / 2.0
        forward = range_m - (np.arange(n) + 0.5) * cell
        side = range_m - (np.arange(n) + 0.5) * cell
        # the middle of every cell, then its corner closest to the centerline
        df = np.vstack((np.zeros(n), -np.sign(forward) * half))
        ds = np.vstack((np.zeros(n), -np.sign(side) * half))
        mid_x = (pos[0] + forward[:, None] * fwd[0] + side[None, :] * left[0]).ravel()
        mid_y = (pos[1] + forward[:, None] * fwd[1] + side[None, :] * left[1]).ravel()
        keys = self._flat_keys
        last = keys.shape[0] - 1
        near = np.full(n * n, np.inf, np.float32)
        metre = np.full(n * n, -1, np.int32)
        for k in (0, 1):
            xs = (pos[0] + (forward + df[k])[:, None] * fwd[0]
                  + (side + ds[k])[None, :] * left[0]).ravel()
            ys = (pos[1] + (forward + df[k])[:, None] * fwd[1]
                  + (side + ds[k])[None, :] * left[1]).ravel()
            rows = np.floor((ys - self.y0) / self.cell).astype(np.int64)
            cols = np.floor((xs - self.x0) / self.cell).astype(np.int64)
            key = rows * self._KEY_SCALE + cols
            i = np.clip(np.searchsorted(keys, key, side="right") - 1, 0, last)
            # the run found starts at or before the column and reaches it: a run
            # of another row is a whole row's worth of keys away, so it can never
            # pass this, and each run's cells sit back to back in one array from
            # its offset, so a cell ``gap`` columns in is that far into it
            gap = key - keys[i]
            cells = np.nonzero((gap >= 0) & (gap < self._flat_lengths[i]))[0]
            if not cells.size:
                continue
            in_run = self._flat_offsets[i[cells]] + gap[cells]
            j = self._flat_metres[in_run]
            nrm = self.normal[j]
            # the cell's middle, measured from the surface cell the sample fell in
            away = np.abs(self._flat_dists[in_run]
                          + (mid_x[cells] - (self.x0 + (cols[cells] + 0.5) * self.cell)) * nrm[:, 0]
                          + (mid_y[cells] - (self.y0 + (rows[cells] + 0.5) * self.cell)) * nrm[:, 1])
            closer = away < near[cells]
            hit = cells[closer]
            near[hit] = away[closer]
            metre[hit] = j[closer]
        limit = self.half[metre] + self.merge / 2.0
        # the cell reaches the road when its side nearest the line is within the
        # surface's reach
        mask = (metre >= 0) & (near - half <= limit)
        if s is not None and math.isfinite(float(s)):
            # only the stretch of route still in play around the car is rasterized:
            # a road the route drove past long ago, or reaches much later, is not
            # the road the car is on, even when it happens to pass by
            s = min(max(float(s), 0.0), self.total)
            mask &= ((self.arc[metre] <= s + ROUTE_MEMORY_AHEAD_M)
                    & (self.arc[metre + 1] >= s - ROUTE_MEMORY_BEHIND_M))
        span = np.maximum(limit - 2.0 * half, half)
        offset = np.zeros(n * n, np.float32)
        offset[mask] = np.clip((near[mask] - half) / span[mask], 0.0, 1.0)
        return mask.reshape(n, n), offset.reshape(n, n)
    def corridor_grid(self, pos, fwd=None, left=None, n=BEV_N,
                      range_m=LIDAR_MAX_DIST, s=None):
        """The route's road as an (n, n) uint8 gradient on the road BEV grid
        (row 0 = forward, col 0 = the car's left, ``pos`` at the center):
        BEV_CORRIDOR_MIN on the centerline, BEV_CORRIDOR_MAX at the edge of the
        road, and 0 where the route's road is not.

        ``s`` is the car's progress along the route: given it, only the stretch
        within ROUTE_MEMORY_BEHIND_M behind and ROUTE_MEMORY_AHEAD_M ahead of it
        is drawn."""
        fwd = _WORLD_FWD if fwd is None else np.asarray(fwd, float)
        left = _WORLD_LEFT if left is None else np.asarray(left, float)
        fwd = fwd / np.linalg.norm(fwd)
        left = left / np.linalg.norm(left)
        mask, off = self._grid_offsets(np.asarray(pos, float), fwd, left, n,
                                       range_m, s)
        span = float(BEV_CORRIDOR_MAX - BEV_CORRIDOR_MIN)
        levels = BEV_CORRIDOR_MIN + span * off
        return np.where(mask, np.round(levels), 0).astype(np.uint8)

    def grid_mask(self, pos, fwd=None, left=None, n=BEV_N,
                  range_m=LIDAR_MAX_DIST, s=None):
        """The surface as an (n, n) uint8 mask on the road BEV grid (row 0 =
        forward, col 0 = the car's left, ``pos`` at the center) for the debug
        window to paint: 1 where the route's road covers a cell, 0 elsewhere.

        ``s`` is the car's progress along the route: given it, only the stretch
        within ROUTE_MEMORY_BEHIND_M behind and ROUTE_MEMORY_AHEAD_M ahead of it
        is painted."""
        fwd = _WORLD_FWD if fwd is None else np.asarray(fwd, float)
        left = _WORLD_LEFT if left is None else np.asarray(left, float)
        fwd = fwd / np.linalg.norm(fwd)
        left = left / np.linalg.norm(left)
        mask, _ = self._grid_offsets(np.asarray(pos, float), fwd, left, n,
                                     range_m, s)
        return mask.astype(np.uint8)

class Route:
    """A route the game planned (see :func:`plan_route_game`): the polyline it
    ran through, its dense 3D centerline (that polyline resampled every metre,
    connected to the actual start and goal positions so it starts at the car
    and ends at the goal), its waypoints (targets evenly spaced along the route
    plus one at every planned node, the route start and end always included),
    its length, and the distance
    the route start and end always included), its length, and the distance
    from a world position to the nearest waypoint. The waypoints double as
    gates: update_gates marks each one green when the car's progress along
    the route passes it toward the goal, red when it passes it the other
    way. Everything is precomputed at planning time, so the rig's live
    queries (centerline / waypoints / distance) are pure in-memory array
    math."""

    @classmethod
    def from_points(cls, nav, start, points, end):
        """The route a planned path defines: ``points`` is the polyline the
        game's pathfinding returned (``plan_route_game``), in order, from the
        road node nearest ``start`` to the one nearest ``end``; the ends are
        stitched to the actual start/goal so the route begins at the car and
        finishes at the goal."""
        self = cls.__new__(cls)
        self.node_path = []
        self._init_from_points(nav, start, np.asarray(points, float), end)
        return self

    @classmethod
    def from_geometry(cls, nav, centerline, waypoints=None, gate_s=None,
                      half_widths=None):
        """Rebuild a route from recorded geometry: its dense world-coordinate
        centerline (the metre-spaced polyline, in order) and, when they were
        recorded too, its exact gates (``waypoints`` with their arc lengths
        ``gate_s``) and the half-width of the road at every centerline metre
        (``half_widths``). Used to restore the route an episode was driven on
        (see data.collector / data.regenerate) so every route query - progress,
        centerline, gates, attack angle, turn windows, the road surface the car
        is held to - works offline, without the game. The recorded centerline is
        already dense, so it doubles as the node polyline; without recorded gates
        they are regenerated every 10 m along it. Without recorded widths the
        navigraph is asked for them, and with neither the surface uses a
        street-wide default."""
        pts = np.asarray(centerline, float)
        if pts.shape[0] < 2:
            raise ValueError("a route needs at least two centerline points")
        self = cls.__new__(cls)
        self.node_path = []
        self._nav = nav
        # the recorded centerline starts at the spawn and ends at the goal, so
        # its ends are the route's ends (no endpoint stitching, unlike
        # _init_from_points)
        self._pts = pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self._cum = np.concatenate(([0.0], np.cumsum(seg)))
        self.length = float(self._cum[-1])
        self._centerline = pts
        self._half_width = self._road_half_widths(half_widths)
        if waypoints is not None and gate_s is not None:
            wps = np.asarray(waypoints, float)
            s = np.asarray(gate_s, float)
            if wps.shape[0] >= 2 and wps.shape[0] == s.shape[0]:
                self._waypoints, self._gate_s = wps, s
            else:
                self._waypoints, self._gate_s = self._resample(10.0)
        else:
            self._waypoints, self._gate_s = self._resample(10.0)
        self._gate_state = np.zeros(self._waypoints.shape[0], np.int8)
        self._last_s = None
        self._progress_pos = None
        self._progress_val = 0.0
        self._progress_route_pos = None
        self._progress_route_val = float("nan")
        self._progress_route_near = None
        self._progress_route_travel = None
        return self

    def _init_from_points(self, nav, start, pts, end):
        self._nav = nav
        # connect the actual endpoints to the first/last node, so the
        # centerline starts at the car (on the road it is on) and ends at
        # the goal, not at the nearest nodes (which can be far away)
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        if pts.shape[0] > 0:
            if np.linalg.norm(pts[0] - start) > 0.5:
                pts = np.vstack((start, pts))
            if np.linalg.norm(pts[-1] - end) > 0.5:
                pts = np.vstack((pts, end))
        else:
            pts = np.vstack((start, end))
        self._pts = pts
        if pts.shape[0] > 1:
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        else:
            seg = np.empty(0)
        self._cum = np.concatenate(([0.0], np.cumsum(seg)))
        self.length = float(self._cum[-1])
        self._centerline, _ = self._resample(1.0)
        self._half_width = self._road_half_widths()
        self._waypoints, self._gate_s = self._resample(10.0,
                                                       self._cum.tolist())
        self._waypoints, self._gate_s = self._merge_close(self._waypoints,
                                                          self._gate_s)
        # the gate state per waypoint: 0 = not crossed yet, 1 = crossed
        # toward the goal (green), -1 = crossed away from it (red); the last
        # crossing wins (see update_gates)
        self._gate_state = np.zeros(self._waypoints.shape[0], np.int8)
        self._last_s = None
        # cache the last progress query (position -> arc length): the step loop
        # asks for the progress several times with the same position (route
        # progress, the debug window's waypoints and attack angle), so caching it
        # avoids re-running the O(N) projection
        self._progress_pos = None
        self._progress_val = 0.0
        self._progress_route_pos = None
        self._progress_route_val = float("nan")
        self._progress_route_near = None
        self._progress_route_travel = None

    def _road_half_widths(self, recorded=None):
        """The half-width (m) of the road at every dense centerline point.

        ``recorded`` (the widths stored with a recorded route) wins when it has
        one per point; otherwise the navigraph the route was planned on is asked
        (see :meth:`Navigraph.road_half_width_at`); with neither, every metre
        gets ROUTE_SURFACE_DEFAULT_HALF_WIDTH. What comes back is one value per
        centerline point, always finite and positive, and is what
        :meth:`road_surface` widens the centerline by."""
        n = self._centerline.shape[0]
        if recorded is not None:
            widths = np.asarray(recorded, float)
            if widths.shape[0] == n:
                return widths
        nav = getattr(self, "_nav", None)
        # a route can be built with something that is not a Navigraph (a bare
        # road-network dict, or nothing at all): then there are no widths to
        # read and the default stands
        if not hasattr(nav, "road_half_width_at"):
            return np.full(n, ROUTE_SURFACE_DEFAULT_HALF_WIDTH)
        out = np.array([nav.road_half_width_at(p) for p in self._centerline],
                       float)
        known = np.isfinite(out)
        if not known.any():
            return np.full(n, ROUTE_SURFACE_DEFAULT_HALF_WIDTH)
        out[~known] = float(out[known].mean())
        return out

    def road_surface(self):
        """The road the route runs on, as a :class:`RoadSurface`: the dense
        centerline widened sideways to the road's half-width at every metre,
        rasterized into cells, with patches closer than ROUTE_SURFACE_MERGE
        metres joined into one surface.

        Built the first time it is asked for and cached - the route is fixed for
        the episode, so the rasterization happens once and the per-step on-road
        test is a table lookup (see VehicleRig.on_road)."""
        surface = getattr(self, "_road_surface", None)
        if surface is None:
            surface = RoadSurface(self._centerline, self._half_width)
            self._road_surface = surface
        return surface

    def on_road(self, pos):
        """True when the world position ``pos`` sits on the road the route runs
        on (its edges, not its centerline)."""
        return self.road_surface().contains(pos)

    def _resample(self, spacing, extra=()):
        """Points on the route polyline at arc-lengths 0, spacing,
        2*spacing, ... up to the end, plus the ``extra`` arc-lengths (the
        node boundaries); the route start and end are always included.
        Returns the (N, 3) points and their arc-lengths."""
        pts = self._pts
        cum = self._cum
        total = float(cum[-1])
        targets = np.unique(np.concatenate((
            np.arange(0.0, total + 1e-9, spacing),
            np.asarray(list(extra) + [total], float))))
        if pts.shape[0] == 1:
            return np.tile(pts, (targets.shape[0], 1)), targets
        out = np.empty((targets.shape[0], 3), float)
        j = 0
        for i, t in enumerate(targets):
            t = min(max(float(t), 0.0), total)
            while j < pts.shape[0] - 2 and cum[j + 1] < t:
                j += 1
            span = cum[j + 1] - cum[j]
            f = 0.0 if span <= 1e-12 else (t - cum[j]) / span
            out[i] = pts[j] + f * (pts[j + 1] - pts[j])
        return out, targets

    @staticmethod
    def _merge_close(points, gate_s):
        """Merge consecutive waypoints (already sorted by arc length) closer
        than WAYPOINT_MERGE_DIST at their midpoint (mean arc length): a graph
        node boundary can land within a couple of metres of a 10 m grid
        target, and two nearly coincident gates are a degenerate target (and
        a degenerate spawn orientation). The merge is transitive: a merged
        point is re-checked against its successor."""
        pts = [p.astype(float).tolist() for p in points]
        s = [float(x) for x in gate_s]
        i = 1
        while i < len(pts):
            d = float(np.linalg.norm(np.asarray(pts[i])
                                         - np.asarray(pts[i - 1])))
            if d < WAYPOINT_MERGE_DIST:
                pts[i - 1] = [(a + b) / 2.0
                              for a, b in zip(pts[i - 1], pts[i])]
                s[i - 1] = (s[i - 1] + s[i]) / 2.0
                del pts[i], s[i]
                # keep i: re-check the merged point against its successor
            else:
                i += 1
        return np.asarray(pts, float), np.asarray(s, float)

    def progress(self, pos):
        """The arc length (metres) along the route of the point on the route
        polyline nearest world position ``pos``: 0 at the start, self.length
        at the end. Feeds update_gates (the gate crossing detection). The
        result is cached per position: the step loop queries it several times
        with the same position (route progress, the debug window's waypoints
        and attack angle), so a repeat query returns the cached value."""
        pos = np.asarray(pos, float)
        pts = self._pts
        if pts.shape[0] < 2:
            return 0.0
        if self._progress_pos is not None \
                and np.array_equal(pos, self._progress_pos):
            return self._progress_val
        d = pts[1:] - pts[:-1]
        dd = (d * d).sum(axis=1)
        dd = np.where(dd <= 1e-12, 1e-12, dd)
        t = np.clip(((pos - pts[:-1]) * d).sum(axis=1) / dd, 0.0, 1.0)
        closest = pts[:-1] + t[:, None] * d
        i = int(np.argmin(((closest - pos) ** 2).sum(axis=1)))
        s = float(self._cum[i] + t[i] * (self._cum[i + 1] - self._cum[i]))
        self._progress_pos = pos
        self._progress_val = s
        return s


    def progress_on_route(self, pos, max_dist=ROUTE_PROGRESS_MAX_DIST,
                          end_margin=ROUTE_PROGRESS_END_MARGIN, near_s=None,
                          travel=None):
        """Where the car is along the route, measured on the line through
        ``pos`` perpendicular to the route polyline.

        Unlike :meth:`progress` (the nearest route point, which simply saturates
        at the route's ends and never says whether the car is on the route at
        all), this returns NaN when no perpendicular from ``pos`` lands on the
        route - the car is beyond either end of it - or when the foot lands more
        than ``max_dist`` metres away - the car has left the route. A step with
        no such point has no route progress to reward, and the episode is
        truncated there (see reward.compute_reward's ``off_route`` flag and the
        truncation in the envs' step). Cached per position, like progress.

        Two allowances keep a car that is genuinely on the route from reading as
        off it: the route's outer ends are treated as extended by ``end_margin``
        metres - the first segment backwards past the start and the last one
        forwards past the finish, so a car idling a few metres behind the spawn
        point, or one that has just crossed the finish point, is still on the
        route, with its progress clamped to the route's ends - and at a corner the
        nearest route point can be the vertex between two segments while the
        perpendicular meets neither - an interior vertex within ``max_dist`` is a
        corner of the route the car is at (a hairpin, a cut corner), not a missed
        route.

        ``near_s`` is the car's progress as of the previous step. When given,
        only the segments within ROUTE_PROGRESS_TRACK_WINDOW metres of it are
        considered: a step moves the car a couple of metres at most, so its
        progress has to be near the last one. Without it, a route that passes
        close to a part of itself further along (a hairpin, a road it comes back
        onto) puts the car on that distant part, and the reward then measures
        progress along - and the attack angle against - the wrong stretch. When
        nothing in the window qualifies the search is the global one, so a car
        that really jumps (a corner cut, a respawn) is still placed correctly.

        ``travel`` is the car's velocity. A route that runs back over ground it
        already drove (the pathfinding starting behind the car, a leg of a
        chained route coming back onto the same road) puts two stretches at the
        same place, and the perpendicular meets both at the same distance: the
        window above cannot separate them when they are within a window's arc of
        each other, and the nearest-by search then alternates between them from
        step to step. Of the stretches within ROUTE_PROGRESS_TIE_DIST metres of
        the nearest, the one the car's direction of travel runs along is taken as
        its own, and where travel cannot tell them apart (the car is standing
        still, or heading along none of them) the one whose arc length is closest
        to the previous progress wins. Where two stretches lie exactly on top of
        each other, a car backing up along one reads as driving the other: the
        geometry has no way to tell them apart.
        """
        pos = np.asarray(pos, float)
        pts = self._pts
        if pts.shape[0] < 2:
            return float("nan")
        near = None if near_s is None else float(near_s)
        travel = None if travel is None else np.asarray(travel, float)
        if self._progress_route_pos is not None \
                and np.array_equal(pos, self._progress_route_pos) \
                and self._progress_route_near == near \
                and np.array_equal(travel, self._progress_route_travel):
            return self._progress_route_val
        d = pts[1:] - pts[:-1]
        dd = (d * d).sum(axis=1)
        usable = dd > 1e-12
        # how far along each segment's line the perpendicular from pos lands
        t = ((pos - pts[:-1]) * d).sum(axis=1) / np.where(usable, dd, 1.0)
        foot = pts[:-1] + t[:, None] * d
        dist = np.linalg.norm(foot - pos, axis=1)
        # metres the foot sits past the nearer end of its segment (0 when it
        # lands between the ends)
        seg_len = np.sqrt(np.where(usable, dd, 0.0))
        overshoot = np.where(t < 0.0, -t, t - 1.0) * seg_len
        # only the route's two outer ends are extended, by end_margin: behind the
        # start and past the finish. Overshooting an interior vertex is not the
        # end of the route - the foot belongs to the next segment there - and
        # counting it would clamp the arc to the vertex and hold the progress at
        # it until the car is end_margin metres past, which reads as standing
        # still on a route it is driving
        n_seg = d.shape[0]
        start_end = np.zeros(n_seg, dtype=bool)
        finish_end = np.zeros(n_seg, dtype=bool)
        start_end[0] = True
        finish_end[-1] = True
        beyond = (start_end & (t < 0.0)) | (finish_end & (t > 1.0))
        on_segment = (usable & (dist <= max_dist)
                      & ((t >= 0.0) & (t <= 1.0) | (beyond & (overshoot <= end_margin))))
        if near is not None:
            window = ROUTE_PROGRESS_TRACK_WINDOW
            cum = self._cum
            candidates = (on_segment
                         & (cum[1:] >= near - window)
                         & (cum[:-1] <= near + window))
            if candidates.any():
                on_segment = candidates
        if on_segment.any():
            best = float(np.min(dist[on_segment]))
            # the stretches the perpendicular meets at about the same distance.
            # A route that runs back over ground it already drove puts two of
            # them where the car is, and the plain nearest one then alternates
            # between them from step to step. The stretch the car is on is the
            # one its direction of travel runs along, and when travel is not
            # enough to tell them apart, the one nearest its previous progress
            pool = on_segment & (dist <= best + ROUTE_PROGRESS_TIE_DIST)
            if travel is not None:
                speed = float(np.linalg.norm(travel))
                if speed > ROUTE_PROGRESS_TRAVEL_MIN_SPEED:
                    heading = (d * (travel / speed)).sum(axis=1) > 0.0
                    if (pool & heading).any():
                        pool = pool & heading
            if near is not None:
                arc = (self._cum[:-1]
                       + np.clip(t, 0.0, 1.0) * (self._cum[1:] - self._cum[:-1]))
                gap = np.abs(arc - near)
                i = int(np.argmin(np.where(pool, gap, np.inf)))
            else:
                i = int(np.argmin(np.where(pool, dist, np.inf)))
            # the extended ends land outside the route, so the arc length is the
            # segment's own: overshooting an end counts as being on the route,
            # not as extra progress along it
            t_on = np.clip(t[i], 0.0, 1.0)
            s = float(self._cum[i] + t_on * (self._cum[i + 1] - self._cum[i]))
        else:
            # no perpendicular meets a segment, so the nearest route point is a
            # vertex: an interior one is a corner of the route the car is at (a
            # hairpin, a cut corner), while being past the route's first or last
            # point means the car is off it
            vd = np.linalg.norm(pts - pos, axis=1)
            i = int(np.argmin(vd))
            if i == 0 or i == pts.shape[0] - 1 or float(vd[i]) > max_dist:
                s = float("nan")
            else:
                s = float(self._cum[i])
        self._progress_route_pos = pos
        self._progress_route_near = near
        self._progress_route_travel = travel
        self._progress_route_val = s
        return s

    def overlaps(self, max_dist=ROUTE_DOUBLE_DIST,
                 min_arc_gap=ROUTE_DOUBLE_ARC, turn_angle=ROUTE_DOUBLE_TURN_ANGLE,
                 z_tol=ROUTE_DOUBLE_Z_TOL, sample=ROUTE_DOUBLE_SAMPLE,
                 min_run=ROUTE_DOUBLE_RUN):
        """The stretches of ground the route drives twice: a list of
        ``(a_start, a_end, b_start, b_end)``, the arc lengths (metres) of the two
        stretches, the earlier one first. Empty when the route never runs back
        over its own path.

        Every point of the route's centerline, taken every ``sample`` metres of
        arc, is checked against every other point that lands within ``max_dist``
        of it in the world, bucketed into a grid of ``max_dist`` cells so each
        point only meets the points in the cells around it - the whole route is
        searched, not just the gates, so a fold that falls between gates is still
        found. Two points are a fold when they are at the same height (within
        ``z_tol``: a road under a bridge is different ground), more than
        ``min_arc_gap`` metres of arc apart (the points either side of any point
        are always close, so closeness on its own says nothing), and running along
        nearly the same line, whichever way each stretch points (an out and back
        and a retrace in the same direction both count, a route crossing its own
        path at a junction does not). A fold has to run for at least ``min_run``
        metres of ground on both sides: a route that merely brushes past a part of
        itself at one point is not a stretch the car drives twice.
        """
        cl = self._centerline
        if cl is None or cl.shape[0] < 2:
            return []
        step = max(1.0, float(sample))
        seg = np.diff(cl, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        total = float(seg_len.sum())
        if total < 2 * min_arc_gap:
            return []
        cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        arc = np.arange(0.0, total + step, step)
        k = np.clip(np.searchsorted(cum, arc, side="right") - 1, 0, seg.shape[0] - 1)
        along = (arc - cum[k]) / np.where(seg_len[k] > 1e-9, seg_len[k], 1.0)
        pts = cl[k] + along[:, None] * seg[k]
        n = pts.shape[0]
        if n < 4:
            return []
        direction = np.empty((n, 3), float)
        chord = np.diff(pts, axis=0)
        chord_len = np.linalg.norm(chord, axis=1)
        direction[:-1] = chord / np.where(chord_len > 1e-9, chord_len, 1.0)[:, None]
        direction[-1] = direction[-2]
        cell = max(max_dist, 1.0)
        gx = np.floor(pts[:, 0] / cell).astype(np.int64)
        gy = np.floor(pts[:, 1] / cell).astype(np.int64)
        cells = {}
        for i, key in enumerate(zip(gx, gy)):
            cells.setdefault(key, []).append(i)
        limit = max_dist * max_dist
        cos_limit = math.cos(math.radians(turn_angle))
        adj = {}
        for i in range(n):
            cand = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cand.extend(cells.get((gx[i] + dx, gy[i] + dy), ()))
            if len(cand) < 2:
                continue
            j = np.asarray(cand, dtype=np.int64)
            d = pts[j] - pts[i]
            near = (j > i) & (arc[j] - arc[i] > min_arc_gap)
            near &= (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) <= limit
            near &= np.abs(d[:, 2]) <= z_tol
            near &= np.abs((direction[i] * direction[j]).sum(axis=1)) >= cos_limit
            for u in j[near]:
                adj.setdefault(i, set()).add(int(u))
                adj.setdefault(int(u), set()).add(i)
        runs = []
        seen = set()
        for seed in sorted(adj):
            if seed in seen:
                continue
            stack = [seed]
            group = set()
            while stack:
                u = stack.pop()
                if u in group:
                    continue
                group.add(u)
                stack.extend(adj[u] - group)
            seen |= group
            # the fold's two stretches: a point on the earlier one has its nearest
            # matching point further along the route, a point on the later one has
            # it behind
            earlier = []
            later = []
            for u in group:
                mirror = min(adj[u], key=lambda v: abs(arc[v] - arc[u]))
                (earlier if arc[mirror] > arc[u] else later).append(u)
            if not earlier or not later:
                continue
            a = (min(arc[u] for u in earlier), max(arc[u] for u in earlier))
            b = (min(arc[u] for u in later), max(arc[u] for u in later))
            if a[0] > b[0]:
                a, b = b, a
            if min(a[1] - a[0], b[1] - b[0]) < min_run:
                continue
            runs.append((float(a[0]), float(a[1]), float(b[0]), float(b[1])))
        return runs

    def distance(self, pos):
        """The distance (metres) from world position ``pos`` to the route
        polyline: how far that position strays from the route. Used to tell
        whether a route still matches a recording's driving (see
        recording_route), and by the rig's on-road fast track."""
        pts = self._pts
        if pts.shape[0] == 0:
            return float("nan")
        return float(polyline_distances(pts, [np.asarray(pos, float)])[0])

    def centerline_window(self, s):
        """The part of the dense centerline still in play around route arc
        length ``s``: ROUTE_MEMORY_BEHIND_M metres behind it and
        ROUTE_MEMORY_AHEAD_M metres ahead, as (N, 3) points.

        The whole centerline when ``s`` is missing or unusable, so a query with
        no progress falls back to the whole route.
        """
        cl = self._centerline
        if cl is None or cl.shape[0] <= 2 or s is None \
                or not math.isfinite(float(s)):
            return cl
        cs = self._centerline_arclength()
        total = float(cs[-1])
        s = min(max(float(s), 0.0), total)
        i = int(np.searchsorted(cs, max(0.0, s - ROUTE_MEMORY_BEHIND_M),
                               side="left"))
        j = int(np.searchsorted(cs, min(total, s + ROUTE_MEMORY_AHEAD_M),
                               side="right"))
        return cl if j - i < 2 else cl[i:j]

    def centerline_distance(self, pos, s=None):
        """The distance (metres) from world position ``pos`` to the route's dense
        centerline: how far the car strays from the line it is meant to drive
        along. This is the corridor the reward fades across (see
        CENTERLINE_CORRIDOR), so it is measured on the metre-spaced centerline
        rather than the coarser waypoint polyline, and as
        the true distance to that line rather than to its nearest sample. It is a
        ground-plane distance: how far the car is sideways off the line, so riding
        a slope, a bump or a raised road does not read as leaving it.

        ``s`` is the car's progress along the route as already computed for this
        step. Given it, only the stretch of route within ROUTE_MEMORY_BEHIND_M
        behind the car and ROUTE_MEMORY_AHEAD_M ahead of it counts, so a route
        that comes back near ground it drove long ago, or near ground it reaches
        much later, does not read as the line the car is on. Without it, the
        nearest part of the whole route decides.
        """
        pos = np.asarray(pos, float)[:2]
        cl = self.centerline_window(s)
        return float(polyline_distances(cl[:, :2], [pos])[0])

    def point_at(self, s):
        """The point on the route's polyline ``s`` metres of arc from its start,
        clamped to the route's ends."""
        if self._pts.shape[0] < 2:
            return None
        return self._arc_point(self._pts, self._cum, s)[0]

    def tangent(self, pos, s=None):
        """The unit direction (3D) of the route at the point nearest world
        position ``pos``: the direction of the route segment containing the
        car's progress (progress). Feeds the attack angle (the signed angle
        between the car's heading and this, see
        VehicleRig.route_attack_angle): 0 when aligned, ±180 when facing back
        from the route direction. ``s``, when given, is the route arc length the
        car is on (the progress already computed for this step, see
        progress_on_route) and is used instead of the nearest point, so the
        direction comes from the stretch of route the car is really driving.
        A segment shorter than ROUTE_STITCH_MAX is a stitch join (the game's
        pathfinding links the car to the nearest graph node, and sometimes
        stitches two nodes a metre apart) rather than a stretch the route
        travels, so there the direction is read off the arc ahead instead: a
        spawn facing along its own route would otherwise measure as facing back
        along it. None when the route has fewer than two points or no usable
        segment."""
        pts = self._pts
        if pts.shape[0] < 2:
            return None
        s = self.progress(pos) if s is None else float(s)
        if not np.isfinite(s):
            return None
        cum = self._cum
        i = int(np.searchsorted(cum, s, side="right")) - 1
        i = min(max(i, 0), pts.shape[0] - 2)
        d = pts[i + 1] - pts[i]
        n = float(np.linalg.norm(d))
        if n >= ROUTE_STITCH_MAX:
            return d / n
        # the car sits on a stitch: the direction of the route over the stretch
        # ahead of it is the one it is really driving along
        span = min(ROUTE_ORIENT_DIST, float(cum[-1]) - s)
        if span > 0.0:
            ahead = self.point_at(s + span) - self.point_at(s)
            n = float(np.linalg.norm(ahead))
            if n >= 1e-9:
                return ahead / n
        # nothing usable ahead: the nearest non-degenerate segment decides
        for k in (i + 1, i - 1):
            if 0 <= k < pts.shape[0] - 1:
                dk = pts[k + 1] - pts[k]
                nk = float(np.linalg.norm(dk))
                if nk >= 1e-9:
                    return dk / nk
        return None
    def direction_at(self, s, dist=ROUTE_ORIENT_DIST):
        """The unit direction (3D) a car at ``s`` metres of arc along the route
        should face: the chord from that point to the point ``dist`` metres
        further along the centerline. The waypoints are targets a few metres
        apart plus one at every planned graph node, so the next one can sit
        within a metre of the car and its direction is noise, and a route can
        begin with a short stitch from the car to the nearest node that is not
        the direction the route travels - reading the direction off the arc
        length instead of off a polyline vertex avoids both. Falls back to the
        rest of the route when there is less than ``dist`` left, to the tangent
        at ``s`` when the chord is degenerate (a route that doubles back within
        ``dist`` metres), and returns None when there is no usable stretch.
        """
        pts = self._pts
        cum = self._cum
        if pts.shape[0] < 2:
            return None
        s = min(max(float(s), 0.0), float(cum[-1]))
        target = min(s + float(dist), float(cum[-1]))
        d = self.point_at(target) - self.point_at(s)
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return self.tangent(self.point_at(s), target)
        return d / n

    def start_direction(self, dist=ROUTE_ORIENT_DIST):
        """The direction a car spawning at the route's start faces - the same
        chord read from the route's beginning (see :meth:`direction_at`)."""
        return self.direction_at(0.0, dist)
    def update_gates(self, pos, travel=None):
        """Update the gate states (gate_states) from the car's world position
        ``pos``: a gate turns green (1) when the car's progress along the
        route (progress) passes it toward the goal, red (-1) when it passes
        it the other way; the last crossing wins. The first call only
        records the progress (nothing is marked). The progress is the anchored
        one (progress_on_route with the last progress as the anchor, and the
        car's direction of travel ``travel`` when given), so a route that runs
        back over ground the car has already driven marks the gates of the
        stretch it is on rather than the other one."""
        s = self.progress_on_route(pos, near_s=self._last_s, travel=travel)
        if not np.isfinite(s):
            s = self.progress(pos)
        if self._last_s is not None:
            if s > self._last_s:
                crossed = (self._gate_s > self._last_s) & (self._gate_s <= s)
                self._gate_state[crossed] = 1
            elif s < self._last_s:
                crossed = (self._gate_s > s) & (self._gate_s
                                                <= self._last_s)
                self._gate_state[crossed] = -1
        self._last_s = s

    def active_gates(self, pos, max_dist=WAYPOINT_DEBUG_MAX_DIST):
        """A boolean (M,) mask of the gates the debug window should show:
        the next gates ahead of the car (arc length past its progress),
        within ``max_dist`` metres of route distance, that are not yet
        cleared (gate state 0). The cleared gates (already passed) and the
        far gates (beyond max_dist) are dropped, so the window draws the near
        future of the route, not the whole thing. The progress is reused from
        the last update_gates call (route_waypoints calls it first); it is
        computed from ``pos`` when unavailable."""
        s = self._last_s
        if s is None:
            s = self.progress(pos)
        gate_s = self._gate_s
        ahead = gate_s > s
        within = (gate_s - s) <= max_dist
        uncleared = self._gate_state == 0
        return ahead & within & uncleared

    @property
    def centerline(self):
        """The route's dense 3D centerline as a (N, 3) world-coordinate array
        (resampled every metre, starting at the car's position and ending at
        the goal's)."""
        return self._centerline

    @property
    def waypoints(self):
        """The route's waypoints (gates) as a (M, 3) world-coordinate array:
        a target every 10 m plus one at every graph node (the start and end
        always included)."""
        return self._waypoints

    @property
    def gate_states(self):
        """The gate state per waypoint as an (M,) int8 array: 0 = not crossed
        yet, 1 = crossed toward the goal (green), -1 = crossed away from it
        (red)."""
        return self._gate_state

    @property
    def gate_s(self):
        """The arc length (metres) along the route of each waypoint (gate) as
        an (M,) float array: 0 at the start, self.length at the end. The
        offline video replays the live gate-state logic (update_gates) from
        the recorded per-step progress using this."""
        return self._gate_s

    @property
    def road_half_widths(self):
        """The half-width (metres) of the road at every dense centerline point,
        as an (N,) float array - one value per point of ``centerline``, the
        widths :meth:`road_surface` widens the route by. Recorded with the
        episode (see data.collector) so a replay rebuilds the same road."""
        return self._half_width

    def next_waypoint(self, pos):
        """The waypoint nearest world position ``pos`` and the distance
        (metres) from ``pos`` to it, as a dict {"index", "waypoint",
        "distance"}; None when the route has no waypoints."""
        wps = self._waypoints
        if wps.shape[0] == 0:
            return None
        pos = np.asarray(pos, float)
        d = np.linalg.norm(wps - pos, axis=1)
        i = int(np.argmin(d))
        return {"index": i, "waypoint": wps[i].tolist(),
                "distance": float(d[i])}

    def attack_angle(self, pos, fwd, s=None):
        """The attack angle (degrees, signed) on the route centerline at the
        pose (world position ``pos``, heading ``fwd``): the angle from the
        route's direction at ``pos`` (tangent) to the heading, in the
        horizontal plane - 0 when aligned with the route, ±180 facing back
        along it, ±90 perpendicular (positive = rotated left of the route).
        ``s`` (the car's progress along the route, as already computed for this
        step) picks which stretch of the route the angle is measured against;
        without it, the nearest point decides. NaN when the route has no usable
        segment or the heading is degenerate.
        """
        t = self.tangent(pos, s)
        if t is None:
            return float("nan")
        f = np.asarray(fwd, float)
        n = float(np.linalg.norm(f))
        if n < 1e-9:
            return float("nan")
        f = f / n
        cross = float(t[0] * f[1] - t[1] * f[0])
        dot = float(t[0] * f[0] + t[1] * f[1])
        return float(np.degrees(np.arctan2(cross, dot)))

    def _centerline_arclength(self):
        """Cumulative arc length (metres) along the dense centerline, cached:
        the centerline is resampled every metre, so its index is nearly its arc
        length, but the exact array keeps the lookahead window the right size
        for a route whose samples were stitched or merged."""
        cached = getattr(self, "_centerline_s", None)
        if cached is None:
            seg = np.linalg.norm(np.diff(self._centerline, axis=0), axis=1)
            cached = np.concatenate(([0.0], np.cumsum(seg)))
            self._centerline_s = cached
        return cached


    @staticmethod
    def _arc_point(pts, cum, s):
        """The point (or points, when ``s`` is an array) ``s`` metres of arc along
        the polyline ``pts``, whose segment lengths accumulate in ``cum``: each
        ``s`` is clamped to the polyline's ends and interpolated between the
        samples around it. The result is always (len(s), dim)."""
        s = np.atleast_1d(np.clip(np.asarray(s, float), 0.0, float(cum[-1])))
        i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, pts.shape[0] - 2)
        seg = cum[i + 1] - cum[i]
        t = np.where(seg > 0.0, (s - cum[i]) / np.maximum(seg, 1e-9), 0.0)
        return pts[i] + t[:, None] * (pts[i + 1] - pts[i])
    def lookahead(self, speed_kph=None):
        """How far ahead of the car (metres) the route is read for the corner it
        has to slow for: LOOKAHEAD_MIN_M of slack plus the distance a car needs to
        brake from its speed down to the slowest speed the route ever asks for
        (IDEAL_SPEED_MIN_KPH) at BRAKE_ACCEL, capped at LOOKAHEAD_MAX_M. A bend
        further away than that cannot be reached too fast anyway, so the window
        only has to reach as far as the car can still get to it in time. The
        distance never falls below what a car at the ceiling (IDEAL_SPEED_MAX_KPH)
        would need: a window that shrank as the car slowed would drop the target
        back to the ceiling the moment the car had braked, asking it to speed up
        again on the approach to the corner it is slowing for. With no speed given
        the ceiling applies."""
        if speed_kph is None or math.isnan(float(speed_kph)):
            speed = IDEAL_SPEED_MAX_KPH
        else:
            speed = max(float(speed_kph), IDEAL_SPEED_MAX_KPH)
        v = max(0.0, speed) / 3.6
        floor = IDEAL_SPEED_MIN_KPH / 3.6
        brake_dist = max(0.0, (v * v - floor * floor) / (2.0 * BRAKE_ACCEL))
        return min(LOOKAHEAD_MAX_M, LOOKAHEAD_MIN_M + brake_dist)

    def _radius_fits(self, lo, hi):
        """(radii, signs) of the turn of the centerline at each metre of arc
        between arc lengths ``lo`` and ``hi``.

        Each metre's radius is fitted to the three centerline samples
        ``CORNER_READ_M`` metres apart on either side of it: three points on a
        circular arc give that arc's radius whatever their spacing, so a corner
        is read as itself instead of being averaged into the straight leading
        into it. The sign is +1 for a left (counter-clockwise) bend, -1 for a
        right one and 0 for a straight stretch or a stitch join, whose fitted
        radius is infinite. Empty arrays when the route has too few samples.
        """
        cl = self._centerline
        n = cl.shape[0]
        if n < 3:
            return np.empty(0), np.empty(0)
        cs = self._centerline_arclength()
        total = float(cs[-1])
        if total <= 0.0:
            return np.empty(0), np.empty(0)
        lo = min(max(float(lo), 0.0), total)
        hi = min(max(float(hi), lo), total)
        half = CORNER_READ_M / 2.0
        # one fit per metre of route, so the cost is bounded by the window
        # however densely the centerline happens to be sampled
        arcs = np.arange(lo, hi + 1e-9, 1.0)
        if arcs.size == 0:
            return np.empty(0), np.empty(0)
        idx = np.clip(np.searchsorted(cs, arcs, side="right") - 1, 0, n - 1)
        # near the route's ends the arc on one side is shorter than the fit asks
        # for; it still reads the corner from the part of the route that exists
        a = np.clip(np.searchsorted(cs, arcs - half, side="right") - 1, 0, n - 1)
        c = np.clip(np.searchsorted(cs, arcs + half, side="left"), 0, n - 1)
        ab = cl[idx] - cl[a]
        bc = cl[c] - cl[idx]
        ca = cl[a] - cl[c]
        cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
        # R = |AB| * |BC| * |CA| / (2 * |cross|): three points on a circular arc
        # give that arc's radius whatever their spacing, so a corner is read the
        # same way from a short or a long chord. A zero cross product is a
        # straight stretch (or a stitch join), which has no corner to slow for
        radii = np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) \
            * np.linalg.norm(ca, axis=1) / (2.0 * np.maximum(np.abs(cross), 1e-9))
        radii = np.where(np.abs(cross) <= 1e-9, math.inf, radii)
        return radii, np.sign(cross)

    def _centerline_at(self, s):
        """The dense centerline positions (3D) at the arc lengths ``s`` (a scalar
        or an array of metres)."""
        return self._arc_point(self._centerline, self._centerline_arclength(), s)

    def _heading_degrees(self, s):
        """The directions (degrees) the centerline points at each arc length in
        ``s``, read off the chord a metre on either side of it: on a circular arc
        that chord points along the tangent at exactly that arc length. Where the
        route ends and one side of the chord does not exist, the direction of the
        first or last segment is used. NaN for a degenerate (zero length) chord.
        """
        cl = self._centerline
        if cl is None or cl.shape[0] < 2:
            return np.full(np.size(s), float("nan"))
        cs = self._centerline_arclength()
        total = float(cs[-1])
        if total <= 0.0:
            return np.full(np.size(s), float("nan"))
        s = np.atleast_1d(np.asarray(s, float))
        a = self._centerline_at(s - 1.0)
        b = self._centerline_at(s + 1.0)
        start = s <= 0.0
        end = s >= total
        a = np.where(start[:, None], cl[0], a)
        b = np.where(start[:, None], cl[1], b)
        a = np.where(end[:, None], cl[-2], a)
        b = np.where(end[:, None], cl[-1], b)
        t = b - a
        headings = np.degrees(np.arctan2(t[:, 1], t[:, 0]))
        headings[np.linalg.norm(t[:, :2], axis=1) < 1e-9] = float("nan")
        return headings

    def turn_ahead(self, pos, span=TURN_AHEAD_M, s=None):
        """How much the route's heading actually turns over the ``span`` metres of
        centerline ahead of the car, in signed degrees (positive = a left turn),
        accumulated metre by metre so a turn wider than a half circle is counted
        whole and then stopped at 180. A corner the span only reaches part of is
        counted for that part, so a 90 deg turn never reads more than 90 deg
        however tight its radius is, and a straight reads 0. NaN when the route
        has no usable centerline. ``s`` is the car's progress along the route as
        already computed for this step; without it, the nearest centerline sample
        decides. This is the ``turn`` observation channel (see
        wrappers.route_channels).
        """
        if self._centerline is None or self._centerline.shape[0] < 3:
            return float("nan")
        if s is None or math.isnan(float(s)):
            s = self.progress(pos)
        span = float(span)
        if span <= 0.0:
            return 0.0
        cs = self._centerline_arclength()
        start = min(max(float(s), 0.0), float(cs[-1]))
        end = min(start + span, float(cs[-1]))
        if end <= start:
            return 0.0
        marks = np.linspace(start, end, int(math.ceil(end - start)) + 1)
        headings = self._heading_degrees(marks)
        if np.isnan(headings).any():
            return float("nan")
        delta = np.radians(np.diff(headings))
        turn = float(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))).sum())
        return float(min(180.0, max(-180.0, turn)))

    def ideal_speed(self, pos, speed_kph=None, s=None):
        """The speed (kph) the route asks for at the car's position: the slowest
        bend within the lookahead window (see :meth:`lookahead`), raised by the
        speed the car can get to it at. A bend ``d`` metres away whose corner speed
        is ``v`` asks for ``sqrt(v^2 + 2 * BRAKE_ACCEL * d)`` where the car is:
        one ahead of it, how fast the car can still be and brake down to the corner
        in time; one behind, how fast it could have gotten since driving that
        corner. Clamped to [IDEAL_SPEED_MIN_KPH, IDEAL_SPEED_MAX_KPH], so a
        straight reads as the ceiling and the hairpin the car is in as the floor,
        while the target ramps up and down with the distance to a bend instead of
        snapping when a bend enters or leaves the window. ``s`` is the car's
        progress along the route as already computed for this step (see
        progress_on_route); without it the nearest centerline sample decides.
        ``speed_kph`` only sets how far ahead the window reaches, not the answer:
        a car over the ceiling reads further ahead than one at it, while a slower
        one still reads the corners it is braking for. NaN when the route has no
        usable centerline.
        """
        cl = self._centerline
        if cl is None or cl.shape[0] < 3:
            return float("nan")
        if s is None or math.isnan(float(s)):
            s = self.progress(pos)
        s = float(s)
        span = self.lookahead(speed_kph)
        # behind the car the reach is fixed: past LOOKAHEAD_MAX_M a bend is far
        # enough back that even the slowest corner speed has tapered up to the
        # ceiling by the time the car gets there, so it cannot ask for less
        lo = max(0.0, s - LOOKAHEAD_MAX_M)
        radii, _ = self._radius_fits(lo, s + span)
        if radii.size == 0:
            return IDEAL_SPEED_MAX_KPH
        # metres of arc from the car to each fitted point: a bend that is further
        # away, in front or behind, constrains the speed less
        reach = np.abs((lo + np.arange(radii.size, dtype=float)) - s)
        fastest = CORNER_LAT_ACCEL * radii + 2.0 * BRAKE_ACCEL * reach
        best = float(np.min(fastest))
        if math.isinf(best):
            return IDEAL_SPEED_MAX_KPH
        return min(IDEAL_SPEED_MAX_KPH,
                   max(IDEAL_SPEED_MIN_KPH, math.sqrt(max(best, 0.0)) * 3.6))

    def tail(self, waypoint_index):
        """A new route starting at waypoint ``waypoint_index`` (0-based):
        the leading segment (the first ``waypoint_index`` waypoints) is
        dropped and the remaining tail is rebuilt as a standalone route -
        its start is the cut waypoint, and its progress, centerline and
        gates restart there (the dropped segment counts as already
        passed). Used by the env to skip the route's initial "align with
        the road" segment, which the game's pathfinding can plan backwards
        from the spawn (see ROUTE_SKIP_WAYPOINTS). None when the index is
        out of range or the cut is at the route end (no tail)."""
        if not 0 <= waypoint_index < self._waypoints.shape[0]:
            return None
        s = float(self._gate_s[waypoint_index])
        if s >= float(self._cum[-1]) - 1e-6:
            return None
        return self.sub_route(s, self.length)

    def sub_route(self, start_s, end_s):
        """The stretch of this route between two arc lengths, as a route of its
        own: ``start_s`` and ``end_s`` are metres of arc along this route, and the
        cut points are interpolated on the centerline, so the new route starts and
        ends exactly there. Its centerline, gates, road widths and length are the
        kept stretch's, so every route query works on it. None when the span is
        too short to be a route."""
        start_s = float(start_s)
        end_s = float(end_s)
        if not 0.0 <= start_s < end_s <= self.length:
            return None
        cl = self._centerline
        cum = self._centerline_arclength()
        # the centerline samples strictly between the two cuts
        i = int(np.searchsorted(cum, start_s, side="right"))
        j = int(np.searchsorted(cum, end_s, side="left"))
        i = min(max(i, 1), cl.shape[0] - 1)
        j = max(j, i)
        pts = np.vstack((self.point_at(start_s), cl[i:j],
                         self.point_at(end_s)))
        if pts.shape[0] < 2:
            return None
        last = cl.shape[0] - 1
        widths = np.concatenate((
            [self._half_width[min(i - 1, last)]],
            self._half_width[i:j],
            [self._half_width[min(j - 1, last)]],
        ))
        gate_s = self._gate_s
        keep = (gate_s >= start_s - 1e-6) & (gate_s <= end_s + 1e-6)
        return Route.from_geometry(self._nav, pts, self._waypoints[keep],
                                   gate_s[keep] - start_s, widths)

    def trim(self, min_length=ROUTE_MIN_LENGTH, max_cuts=3, folds=None):
        """The longest stretch of this route that does not run back over ground it
        has already driven, reached by cutting only from its ends.

        A route that folds once does not need a whole new search: each fold is a
        pair of stretches on the same ground, so it disappears as soon as the route
        stops where it doubles back (a cut at its end) or starts where the doubled
        stretch begins (a cut at its front). Each candidate cut is first tested
        against ``min_length`` - the cheap filter, since a cut leaving less than
        that is unusable however clean - and only then checked for folds, longest
        stretch first. Cuts repeat while folds remain. ``folds`` is the route's
        folds as already found by :meth:`overlaps` (recomputed when not given).
        None when no combination of end cuts leaves a fold-free stretch of at
        least ``min_length``."""
        route = self
        remaining = route.overlaps() if folds is None else folds
        for _ in range(max_cuts):
            if not remaining:
                break
            cuts = []
            for _a_start, a_end, b_start, _b_end in remaining:
                if b_start >= min_length:
                    cuts.append((b_start, 0.0, b_start))
                if route.length - a_end >= min_length:
                    cuts.append((route.length - a_end, a_end, route.length))
            cuts.sort(key=lambda cut: -cut[0])
            for _kept, s0, s1 in cuts:
                cut = route.sub_route(s0, s1)
                if cut is None:
                    continue
                found = cut.overlaps()
                if not found:
                    route, remaining = cut, found
                    break
            else:
                return None
        return route if route.length >= min_length and not remaining else None

    def extend(self, other):
        """This route followed by ``other``, as one route: the two dense
        polylines are joined end to end (``other`` starts where this one ends,
        since the legs come from consecutive pathfinding calls), and the
        centerline, waypoints/gates and length are recomputed from the joined
        polyline. Used by the env to grow a route that is too short by
        continuing the search from its destination (see BeamNGTechEnv._plan_route)."""
        pts = np.vstack((self._pts, other._pts))
        return Route.from_points(self._nav, self._pts[0], pts, other._pts[-1])


# the full navigraph, fetched once per (key) and kept in memory: the fetch is
# one tcom round trip, but per-step use is a vectorized in-memory op, so the
# network is fetched once and reused for every step and every wrapper
_NAVIGRAPH_CACHE = {}


def get_navigraph(bng, key="default", refresh=False):
    """The full navigraph (see :class:`Navigraph`), fetched once per ``key``
    and cached in memory. ``key`` distinguishes different networks (e.g. the
    level name); the same key reuses the cached fetch. ``refresh`` forces a
    refetch from the game (the cache entry is replaced), for a retry after a
    failed fetch or a stale graph. A disk cache can be layered on with
    ``Navigraph.save`` / ``Navigraph.load``."""
    nav = _NAVIGRAPH_CACHE.get(key)
    if nav is None or refresh:
        nav = Navigraph.from_beamng(bng)
        _NAVIGRAPH_CACHE[key] = nav
    return nav


# The game's in-game route planner parameters (see the game's
# core_groundMarkers.setPath / routePlanner and map.getPointToPointPath): a
# one-way direction penalty of 1e3 and a height bias of 4. Using the same
# parameters keeps the env's routes identical to the in-game navigation.
GAME_DIR_MULT = 1e3
GAME_WZ = 4

# Building the route of a recording switches the direction penalty off. The
# navigation default reroutes around roads the graph marks one-way, so a
# recording that drove the other way gets a loop around the block instead of the
# road the car took - a route that does not describe the recording. The graph
# search is still the game's; only the direction penalty differs.
RECORDING_DIR_MULT = 1.0


def _trim_to_span(pts, start, end):
    """The stretch of a planned node path that runs between ``start`` and ``end``.

    The game anchors a path at the graph node nearest the source, which can sit
    behind it, so a raw path sometimes starts by doubling back before heading to
    the goal. Keeping the nodes between the ones nearest the two ends drops that
    spur: the result is still the same graph path, just the part of it the route
    is meant to follow."""
    if len(pts) < 2:
        return list(pts)
    arr = np.asarray(pts, float)
    i = int(np.argmin(np.linalg.norm(arr - np.asarray(start, float),
                                            axis=1)))
    arr = arr[i:]
    j = int(np.argmin(np.linalg.norm(arr - np.asarray(end, float),
                                            axis=1)))
    return [tuple(p) for p in arr[:j + 1]]


def plan_route_game(bng, nav, start, end, dir_mult=GAME_DIR_MULT, wz=GAME_WZ):
    """Plan a route from world position ``start`` to ``end`` with the game's
    own pathfinding: a single ``QueueLuaCommandGE`` round trip runs the
    game's ``map.getPointToPointPath`` (the same function the in-game route
    planner and navigation use) and returns the planned node positions. The
    route is built from those positions (Route.from_points), so it follows
    exactly the road sections the in-game navigation would. ``dir_mult`` is the
    penalty the graph search puts on travelling a one-way road backwards; the
    game's navigation default (GAME_DIR_MULT) is used unless a caller wants the
    shortest road path regardless of direction. Returns a :class:`Route`, or
    None when the game finds no path."""
    from beamngpy.connection.comm_base import CommBase
    sx, sy, sz = (float(c) for c in start)
    ex, ey, ez = (float(c) for c in end)
    chunk = (
        "local p = map.getPointToPointPath("
        f"vec3({sx}, {sy}, {sz}), vec3({ex}, {ey}, {ez}), "
        f"nil, {dir_mult}, nil, nil, nil, {wz})\n"
        "if not p or #p == 0 then return '' end\n"
        "local nodes = map.getMap().nodes\n"
        "local out = {}\n"
        "for _, n in ipairs(p) do\n"
        "  if nodes[n] then\n"
        "    local q = nodes[n].pos\n"
        "    table.insert(out, string.format('%.6f,%.6f,%.6f',\n"
        "      q.x, q.y, q.z))\n"
        "  end\n"
        "end\n"
        "return table.concat(out, ';')\n"
    )
    resp = CommBase._send_recv(
        bng.connection, "QueueLuaCommandGE", chunk=chunk, resp=True)
    text = resp.get("resp", "")
    if not text:
        return None
    nodes = [tuple(float(v) for v in part.split(","))
             for part in text.split(";") if part]
    if not nodes:
        return None
    return Route.from_points(nav, start, _trim_to_span(nodes, start, end), end)


def recording_route(planner, positions, max_divergence=ROUTE_DIVERGENCE_MAX,
                    max_legs=ROUTE_LEG_LIMIT, min_leg_arc=ROUTE_MIN_LEG_ARC,
                    max_hops=ROUTE_HOP_LEG_LIMIT):
    """The route a recording was driven on, built only from routes ``planner``
    can generate (``planner(start, end) -> Route | None`` - the game's own
    pathfinding, see :func:`plan_route_game`).

    It starts as the single leg between the recording's first and last pose.
    Where that leg and the driving part company - the poses stray more than
    ``max_divergence`` metres from the leg, or the leg runs more than that far
    from the poses - the leg is split in two at the pose where they diverge and
    each half is planned as a route of its own, recursively, until the two agree
    everywhere. The route is never fitted to the car's path: every leg is a
    route the game can plan, and legs are only joined where the driving really
    diverges (:meth:`Route.extend`).

    The number of legs is deepened 1, 2, 4, ... up to ``max_legs``, so the
    recording gets the simplest chain that matches it: a route the game plans
    between two poses can loop around a one-way road, and the fewer the legs, the
    less of that looping ends up in the route. ``positions`` is the (N, 3)
    recorded poses. Returns a :class:`Route` that stays within ``max_divergence``
    of the recording in both directions - no recorded pose further from it, and
    no point of it further from the driving - or None when the game plans no
    route between the recording's ends, or no chain of at most ``max_legs`` legs
    is that close: a route the driving does not follow is worse than no route.
    When the splitting never converges, the recording is tried once more as a
    chain of hops spaced a fixed distance of arc apart (40, 20, 10 m and finally
    ``min_leg_arc``), which gets the game to route the short stretches of road
    the car took that a half-leg would not; that chain may run up to ``max_hops``
    legs.
    """
    pts = np.asarray(positions, float)
    if pts.shape[0] < 2:
        return None
    # how far along the recording each pose sits, so a split can be checked for
    # the road it leaves on each side rather than for the number of poses
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0),
                                                 axis=1))])
    # legs are planned per pair of poses, and the budgets below reuse them, so
    # each pair costs one game round trip
    planned = {}

    def plan(i0, i1):
        key = (i0, i1)
        if key not in planned:
            planned[key] = planner(pts[i0], pts[i1])
        return planned[key]

    def legs(i0, i1, budget):
        leg = plan(i0, i1)
        if leg is None:
            return None
        span = pts[i0:i1 + 1]
        inside = span[1:-1]
        # both ways: how far the poses sit from the leg, and how far the leg runs
        # away from the driving (the game can loop around a one-way road while
        # still passing close to every pose)
        pose_off = (float(polyline_distances(leg._pts, inside).max())
                    if inside.shape[0] else 0.0)
        route_off = float(polyline_distances(span, leg._pts).max())
        if max(pose_off, route_off) <= max_divergence:
            return [leg]
        if budget <= 1 or i1 - i0 < 2:
            # no legs left to spend, or no pose to split at
            return None
        if pose_off > max_divergence:
            # the pose the driving is furthest from this leg: splitting there
            # (rather than at the first pose over the line) keeps both halves
            # long, and long halves are the ones the game plans along the road
            # instead of looping around it
            j = i0 + 1 + int(np.argmax(polyline_distances(leg._pts, inside)))
        else:
            # the leg's own vertex furthest from the driving: split at the pose
            # the driving passes nearest to it, so each half is planned to the
            # place the car actually went
            far = leg._pts[int(np.argmax(polyline_distances(span, leg._pts)))]
            j = i0 + int(np.argmin(np.linalg.norm(span - far, axis=1)))
        # both halves need real road between their ends: the game plans nothing
        # for two poses that are effectively the same point, so a split that
        # shaves a stub off one end loses the whole chain
        lo = int(np.searchsorted(arc, arc[i0] + min_leg_arc))
        hi = int(np.searchsorted(arc, arc[i1] - min_leg_arc, side="right")) - 1
        if lo > hi:
            # this span is too short to split into two plausibly routed halves
            return None
        j = min(max(j, lo), hi)
        left = legs(i0, j, budget - 1)
        if left is None:
            return None
        right = legs(j, i1, max(1, budget - len(left)))
        if right is None:
            return None
        return left + right

    def accept(route):
        # the joined chain is checked as a whole: a leg that only matched on its
        # own can still leave a pose stranded once stitched, and vice versa
        if route is None:
            return None
        if (polyline_distances(route._pts, pts).max() <= max_divergence
                and polyline_distances(pts, route._pts).max() <= max_divergence):
            return route
        return None

    budgets = [b for b in (1, 2, 4, 8, 16, 32, 64) if b <= max_legs]
    if max_legs not in budgets:
        budgets.append(max_legs)
    for budget in budgets:
        joined = legs(0, pts.shape[0] - 1, budget)
        if joined:
            route = joined[0]
            for leg in joined[1:]:
                route = route.extend(leg)
            route = accept(route)
            if route is not None:
                return route

    # splitting at the worst pose can leave one half too short for the game to
    # plan anything along, losing the chain. Chopping the recording into hops of
    # a fixed length is the other way to get a chain of legs the game routes
    # along the road the car took: each hop is short enough that its path stays
    # on that road, and the hops are joined in the order they were driven. The
    # coarse spacing is tried first because it costs the fewest round trips and
    # the simplest route.
    for spacing in (40.0, 20.0, 10.0, min_leg_arc):
        if spacing < min_leg_arc:
            continue
        hops = [0]
        target = spacing
        for i, a in enumerate(arc[1:], 1):
            if a >= target:
                hops.append(i)
                target = a + spacing
        last = pts.shape[0] - 1
        # the last hop is whatever is left over, and a hop that short has no
        # road for the pathfinder to route between its ends: fold it back into
        # the previous hop instead of losing the whole chain
        if hops[-1] != last:
            while len(hops) > 1 and arc[hops[-1]] + min_leg_arc > arc[last]:
                hops.pop()
            hops.append(last)
        if len(hops) - 1 > max_hops:
            continue
        route = None
        for a, b in zip(hops, hops[1:]):
            leg = plan(a, b)
            if leg is None:
                break
            route = leg if route is None else route.extend(leg)
        route = accept(route)
        if route is not None:
            return route
    return None


def display_route_game(bng, goal, through=(), decal_distance=None,
                       decal_blend=None):
    """Show the route to world position ``goal`` in-game using the game's own
    navigation (``core_groundMarkers.setPath``): it plans from the player
    vehicle's current position (the env's spawn) with the game's parameters
    and renders the route as in-world ground decals that track the vehicle
    (shortening as it progresses, recalculating when it deviates).

    ``through``: world positions, in order, the displayed path is pinned to (the
    game's fixed nodes), so a stretch of road the game would not have pathfound
    onto by itself - the sections of a walked route, say - is shown as walked
    rather than as the road the game would have chosen to reach the goal.
    ``decal_distance``: how far ahead of the vehicle the arrow decals are drawn;
    the game's own default is 120 m, only a second or two of driving at speed.
    ``decal_blend``: how far of that stretch stays solid, the rest fading out;
    the game fades from 100 m by default, so asking for a longer stretch without
    moving the fade leaves it faint. A single ``QueueLuaCommandGE`` round trip;
    best-effort - a failure only means no in-game display, the env's own route is
    unaffected."""
    from beamngpy.connection.comm_base import CommBase
    gx, gy, gz = (float(c) for c in goal)
    chunk = ["if not core_groundMarkers then",
             "  extensions.load('core_groundMarkers')",
             "end"]
    if decal_distance:
        chunk.append(
            f"core_groundMarkers.decalDrawingDistance = {float(decal_distance)}")
    if decal_blend:
        chunk.append(
            f"core_groundMarkers.decalBlendEnd = {float(decal_blend)}")
    if len(through) > 1:
        wps = ", ".join(f"vec3({float(x)}, {float(y)}, {float(z)})"
                        for x, y, z in through)
        chunk.append(f"core_groundMarkers.setPath({{{wps}}}, "
                     f"{{dirMult = {GAME_DIR_MULT}, lockFixedNodes = true}})")
    else:
        chunk.append(f"core_groundMarkers.setPath({{vec3({gx}, {gy}, {gz})}}, "
                     f"{{dirMult = {GAME_DIR_MULT}}})")
    chunk.append("return true")
    CommBase._send_recv(
        bng.connection, "QueueLuaCommandGE", chunk="\n".join(chunk) + "\n",
        resp=True)
