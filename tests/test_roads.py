"""Pure-math tests for the road-network helpers (no game needed).

``RoadNetwork`` / ``nearby_road_edges`` filter a ``get_road_network`` result
to the roads within a horizontal limit of the car (including intersecting
roads, not just the one the car is on); ``roads_to_bev`` rasterizes them onto
a grid; ``car_grid_axes`` gives the world vectors for the grid axes.
"""
import math

import numpy as np
import pytest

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
    ROUTE_DIVERGENCE_MAX,
    ROUTE_MEMORY_AHEAD_M,
    ROUTE_MEMORY_BEHIND_M,
    ROUTE_PROGRESS_MAX_DIST,
    ROUTE_WALK_MAX_TURN_DEG,
    ROUTE_WALK_STRAIGHT_DEG,
    TRAVEL_ALIGN_MIN_KPH,
    TURN_AHEAD_M,
    WAYPOINT_DEBUG_MAX_DIST,
    WAYPOINT_MERGE_DIST,
)
from beamng_tech_env.core.obs import drift_from_state
from beamng_tech_env.core.roads import (
    Navigraph,
    RoadNetwork,
    RoadSurface,
    Route,
    _rasterize_centerline,
    _trim_to_span,
    car_grid_axes,
    display_route_game,
    nearby_road_edges,
    plan_route_game,
    polyline_distances,
    recording_route,
    road_edge_arrays,
    roads_to_bev,
    roadsensor_polylines,
    roadsensor_to_bev,
)


def straight_road(axis, width=6.0, lo=-50.0, hi=50.0, step=2.0, z=0.0):
    """A straight road along world ``axis`` ('x' or 'y'), centered on the
    other axis, at height ``z``, sampled every ``step`` metres."""
    edges = []
    v = lo
    while v <= hi:
        if axis == "x":
            left, mid, right = [v, width / 2, z], [v, 0, z], [v, -width / 2, z]
        else:
            left, mid, right = [width / 2, v, z], [0, v, z], [-width / 2, v, z]
        edges.append({"left": left, "middle": mid, "right": right})
        v += step
    return edges


def crossing_spec():
    """Two roads crossing at the origin (a plus intersection) plus a road far
    away that must be filtered out."""
    return {
        "road_x": {"drivability": "1", "edges": straight_road("x")},
        "road_y": {"drivability": "1", "edges": straight_road("y")},
        "far_road": {"drivability": "1",
                     "edges": straight_road("x", lo=100.0, hi=120.0)},
    }


def test_road_edge_arrays():
    left, mid, right = road_edge_arrays({"edges": straight_road("x", lo=0, hi=4)})
    assert left.shape == (3, 3) and mid.shape == (3, 3) and right.shape == (3, 3)
    # a road without edges gives empty arrays
    e, m, r = road_edge_arrays({"edges": []})
    assert e.shape == (0, 3) and m.shape == (0, 3) and r.shape == (0, 3)


def test_nearby_includes_intersecting_excludes_far():
    # the car sits on the intersection: both crossing roads are nearby (their
    # nodes reach into the limit), the far road is not
    near = nearby_road_edges(crossing_spec(), [0, 0, 0], limit_m=40.0)
    assert sorted(r["id"] for r in near) == ["road_x", "road_y"]
    # each nearby road carries its edge arrays and a per-section half-width
    for r in near:
        assert r["left"].shape == r["middle"].shape == r["right"].shape
        assert r["half_width"].shape == (r["middle"].shape[0],)
        assert np.allclose(r["half_width"], 3.0)  # width 6 -> half 3


def test_nearby_limit_is_horizontal():
    # a road 30 m away horizontally is within 40 m; the same road 50 m away
    # is not (the vertical offset is ignored)
    spec = {"r": {"edges": straight_road("x", lo=30.0, hi=40.0, width=4.0)}}
    assert len(nearby_road_edges(spec, [0, 0, 0], limit_m=40.0)) == 1
    spec = {"r": {"edges": straight_road("x", lo=50.0, hi=60.0, width=4.0)}}
    assert len(nearby_road_edges(spec, [0, 0, 0], limit_m=40.0)) == 0


def test_nearby_empty_when_no_road_close():
    spec = {"far": {"edges": straight_road("x", lo=100.0, hi=120.0)}}
    assert nearby_road_edges(spec, [0, 0, 0], limit_m=40.0) == []


def test_nearby_excludes_other_heights():
    # a road at the car's height is nearby; the same road 8 m up (an
    # overpass) is not
    spec = {"r": {"edges": straight_road("x", lo=10.0, hi=30.0, width=4.0)}}
    assert len(nearby_road_edges(spec, [0, 0, 0], limit_m=40.0)) == 1
    spec = {"r": {"edges": straight_road("x", lo=10.0, hi=30.0, width=4.0, z=8.0)}}
    assert len(nearby_road_edges(spec, [0, 0, 0], limit_m=40.0)) == 0


def _bev_cell(bev, wx, wy, range_m=LIDAR_MAX_DIST, n=BEV_N):
    """The BEV cell at world (wx, wy) for the default fwd=[1,0,0], left=[0,1,0]
    grid (wx = forward/row, wy = lateral; col 0 = the car's left = +wy,
    matching the LiDAR BEV)."""
    cell = 2.0 * range_m / n
    row = int((range_m - wx) / cell)
    col = int((range_m - wy) / cell)
    return bev[row, col]


def test_roads_to_bev_drivable_and_not():
    near = nearby_road_edges(crossing_spec(), [0, 0, 0], limit_m=40.0)
    bev = roads_to_bev(near, [0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                       fwd=[1, 0, 0], left=[0, 1, 0])
    assert bev.shape == (BEV_N, BEV_N)
    # on the road (the intersection center and along each arm) -> drivable
    assert _bev_cell(bev, 0, 0) == 1.0
    assert _bev_cell(bev, 10, 0) == 1.0    # along road_x
    assert _bev_cell(bev, 0, 10) == 1.0    # along road_y
    # off both roads -> not drivable
    assert _bev_cell(bev, 10, 10) == 0.0
    assert _bev_cell(bev, 30, 30) == 0.0


def test_roads_to_bev_no_roads():
    bev = roads_to_bev([], [0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST)
    assert bev.shape == (BEV_N, BEV_N)
    assert bev.sum() == 0.0


def test_rasterize_centerline_matches_bruteforce():
    # the stamp rasterizer paints exactly the cells whose center is within
    # the half-width of any centerline sample (the union of half-width disks)
    rng = np.random.default_rng(0)
    mids = rng.uniform(-45.0, 45.0, (200, 2))
    hws = rng.uniform(1.0, 6.0, 200)
    pos = np.array([0.0, 0.0, 0.0])
    fwd = np.array([1.0, 0.0, 0.0])
    left = np.array([0.0, 1.0, 0.0])
    bev = _rasterize_centerline(mids, hws, pos, BEV_N, LIDAR_MAX_DIST,
                                fwd, left)
    # brute-force reference: cell centers in world XY (grid convention:
    # row 0 = forward, col 0 = left)
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    dx = -LIDAR_MAX_DIST + (np.arange(BEV_N) + 0.5) * cell
    dy = LIDAR_MAX_DIST - (np.arange(BEV_N) + 0.5) * cell
    DX, DY = np.meshgrid(dx, dy)
    wx = pos[0] + DY * fwd[0] - DX * left[0]
    wy = pos[1] + DY * fwd[1] - DX * left[1]
    ref = np.zeros((BEV_N, BEV_N), bool)
    for i in range(mids.shape[0]):
        d2 = (wx - mids[i, 0]) ** 2 + (wy - mids[i, 1]) ** 2
        ref |= d2 <= hws[i] ** 2
    assert np.array_equal(bev > 0.5, ref)


def test_rasterize_centerline_empty():
    bev = _rasterize_centerline(np.empty((0, 2)), np.empty(0),
                                [0, 0, 0], BEV_N, LIDAR_MAX_DIST,
                                [1, 0, 0], [0, 1, 0])
    assert bev.shape == (BEV_N, BEV_N)
    assert bev.sum() == 0.0


# -- RoadsSensor (navigraph) functions --------------------------------------

def straight_reading(x0=-50.0, x1=50.0, width=8.0):
    """A synthetic RoadsSensor reading: a straight road along world X from
    x0 to x1, centered on Y=0, ``width`` metres wide (two navigraph nodes,
    the edge cubics carry the half-width)."""
    w = width / 2.0
    du = x1 - x0
    nan = float("nan")
    return {
        # the 4 navigraph nodes (only the first two are valid here; the
        # sensor sets trailing nodes to NaN when fewer than four exist)
        "xP0onCL": x0, "yP0onCL": 0.0, "zP0onCL": 0.0,
        "xP1onCL": x1, "yP1onCL": 0.0, "zP1onCL": 0.0,
        "xP2onCL": nan, "yP2onCL": nan, "zP2onCL": nan,
        "xP3onCL": nan, "yP3onCL": nan, "zP3onCL": nan,
        "uAofCL": 0.0, "uBofCL": du, "uCofCL": 0.0, "uDofCL": 0.0,
        "vAofCL": 0.0, "vBofCL": 0.0, "vCofCL": 0.0, "vDofCL": 0.0,
        "xStartCL": x0, "yStartCL": 0.0, "zStartCL": 0.0,
        "uAofLeftRE": 0.0, "uBofLeftRE": du, "uCofLeftRE": 0.0, "uDofLeftRE": 0.0,
        "vAofLeftRE": 0.0, "vBofLeftRE": 0.0, "vCofLeftRE": 0.0, "vDofLeftRE": 0.0,
        "xStartL": x0, "yStartL": w, "zStartL": 0.0,
        "uAofRightRE": 0.0, "uBofRightRE": du, "uCofRightRE": 0.0, "uDofRightRE": 0.0,
        "vAofRightRE": 0.0, "vBofRightRE": 0.0, "vCofRightRE": 0.0, "vDofRightRE": 0.0,
        "xStartR": x0, "yStartR": -w, "zStartR": 0.0,
    }


def test_roadsensor_polylines_straight():
    cl, le, re = roadsensor_polylines(straight_reading(), granularity=10)
    assert cl.shape == (11, 3) and le.shape == (11, 3) and re.shape == (11, 3)
    assert np.allclose(cl[0, :2], [-50.0, 0.0])
    assert np.allclose(cl[-1, :2], [50.0, 0.0])
    assert np.allclose(le[:, 1], 4.0)   # left edge at Y = +4
    assert np.allclose(re[:, 1], -4.0)  # right edge at Y = -4


def test_roadsensor_polylines_invalid():
    r = straight_reading()
    r["xP0onCL"] = float("nan")
    cl, le, re = roadsensor_polylines(r)
    assert cl.shape == (0, 3) and le.shape == (0, 3) and re.shape == (0, 3)


def test_roadsensor_to_bev_drivable_and_not():
    bev = roadsensor_to_bev(straight_reading(), [0, 0, 0],
                            n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0])
    assert bev.shape == (BEV_N, BEV_N)
    # on the road (center, along it, and within the 4 m half-width) -> drivable
    assert _bev_cell(bev, 0, 0) == 1.0
    assert _bev_cell(bev, 10, 0) == 1.0
    assert _bev_cell(bev, 0, 2) == 1.0
    # off the road (beyond the half-width, behind it, or far away) -> not
    assert _bev_cell(bev, 0, 10) == 0.0
    assert _bev_cell(bev, 0, -10) == 0.0
    assert _bev_cell(bev, 30, 30) == 0.0


def test_roadsensor_to_bev_no_road():
    r = straight_reading()
    r["xP0onCL"] = float("nan")
    bev = roadsensor_to_bev(r, [0, 0, 0])
    assert bev.sum() == 0.0


def test_roadsensor_to_bev_car_on_segment_behind_cubic():
    # regression: the centerline cubic only spans P1->P2 (ahead of the car);
    # the car sits on the P0->P1 segment. The node-polyline centerline must
    # cover it, so the car's own cell is drivable.
    r = {
        "xP0onCL": -5.0, "yP0onCL": 0.0, "zP0onCL": 0.0,
        "xP1onCL": 15.0, "yP1onCL": 0.0, "zP1onCL": 0.0,
        "xP2onCL": 35.0, "yP2onCL": 0.0, "zP2onCL": 0.0,
        "xP3onCL": 55.0, "yP3onCL": 0.0, "zP3onCL": 0.0,
        # edge cubics over P1->P2 giving a 4 m half-width
        "uAofLeftRE": 0.0, "uBofLeftRE": 20.0, "uCofLeftRE": 0.0, "uDofLeftRE": 0.0,
        "vAofLeftRE": 0.0, "vBofLeftRE": 0.0, "vCofLeftRE": 0.0, "vDofLeftRE": 0.0,
        "xStartL": 15.0, "yStartL": 4.0, "zStartL": 0.0,
        "uAofRightRE": 0.0, "uBofRightRE": 20.0, "uCofRightRE": 0.0, "uDofRightRE": 0.0,
        "vAofRightRE": 0.0, "vBofRightRE": 0.0, "vCofRightRE": 0.0, "vDofRightRE": 0.0,
        "xStartR": 15.0, "yStartR": -4.0, "zStartR": 0.0,
    }
    bev = roadsensor_to_bev(r, [0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0])
    # the car (at the origin, on the P0->P1 segment) is on the road
    assert _bev_cell(bev, 0, 0) == 1.0
    # and the road continues ahead
    assert _bev_cell(bev, 10, 0) == 1.0
    assert _bev_cell(bev, 30, 0) == 1.0
    # off the road laterally
    assert _bev_cell(bev, 0, 10) == 0.0


# -- RoadNetwork (the cached, vectorized view) -----------------------------

def test_road_network_matches_function():
    # RoadNetwork.nearby is the vectorized nearby_road_edges: same roads,
    # same arrays
    spec = crossing_spec()
    fn = nearby_road_edges(spec, [0, 0, 0], limit_m=40.0)
    near = RoadNetwork(spec).nearby([0, 0, 0], limit_m=40.0)
    assert sorted(r["id"] for r in near) == sorted(r["id"] for r in fn)
    for a, b in zip(sorted(near, key=lambda r: r["id"]),
                    sorted(fn, key=lambda r: r["id"])):
        assert np.array_equal(a["middle"], b["middle"])
        assert np.allclose(a["half_width"], b["half_width"])


def test_road_network_nearby_limit():
    spec = {"r": {"edges": straight_road("x", lo=30.0, hi=40.0, width=4.0)}}
    assert len(RoadNetwork(spec).nearby([0, 0, 0], limit_m=40.0)) == 1
    spec = {"r": {"edges": straight_road("x", lo=50.0, hi=60.0, width=4.0)}}
    assert len(RoadNetwork(spec).nearby([0, 0, 0], limit_m=40.0)) == 0


def test_road_network_empty():
    rn = RoadNetwork({})
    assert rn.nearby([0, 0, 0]) == []
    assert roads_to_bev(rn.nearby([0, 0, 0]), [0, 0, 0]).sum() == 0.0


# -- car_grid_axes (the road BEV's world axes) ------------------------------

def _state(vel=(10.0, 0.0, 0.0), dirv=(1.0, 0.0, 0.0)):
    return {"pos": [0.0, 0.0, 0.0], "vel": list(vel), "dir": list(dirv),
            "up": [0.0, 0.0, 1.0]}


def test_car_grid_axes_slow_keeps_heading():
    # slow with no slip (velocity along the heading): the drift angle is 0,
    # so the grid stays aligned with the car's heading
    fwd, left = car_grid_axes(_state(vel=(1.0, 0.0, 0.0)))  # 3.6 kph
    assert np.allclose(fwd, [1.0, 0.0, 0.0])
    assert np.allclose(left, [0.0, 1.0, 0.0])


def test_car_grid_axes_slow_partial_alignment():
    # slow drift: the drift angle is already scaled below DRIFT_ANGLE_SPEED_KPH,
    # then the BEV rotation damps it by airSpeed / TRAVEL_ALIGN_MIN_KPH
    th = np.deg2rad(-30.0)
    vel = tuple(1.0 * c for c in (np.cos(th), np.sin(th), 0.0))  # 3.6 kph
    speed_kph = float(np.linalg.norm(vel) * 3.6)
    drift = drift_from_state(_state(vel=vel))
    rot = np.deg2rad(drift["angle"] * speed_kph / TRAVEL_ALIGN_MIN_KPH)
    fwd, left = car_grid_axes(_state(vel=vel))
    dirv = np.array([1.0, 0.0, 0.0])
    leftv = np.array([0.0, 1.0, 0.0])
    assert np.allclose(fwd, np.cos(rot) * dirv + np.sin(rot) * leftv)


def test_car_grid_axes_reversing_in_reverse_gear_keeps_heading():
    # moving backwards in gear -1: the rotation is 0, so the grid stays
    # aligned with the car's heading (not the backward direction)
    th = np.deg2rad(210.0)  # backwards with a 30 deg slip
    vel = tuple(10.0 * c for c in (np.cos(th), np.sin(th), 0.0))
    fwd, left = car_grid_axes(_state(vel=vel), gear=-1)
    assert np.allclose(fwd, [1.0, 0.0, 0.0])
    assert np.allclose(left, [0.0, 1.0, 0.0])


def test_car_grid_axes_reversing_other_gear_aligns():
    # moving backwards in a forward gear (e.g. rolling back in 1st): the
    # alignment is kept (the full drift angle at this speed)
    th = np.deg2rad(210.0)
    vel = tuple(10.0 * c for c in (np.cos(th), np.sin(th), 0.0))
    drift = drift_from_state(_state(vel=vel))
    rot = np.deg2rad(drift["angle"])
    fwd, left = car_grid_axes(_state(vel=vel), gear=1)
    dirv = np.array([1.0, 0.0, 0.0])
    leftv = np.array([0.0, 1.0, 0.0])
    assert np.allclose(fwd, np.cos(rot) * dirv + np.sin(rot) * leftv)


def test_car_grid_axes_drift_aligns_with_travel():
    # drifting at speed: the grid "up" is the horizontal travel direction
    th = np.deg2rad(-30.0)
    vel = tuple(10.0 * c for c in (np.cos(th), np.sin(th), 0.0))
    fwd, left = car_grid_axes(_state(vel=vel))
    assert np.allclose(fwd, np.array(vel) / np.linalg.norm(vel))
    assert np.allclose(left, np.cross([0.0, 0.0, 1.0], fwd))


def test_car_grid_axes_explicit_angle_wins():
    # a caller-supplied rotation (the rig's cached per-step angle, frozen to
    # the previous step's on a damaged step) overrides the one the pose gives
    fwd, left = car_grid_axes(_state(vel=(10.0, 0.0, 0.0)), gear=3, angle=90.0)
    assert np.allclose(fwd, [0.0, 1.0, 0.0])
    assert np.allclose(left, [-1.0, 0.0, 0.0])


# -- Navigraph (the full cached network) ------------------------------------

def _navigraph_data(segments, normals=None):
    """Synthetic full-navigraph data from a list of segments. Each segment
    is (a, b, hw) (a, b are (x, y, z) endpoints, hw the half-width), or
    (a, b, hw, name_a, name_b) to name the endpoints explicitly (so adjacent
    segments can share a node and connect), or (a, b, hw, name_a, name_b,
    one_way) to mark the edge one-way (a -> b the allowed direction). Each
    segment is one undirected edge: one data table (eId, len, oneWay,
    inNode/outNode, inPos/outPos) stored in both directions, as the real
    navigraph's graphpath bidiEdge does. ``normals``: an optional dict node
    -> (x, y, z) surface normal (the real navigraph carries one per node;
    absent here unless given, so the flat normal is the fallback)."""
    graph, coords, widths = {}, {}, {}
    for i, seg in enumerate(segments):
        a, b, hw = seg[0], seg[1], seg[2]
        # a half-width can be given per end, for a road that tapers
        ha, hb = hw if isinstance(hw, (tuple, list)) else (hw, hw)
        if len(seg) >= 5:
            na, nb = seg[3], seg[4]
        else:
            na, nb = f"n{i}a", f"n{i}b"
        one_way = bool(seg[5]) if len(seg) >= 6 else False
        coords[na] = list(a)
        coords[nb] = list(b)
        widths[na] = ha
        widths[nb] = hb
        e = {"eId": i, "inNode": na, "outNode": nb,
            "len": float(np.linalg.norm(np.asarray(b, float)
                                        - np.asarray(a, float))),
            "oneWay": one_way,
            "inPos": {"x": a[0], "y": a[1], "z": a[2]},
            "outPos": {"x": b[0], "y": b[1], "z": b[2]},
            "inRadius": ha, "outRadius": hb}
        graph.setdefault(na, {})[nb] = e
        graph.setdefault(nb, {})[na] = e
    data = {"graph": graph, "coords": coords, "widths": widths}
    if normals is not None:
        data["normals"] = normals
    return data


def test_navigraph_build_dedupes():
    # each segment appears in both directions (same eId): it dedupes to one
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    assert nav.num_segments == 1
    assert np.allclose(nav.a[0][:2], (-50.0, 0.0))
    assert np.allclose(nav.b[0][:2], (50.0, 0.0))
    assert nav.max_hw == 4.0


def test_navigraph_route_pins():
    # route_pins cuts the network into the positions a route pin can be dropped
    # on: every segment longer than PIN_MIN_SEGMENT sampled every PIN_SPACING
    # metres along its centerline, and nothing at all on a stub too short to
    # carry a pin
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (104, 0, 0), 4.0, "B", "C")]))
    pins = nav.route_pins()
    assert pins.shape == (5, 3)
    assert np.allclose(pins[:, 0], [0.0, 25.0, 50.0, 75.0, 100.0])
    assert np.allclose(pins[:, 1], 0.0)
    assert nav._pin_off[-1] == pytest.approx(100.0)
    assert nav._pin_len[0] == pytest.approx(100.0)
    # a pin faces along the segment it sits on
    assert np.allclose(nav._pin_dir[0], [1.0, 0.0, 0.0])
    # cached: a second call returns the same array
    assert nav.route_pins() is pins
    # an empty network has no pins
    assert Navigraph(_navigraph_data([])).route_pins().shape == (0, 3)


def test_navigraph_pin_road_distances():
    # a pin's road distance is its segment endpoint's Dijkstra distance plus
    # how far along the segment it sits; a pin on a segment the start cannot
    # reach is unreachable
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((0, 50, 0), (100, 50, 0), 4.0, "C", "D")]))
    dist = nav.pin_road_distances((0, 0, 0))
    reachable = np.isfinite(dist)
    assert reachable.sum() == 5
    assert np.allclose(dist[reachable], [0.0, 25.0, 50.0, 75.0, 100.0])
    assert np.all(np.isinf(dist[~reachable]))
    # measured from the far end, the same pins are just as far
    assert np.allclose(nav.pin_road_distances((100, 0, 0))[reachable],
                       [100.0, 75.0, 50.0, 25.0, 0.0])


def _grid_nav(n=8, block=50.0):
    """A grid of roads with a junction at every intersection: n by n nodes,
    joined east-west and north-south, every block ``block`` metres long."""
    segs = []
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                segs.append(((i * block, j * block, 0.0),
                            ((i + 1) * block, j * block, 0.0), 4.0,
                            f"n{i},{j}", f"n{i + 1},{j}"))
            if j + 1 < n:
                segs.append(((i * block, j * block, 0.0),
                            (i * block, (j + 1) * block, 0.0), 4.0,
                            f"n{i},{j}", f"n{i},{j + 1}"))
    return Navigraph(_navigraph_data(segs))


def test_walk_route_turns_at_every_junction():
    nav = _grid_nav()
    path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(7))
    # the walk keeps going until it has the requested length of road under it
    assert arc[-1] >= 1800.0
    assert len(path) == len(arc)
    # every step after the first is a left or a right turn: while a turn is open
    # the walk never carries straight on, and it never doubles back on itself
    for i in range(2, len(path)):
        a = np.subtract(path[i - 1], path[i - 2])
        b = np.subtract(path[i], path[i - 1])
        angle = abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0],
                                           a[0] * b[0] + a[1] * b[1])))
        assert ROUTE_WALK_STRAIGHT_DEG <= angle <= ROUTE_WALK_MAX_TURN_DEG
    # the arc length only grows, and no road is walked twice
    assert all(arc[i] < arc[i + 1] for i in range(len(arc) - 1))
    edges = {tuple(sorted((tuple(p), tuple(q))))
            for p, q in zip(path, path[1:])}
    assert len(edges) == len(path) - 1
    # each section is one block of the grid
    assert arc[1] == pytest.approx(50.0)


def test_walk_route_carries_on_when_no_turn_is_open():
    # a road built from short sections end to end: at every node along it the
    # only road still open is the one straight on, and the walk takes it instead
    # of stopping at the first junction
    nav = Navigraph(_navigraph_data([
        ((i * 25.0, 0.0, 0.0), ((i + 1) * 25.0, 0.0, 0.0), 4.0,
         f"r{i}", f"r{i + 1}") for i in range(8)]))
    path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(3))
    assert arc[-1] == pytest.approx(200.0)
    assert len(path) == 9
    assert all(abs(p[1]) < 1e-9 for p in path)


def test_walk_route_stops_at_a_dead_end():
    # a road ending at a crossroads with a spur: whichever way the walk goes it
    # then has nowhere left, so it backtracks and ends short of the target rather
    # than walking back along a road it has already walked
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (200, 0, 0), 4.0, "B", "C"),
        ((100, 0, 0), (100, 100, 0), 4.0, "B", "D")]))
    path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(1))
    assert arc[-1] == pytest.approx(200.0)
    assert len(path) == 3
    # the walk reaches the end of one of the two arms: the straight-on one is a
    # road it can go on along, so it is tried before the dead-end spur
    assert tuple(path[2]) in ((200.0, 0.0, 0.0), (100.0, 100.0, 0.0))


def test_walk_route_follows_one_way_roads():
    # A -> B is one-way, so from B the walk cannot take it back
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B", True),
        ((100, 0, 0), (100, 100, 0), 4.0, "B", "C")]))
    path, _arc = nav.walk_route((100, 0, 0), 500.0, rng=np.random.default_rng(2))
    assert all(tuple(p) != (0.0, 0.0, 0.0) for p in path)


def _two_parallel_roads(gap=12.0):
    """Two roads running side by side ``gap`` metres apart, each built from five
    sections end to end, with nothing between them."""
    segs = []
    for row, y in (("a", 0.0), ("b", gap)):
        for i in range(5):
            segs.append(((i * 25.0, y, 0.0), ((i + 1) * 25.0, y, 0.0), 4.0,
                         f"{row}{i}", f"{row}{i + 1}"))
    return segs


def test_walk_route_skips_a_diagonal_between_parallel_roads():
    # the graph links the two carriageways of a divided road straight across the
    # median between them: the diagonal is the only connection, so a walk that
    # takes it ends up on a road the car has no way to reach
    nav = Navigraph(_navigraph_data(
        _two_parallel_roads() + [((50, 0, 0), (75, 12, 0), 4.0, "a2", "b3")]))
    path, _arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(4))
    assert all(abs(p[1]) < 1e-9 for p in path)
    # the edge is a diagonal from either end, so a walk reaching it from the far
    # side skips it too
    coords, indptr, indices = (nav._route_coords, nav._route_csr_indptr,
                               nav._route_csr_indices)
    assert nav._is_unreachable_link(coords, indptr, indices, 2, 9, (2, 9))
    assert nav._is_unreachable_link(coords, indptr, indices, 9, 2, (2, 9))


def test_walk_route_skips_a_link_square_across_parallel_roads():
    # the shortest rung of all: a link joining two roads running side by side square
    # on. Nothing drives along it, so taking it drops the walk from one carriageway
    # onto the other
    nav = Navigraph(_navigraph_data(
        _two_parallel_roads() + [((50, 0, 0), (50, 12, 0), 4.0, "a2", "b2")]))
    path, _arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(4))
    assert all(abs(p[1]) < 1e-9 for p in path)


def test_walk_route_keeps_a_road_crossing_another():
    # a road that runs on past the two parallel roads it meets is a crossing road,
    # not the gap between them: it has an arm in line with the link at both ends, so
    # the walk is free to use it
    nav = Navigraph(_navigraph_data(
        _two_parallel_roads() + [
            ((50, -20, 0), (50, 0, 0), 4.0, "c0", "a2"),
            ((50, 0, 0), (50, 12, 0), 4.0, "a2", "b2"),
            ((50, 12, 0), (50, 32, 0), 4.0, "b2", "c1")]))
    path, _arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(4))
    assert any(p[1] > 0.0 for p in path)


def test_walk_route_skips_a_link_crossing_a_road():
    # a link laid over a road it never meets: the graph has no node where they cross,
    # so there is no junction to turn through and nothing to drive on
    nav = Navigraph(_navigraph_data(
        _two_parallel_roads() + [((25, 0, 0), (75, 30, 0), 4.0, "a1", "far")]))
    path, _arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(4))
    assert all(abs(p[1]) < 1e-9 for p in path)


def test_walk_route_keeps_a_diagonal_spur():
    # a road branching off at an angle is a turn, not a link between roads
    # running side by side: the branch ends where it meets the road, so there is
    # no second road there for the walk to be dropped onto
    nav = Navigraph(_navigraph_data(
        _two_parallel_roads() + [((50, 0, 0), (65, 12, 0), 4.0, "a2", "spur")]))
    path, _arc = nav.walk_route((65, 12, 0), 500.0, rng=np.random.default_rng(4))
    assert tuple(path[0]) == (65.0, 12.0, 0.0)
    assert any(abs(p[1]) < 1e-9 for p in path)


def test_walk_route_skips_a_u_turn():
    # the spur points back along the road the walk came in on: taking it would be a
    # U-turn rather than a left or a right turn, so the walk never steps onto it
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (100, 100, 0), 4.0, "B", "C"),
        ((100, 0, 0), (-10, 1, 0), 4.0, "B", "back")]))
    path, _arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(5))
    assert tuple(path[0]) == (0.0, 0.0, 0.0)
    assert (-10.0, 1.0, 0.0) not in [tuple(p) for p in path]


def test_walk_route_walks_a_curving_road_whole():
    # a road that bends at every section is still one road: the walk carries on
    # along it rather than reading each bend as a link to somewhere else
    segs = []
    x, y, heading = 0.0, 0.0, 0.0
    for i in range(12):
        nx = x + 20.0 * math.cos(heading)
        ny = y + 20.0 * math.sin(heading)
        segs.append(((x, y, 0.0), (nx, ny, 0.0), 4.0, f"c{i}", f"c{i + 1}"))
        x, y, heading = nx, ny, heading + math.radians(20.0)
    nav = Navigraph(_navigraph_data(segs))
    _path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(6))
    assert arc[-1] == pytest.approx(240.0)


def test_walk_route_skips_a_turn_with_no_room_for_it():
    # a 90 degree turn onto a three metre stub is a corner cut into too little
    # road to drive, so the walk never takes it and stops at the junction
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (100, 3, 0), 4.0, "B", "stub")]))
    path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(7))
    assert (100.0, 3.0, 0.0) not in [tuple(p) for p in path]
    assert arc[-1] == pytest.approx(100.0)


def test_walk_route_takes_a_turn_with_room_for_it():
    # the same stub, long enough for the turn to fit in, is a road the walk takes
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (100, 20, 0), 4.0, "B", "stub")]))
    path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(7))
    assert (100.0, 20.0, 0.0) in [tuple(p) for p in path]
    assert arc[-1] == pytest.approx(120.0)


def test_walk_route_never_crosses_its_own_path():
    # the spur off the corner runs over the road the walk already drove. A node of
    # the network sits next to the crossing, so the graph reads it as a joined road
    # rather than a link laid over one, but the walk still will not fold its route
    # back over ground it has driven
    nav = Navigraph(_navigraph_data([
        ((-100, 0, 0), (100, 0, 0), 4.0, "A", "B"),
        ((100, 0, 0), (100, 100, 0), 4.0, "B", "C"),
        ((100, 100, 0), (0, 100, 0), 4.0, "C", "D"),
        ((0, 100, 0), (50, -80, 0), 4.0, "D", "E"),
        ((28, 2, 0), (28, 60, 0), 4.0, "F", "G")]))
    path, arc = nav.walk_route((-100, 0, 0), 1800.0, rng=np.random.default_rng(8))
    assert (50.0, -80.0, 0.0) not in [tuple(p) for p in path]
    assert arc[-1] == pytest.approx(400.0)


def test_walk_route_on_an_empty_network():
    nav = Navigraph(_navigraph_data([]))
    path, arc = nav.walk_route((0, 0, 0), 1800.0, rng=np.random.default_rng(0))
    assert path == [(0.0, 0.0, 0.0)]
    assert arc == [0.0]


def _street_alongside_a_road():
    """A road with a street running side by side with it, joined to it only by a
    link laid square across the gap between the two."""
    segs = [((i * 25.0, 0.0, 0.0), ((i + 1) * 25.0, 0.0, 0.0), 4.0,
             f"m{i}", f"m{i + 1}") for i in range(30)]
    segs += [((40.0 + i * 20.0, 20.0, 0.0), (60.0 + i * 20.0, 20.0, 0.0), 4.0,
              f"s{i}", f"s{i + 1}") for i in range(3)]
    segs.append(((60.0, 0.0, 0.0), (60.0, 20.0, 0.0), 4.0, "m2", "s1"))
    return segs


def test_walk_route_gives_up_on_a_road_it_cannot_reach():
    # the street runs parallel to the road and is joined to it only by the link
    # across the gap, which is not a road: a walk starting on it can cover nothing
    # but the street itself, so it comes back short instead of crossing onto the
    # road alongside
    nav = Navigraph(_navigraph_data(_street_alongside_a_road()))
    path, arc = nav.walk_route((60.0, 20.0, 0.0), 1800.0,
                               rng=np.random.default_rng(3))
    assert arc[-1] == pytest.approx(40.0)
    assert all(p[1] > 10.0 for p in path)
    # the road the street cannot reach is still walkable from its own spawn
    assert nav.walk_route((0.0, 0.0, 0.0), 1800.0,
                          rng=np.random.default_rng(3))[1][-1] > 0.0


def test_walkable_pins_drop_a_spawn_with_no_road_to_walk():
    nav = Navigraph(_navigraph_data(_street_alongside_a_road()))
    pins = nav.route_pins()
    usable = set(nav.walkable_pin_indices(min_metres=200.0).tolist())
    on_street = {i for i, p in enumerate(pins) if p[1] > 10.0}
    on_road = {i for i, p in enumerate(pins) if p[1] < 10.0}
    assert on_street and on_road
    assert not on_street & usable
    assert on_road <= usable


def test_navigraph_world_span_and_normalize():
    # world_span is the per-axis span of the network (the segment endpoints
    # extended by the max half-width), parsed once and cached;
    # normalize_world maps it to [-1, 1] (positions centered, displacements
    # scale-only)
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    lo, hi = nav.world_span()
    assert np.allclose(lo, [-54.0, -4.0, -4.0])
    assert np.allclose(hi, [54.0, 4.0, 4.0])
    # cached: repeat calls return the same arrays
    lo2, hi2 = nav.world_span()
    assert lo2 is lo
    assert hi2 is hi
    # the network center maps to 0, the span edges to ±1
    assert nav.normalize_world((0.0, 0.0, 0.0)) == \
        pytest.approx([0.0, 0.0, 0.0])
    assert nav.normalize_world((54.0, 4.0, 4.0)) == \
        pytest.approx([1.0, 1.0, 1.0])
    assert nav.normalize_world((-54.0, -4.0, -4.0)) == \
        pytest.approx([-1.0, -1.0, -1.0])
    # off the network: clamped to the edges
    assert nav.normalize_world((100.0, 0.0, 0.0)) == \
        pytest.approx([1.0, 0.0, 0.0])
    # a displacement (center=False): the scale only, no centering
    assert nav.normalize_world((54.0, 0.0, 0.0), center=False) == \
        pytest.approx([1.0, 0.0, 0.0])
    assert nav.normalize_world((-54.0, 0.0, 0.0), center=False) == \
        pytest.approx([-1.0, 0.0, 0.0])
    # an empty network: no span, all NaN
    empty = Navigraph(_navigraph_data([]))
    assert empty.world_span() is None
    assert all(np.isnan(v) for v in empty.normalize_world((0.0, 0.0, 0.0)))


def test_navigraph_to_bev():
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    bev = nav.to_bev([0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                     fwd=[1, 0, 0], left=[0, 1, 0])
    assert bev.shape == (BEV_N, BEV_N)
    # the car (at the origin, on the road) is drivable; off the road is not
    assert _bev_cell(bev, 0, 0) == 1.0
    assert _bev_cell(bev, 10, 0) == 1.0
    assert _bev_cell(bev, 0, 2) == 1.0
    assert _bev_cell(bev, 0, 10) == 0.0
    assert _bev_cell(bev, 0, -10) == 0.0


def test_navigraph_to_bev_height():
    # a flat road under the car: the road cells encode the middle of the
    # range (the road is at the car's height), off-road cells are 0
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    bev = nav.to_bev_height([0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0])
    assert bev.shape == (BEV_N, BEV_N)
    assert np.all((bev >= 0.0) & (bev <= 255.0))
    assert _bev_cell(bev, 0, 0) == 127.5
    assert _bev_cell(bev, 10, 0) == 127.5
    assert _bev_cell(bev, 0, 10) == 0.0
    # a road 10 m above the car encodes 127.5 + 10/20 * 127.5 = 191.25 (the
    # default z_tol is the 20 m span, so other levels within it appear)
    nav = Navigraph(_navigraph_data([((-50, 0, 10), (50, 0, 10), 4.0)]))
    bev = nav.to_bev_height([0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0])
    assert _bev_cell(bev, 0, 0) == 191.25
    # a road 10 m below encodes 127.5 - 10/20 * 127.5 = 63.75
    nav = Navigraph(_navigraph_data([((-50, 0, -10), (50, 0, -10), 4.0)]))
    bev = nav.to_bev_height([0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0])
    assert _bev_cell(bev, 0, 0) == 63.75
    # beyond the span the encoding clamps (forced in with a wider z_tol):
    # 25 m below is the 0 floor, 25 m above the 255 ceiling
    nav = Navigraph(_navigraph_data([((-50, 0, -25), (50, 0, -25), 4.0)]))
    bev = nav.to_bev_height([0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0], z_tol=30.0)
    assert _bev_cell(bev, 0, 0) == 0.0
    nav = Navigraph(_navigraph_data([((-50, 0, 25), (50, 0, 25), 4.0)]))
    bev = nav.to_bev_height([0, 0, 0], n=BEV_N, range_m=LIDAR_MAX_DIST,
                            fwd=[1, 0, 0], left=[0, 1, 0], z_tol=30.0)
    assert _bev_cell(bev, 0, 0) == 255.0
    # no road near: all zeros
    nav = Navigraph(_navigraph_data([((100, 0, 0), (120, 0, 0), 4.0)]))
    assert nav.to_bev_height([0, 0, 0]).sum() == 0.0


def test_navigraph_nearby_sloped_road_no_dead_zone():
    # A long slanted segment (z rises 0 -> 20 over y -50 -> 50). The car is on
    # it at y=20 (z=14). The segment's endpoint/midpoint z samples (0, 20, 10)
    # are all more than z_tol=3 from the car's z=14, so the old endpoint/midpoint
    # z gate dropped the segment (a dead zone on a long grade); the near-point z
    # gate keeps it (the road under the car is at the car's height).
    nav = Navigraph(_navigraph_data([((0, -50, 0), (0, 50, 20), 4.0)]))
    car = [0.0, 20.0, 14.0]   # on the segment (z at y=20 is 14)
    assert nav.nearby(car).any()
    bev = nav.to_bev(car, n=BEV_N, range_m=LIDAR_MAX_DIST,
                     fwd=[1, 0, 0], left=[0, 1, 0])
    assert _bev_cell(bev, 0, 0) == 1.0


def test_navigraph_surface_outlines():
    # a straight road along X, half-width 4, car at the origin; fwd=[1,0,0]
    # (row = forward), left=[0,1,0] (col = left = +Y). The road spans Y in
    # [-4, 4] -> col in [(40-4)/cell, (40+4)/cell]
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    outlines = nav.surface_outlines([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    # one (outline, active) tuple per edge (left edge, then right edge); the
    # single road is the surface the car is on -> both edges are active
    assert len(outlines) == 2
    (left_edge, left_active), (right_edge, right_active) = outlines
    assert left_active and right_active
    assert np.allclose(left_edge[:, 1], (LIDAR_MAX_DIST - 4.0) / cell)
    assert np.allclose(right_edge[:, 1], (LIDAR_MAX_DIST + 4.0) / cell)
    # the road extends past the BEV range both ways: rows clip to the grid
    assert left_edge[:, 0].min() == 0.0 and left_edge[:, 0].max() == BEV_N
    # the outline matches the rasterization: just inside is drivable, just
    # outside is not
    bev = nav.to_bev([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    assert bev[BEV_N // 2, int((LIDAR_MAX_DIST - 3.0) / cell)] == 1.0
    assert bev[BEV_N // 2, int((LIDAR_MAX_DIST - 5.0) / cell)] == 0.0
    # a road outside the range alters no BEV cell -> no outlines
    nav = Navigraph(_navigraph_data([((100, 0, 0), (120, 0, 0), 4.0)]))
    assert nav.surface_outlines([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0]) == []


def test_navigraph_surface_outlines_closest_surface():
    # two parallel roads along X (the car's road at Y=0, another at Y=20),
    # the car on the first: only the car's road is the closest surface, so
    # its edges are active and the parallel road's are not
    nav = Navigraph(_navigraph_data([
        ((-50, 0, 0), (50, 0, 0), 4.0),    # the car's road
        ((-50, 20, 0), (50, 20, 0), 4.0),  # a parallel road, 20 m away
    ]))
    outlines = nav.surface_outlines([0, 0, 0], fwd=[1, 0, 0], left=[0, 1, 0])
    assert len(outlines) == 4
    actives = [active for _, active in outlines]
    assert actives[:2] == [True, True]     # the car's road
    assert actives[2:] == [False, False]   # the parallel road


def test_navigraph_surface_outlines_fork_one_surface():
    # a Y fork: the stem (0,0)->(20,0) and two branches from the shared fork
    # node (20,0) to (40,10) and (40,-10). All three segments meet at the
    # fork node, so they are one road surface: the car on the stem sees every
    # edge as active.
    coords = {"s0": [0.0, 0.0, 0.0], "fork": [20.0, 0.0, 0.0],
              "b1": [40.0, 10.0, 0.0], "b2": [40.0, -10.0, 0.0]}
    widths = {name: 3.0 for name in coords}
    graph = {}
    for i, (na, nb) in enumerate((("s0", "fork"), ("fork", "b1"), ("fork", "b2"))):
        ea = {"eId": i, "inNode": na, "outNode": nb,
              "inPos": dict(zip("xyz", coords[na])),
              "outPos": dict(zip("xyz", coords[nb])),
              "inRadius": 3.0, "outRadius": 3.0}
        eb = dict(ea, inNode=nb, outNode=na,
                  inPos=dict(zip("xyz", coords[nb])),
                  outPos=dict(zip("xyz", coords[na])))
        graph.setdefault(na, {})[nb] = ea
        graph.setdefault(nb, {})[na] = eb
    nav = Navigraph({"graph": graph, "coords": coords, "widths": widths})
    outlines = nav.surface_outlines([10.0, 0.0, 0.0], fwd=[1, 0, 0],
                                    left=[0, 1, 0])
    assert len(outlines) == 6
    assert all(active for _, active in outlines)


def test_navigraph_nearby():
    # a road 30 m away is within 40 m; one 60 m away is not
    nav = Navigraph(_navigraph_data([((30, 0, 0), (40, 0, 0), 4.0)]))
    assert nav.nearby([0, 0, 0], 40.0).sum() == 1
    nav = Navigraph(_navigraph_data([((60, 0, 0), (70, 0, 0), 4.0)]))
    assert nav.nearby([0, 0, 0], 40.0).sum() == 0


def test_navigraph_nearby_height_filter():
    # only roads at the car's height are nearby: an overpass (same X/Y,
    # higher Z) and a road under a bridge are excluded, while a road a couple
    # of metres up (a hill) is still included. The car's state pos sits ~0.5 m
    # above the road surface.
    nav = Navigraph(_navigraph_data([
        ((-50, 0, 0), (50, 0, 0), 4.0),       # the road the car is on
        ((-50, 20, 8), (50, 20, 8), 4.0),     # an overpass 8 m up
        ((-50, -20, -8), (50, -20, -8), 4.0), # a road 8 m below
        ((-50, 30, 3), (50, 30, 3), 4.0),     # 2.5 m up (a hill)
    ]))
    sel = nav.nearby([0, 0, 0.5], 40.0)
    assert sel.sum() == 2
    # the other levels are absent from the BEV too
    bev = nav.to_bev([0, 0, 0.5], n=BEV_N, range_m=LIDAR_MAX_DIST,
                     fwd=[1, 0, 0], left=[0, 1, 0])
    assert _bev_cell(bev, 0, 0) == 1.0      # on the road
    assert _bev_cell(bev, 0, 30) == 1.0     # the hill road
    assert _bev_cell(bev, 0, 20) == 0.0     # the overpass's projection
    assert _bev_cell(bev, 0, -20) == 0.0    # the road below's projection


def test_navigraph_to_bev_no_road_near():
    nav = Navigraph(_navigraph_data([((100, 0, 0), (120, 0, 0), 4.0)]))
    assert nav.to_bev([0, 0, 0]).sum() == 0.0


def test_navigraph_road_surface_mask():
    # a straight road along X at Y=0, Z=0, half-width 4; the car is on it at
    # the origin. Returns within ROAD_SURFACE_TOL (10 cm) of the road surface
    # are masked (dropped from the point cloud), the rest are kept: on the
    # surface the test is the vertical gap, off the edge it is the 3-D
    # distance to the nearest edge. The tolerance has to stay under a curb's
    # height, so a curb 20 cm up survives the drop.
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    pos = [0.0, 0.0, 0.0]
    pc = np.array([
        [0.0, 0.0, 0.0],     # on the surface -> dropped
        [0.0, 0.0, 0.08],    # 8 cm above -> dropped
        [0.0, 0.0, 0.2],     # a curb 20 cm above -> kept
        [0.0, 0.0, -0.08],   # 8 cm below -> dropped
        [0.0, 3.0, 0.0],     # 3 m lateral, on the road -> dropped
        [0.0, 4.08, 0.0],    # 8 cm off the edge -> dropped
        [0.0, 4.2, 0.0],     # 20 cm off the edge -> kept
    ])
    assert nav.road_surface_mask(pc, pos).tolist() == \
        [True, True, False, True, True, True, False]


def test_navigraph_road_surface_mask_empty_and_far():
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    # an empty point cloud gives an empty mask
    assert nav.road_surface_mask(np.empty((0, 3)), [0, 0, 0]).shape == (0,)
    # a road 100 m away is not nearby: no point is dropped
    nav = Navigraph(_navigraph_data([((100, 0, 0), (120, 0, 0), 4.0)]))
    assert not nav.road_surface_mask(np.array([[0.0, 0.0, 0.0]]),
                                     [0, 0, 0]).any()


def test_navigraph_road_surface_mask_inclined():
    # A road sloping up at dz/dx = 0.5 (a 26.6 deg grade), half-width 4. The
    # car is on it at x=-25 (the road surface is at z=-12.5 there). The car and
    # its roof LiDAR are inclined relative to this road, so the gap to the
    # surface is measured along the road surface normal, not world Z: a return
    # 0.11 m straight up (world Z) from the surface is only 0.11*cos(26.6 deg)
    # = 0.098 m from it along the normal - within the 10 cm tolerance, so it is
    # dropped, where a world-Z gap test would keep it (0.11 > 0.1). A return
    # 0.15 m straight up is 0.134 m along the normal - beyond the tolerance, so
    # it is kept.
    nav = Navigraph(_navigraph_data([((-50, 0, -25), (50, 0, 25), 4.0)]))
    pos = [-25.0, 0.0, -12.5]
    ab = np.array([100.0, 0.0, 50.0])
    normal = np.cross(ab / np.linalg.norm(ab), [0.0, 1.0, 0.0])
    normal /= np.linalg.norm(normal)
    s = np.array([-25.0, 0.0, -12.5])   # on the surface under the car
    pc = np.array([
        s,                    # on the surface -> dropped
        s + 0.08 * normal,    # 8 cm along the normal -> dropped
        s + 0.12 * normal,    # 12 cm along the normal (a curb) -> kept
        s + [0.0, 0.0, 0.11], # 0.11 m world-Z up (0.098 m along the normal) -> dropped
        s + [0.0, 0.0, 0.15], # 0.15 m world-Z up (0.134 m along the normal) -> kept
        s + [0.0, 3.8, 0.0],  # 3.8 m lateral, on the road -> dropped
        s + [0.0, 5.0, 0.0],  # 1 m off the edge -> kept
    ])
    assert nav.road_surface_mask(pc, pos).tolist() == \
        [True, True, False, True, False, True, False]


def test_navigraph_road_surface_mask_banked():
    # A straight road along X, half-width 4, banked 10 deg to the left (the
    # surface normal tilts toward +Y). The navigraph carries the per-node
    # surface normal, so the ribbon follows the bank: a return on the banked
    # surface 3 m to the left (0.52 m below the flat ribbon) is dropped by the
    # banked ribbon, where the flat ribbon (the fallback without node normals)
    # would keep it (0.52 > 0.1).
    bank = np.deg2rad(10.0)
    n = np.array([0.0, np.sin(bank), np.cos(bank)])
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)],
                                    normals={"n0a": list(n), "n0b": list(n)}))
    assert np.allclose(nav.normal, n, atol=1e-6)
    s = np.array([0.0, 0.0, 0.0])
    pc = np.array([
        s,                           # on the surface -> dropped
        [0.0, 3.0, -3.0 * np.tan(bank)],  # on the banked surface -> dropped
        s + 0.08 * n,                # 8 cm along the banked normal -> dropped
        s + 0.12 * n,                # 12 cm along the banked normal -> kept
        [0.0, 3.0, 0.0],             # 0.52 m above the banked surface -> kept
    ])
    assert nav.road_surface_mask(pc, [0, 0, 0]).tolist() == \
        [True, True, True, False, False]
    # without node normals the flat ribbon is the fallback: the banked-
    # surface return is 0.52 m from it -> kept
    nav_flat = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    assert nav_flat.road_surface_mask(pc, [0, 0, 0]).tolist() == \
        [True, False, True, False, True]


def test_navigraph_is_on_road():
    # a straight road along X, half-width 4: the car is on-road when its
    # horizontal distance to the centerline is within hw + tol
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    assert nav.is_on_road([0.0, 0.0, 0.5]) is True    # on the road
    assert nav.is_on_road([0.0, 3.5, 0.5]) is True    # 0.5 m inside the edge
    assert nav.is_on_road([0.0, 4.5, 0.5]) is True    # 0.5 m past the edge (within the 1 m tolerance)
    assert nav.is_on_road([0.0, 6.0, 0.5]) is False   # 2 m past the edge
    assert nav.is_on_road([100.0, 0.0, 0.5]) is False # no road nearby
    # the tolerance is configurable
    assert nav.is_on_road([0.0, 5.5, 0.5], tol=2.0) is True
    assert nav.is_on_road([0.0, 5.5, 0.5], tol=0.5) is False
    # an empty network is always off-road
    assert Navigraph(_navigraph_data([])).is_on_road([0.0, 0.0, 0.5]) is False


def test_road_surface_is_the_route_widened_to_the_road_edges():
    """Route.road_surface: the centerline widened sideways to the road's
    half-width, so on-road means inside the road, not near its centerline."""
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    route = Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)],
                             (50.0, 0.0, 0.0))
    surface = route.road_surface()
    # the road runs y in [-4, 4]; the merge grows every edge by half of
    # ROUTE_SURFACE_MERGE, so the raster reaches 0.25 m past it and no further
    assert route.on_road((25.0, 0.0, 0.5)) is True
    assert route.on_road((25.0, 4.2, 0.5)) is True
    assert route.on_road((25.0, 4.6, 0.5)) is False
    assert route.on_road((25.0, -4.6, 0.5)) is False
    # the surface ends with the route: it does not run on past the ends
    assert route.on_road((60.0, 0.0, 0.5)) is False
    assert route.on_road((-10.0, 0.0, 0.5)) is False
    # built once, reused every step
    assert route.road_surface() is surface


def test_road_surface_merges_patches_half_a_metre_apart():
    """Two patches of surface whose edges are ROUTE_SURFACE_MERGE metres or
    less apart become one road; a wider gap stays two patches."""
    def lanes(gap):
        pts = [(x, 0.0, 0.0) for x in range(0, 51)]
        pts += [(x, gap, 0.0) for x in range(50, -1, -1)]
        return RoadSurface(np.array(pts), np.full(len(pts), 0.25))

    # the strips are 0.25 m wide each, so a 1 m centerline spacing leaves a
    # 0.5 m gap between their edges: filled in
    joined = lanes(1.0)
    assert joined.contains((25.0, 0.45, 0.0)) is True
    # a 1.2 m spacing leaves 0.7 m between the edges: too wide, it stays open
    separate = lanes(1.2)
    assert separate.contains((25.0, 0.6, 0.0)) is False
    assert separate.contains((25.0, 0.0, 0.0)) is True
    assert separate.num_cells > joined.num_cells


def test_road_surface_row_with_several_runs():
    """A road that crosses the same grid row twice (a loop) keeps that row as
    two runs, and a point is inside only the run its column falls in: bounding
    the column against the row's runs as a whole rather than the one found reads
    every point past the first run as off the road."""
    t = np.linspace(0.0, 2.0 * np.pi, 400)
    pts = np.column_stack([10.0 * np.cos(t), 10.0 * np.sin(t), np.zeros(400)])
    surface = RoadSurface(pts, np.full(len(pts), 1.0))
    assert surface.contains((10.0, 0.0, 0.0)) is True
    assert surface.contains((-10.0, 0.0, 0.0)) is True
    # the middle of the ring is not road, and neither is the ground outside it
    assert surface.contains((0.0, 0.0, 0.0)) is False
    assert surface.contains((20.0, 0.0, 0.0)) is False
    assert surface.contains((0.0, 10.0, 0.0)) is True


def test_road_surface_corridor_shades_from_line_to_edge():
    """RoadSurface.corridor_grid: the start of the corridor band on the
    centerline, its end at the edge of the road, 0 where the route's road is not,
    and the cells in between shading between the two."""
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    route = Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)],
                             (50.0, 0.0, 0.0))
    surface = route.road_surface()
    # the road runs y in [-4, 4]: a point on the line, one at its edge and one
    # past it
    assert surface.offset_at((25.0, 0.0, 0.0)) == 0.0
    assert surface.offset_at((25.0, 2.0, 0.0)) == pytest.approx(2.0 / 4.25)
    assert surface.offset_at((25.0, 6.0, 0.0)) is None
    # on the BEV grid, with the car at the origin facing down the road: the cell
    # the line runs through starts the band and the cells reaching the road's
    # edge end it, exactly
    grid = surface.corridor_grid((0.0, 0.0, 0.0))
    row = BEV_N // 2 - 1
    inside = np.flatnonzero(grid[row])
    assert grid[row, BEV_N // 2] == BEV_CORRIDOR_MIN
    assert grid[row, inside.min()] == BEV_CORRIDOR_MAX
    assert grid[row, inside.max()] == BEV_CORRIDOR_MAX
    assert grid[row, inside.min() - 1] == 0        # past the road, nothing
    assert grid[row, inside.max() + 1] == 0
    # the band gets brighter as it leaves the line, on either side
    left = grid[row, BEV_N // 2:inside.min() - 1:-1]
    right = grid[row, BEV_N // 2:inside.max() + 1]
    assert all(a <= b for a, b in zip(left, left[1:]))
    assert all(a <= b for a, b in zip(right, right[1:]))
    assert np.array_equal(surface.grid_mask((0.0, 0.0, 0.0)), grid > 0)


def test_road_surface_corridor_endpoints_survive_a_narrow_street():
    """A street narrower than a BEV cell still spans the whole band: the cells
    beside the line start it and the cells the road edge falls in end it."""
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 2.0)]))
    route = Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)],
                             (50.0, 0.0, 0.0))
    grid = route.road_surface().corridor_grid((0.0, 0.0, 0.0))
    row = BEV_N // 2 - 1
    inside = np.flatnonzero(grid[row])
    assert 0 < inside.size <= 6                 # only a few cells wide
    assert grid[row, BEV_N // 2] == BEV_CORRIDOR_MIN
    assert grid[row, inside.min()] == BEV_CORRIDOR_MAX
    assert grid[row, inside.max()] == BEV_CORRIDOR_MAX


def test_road_surface_raster_stops_at_the_route_memory():
    """RoadSurface.corridor_grid and grid_mask: with the car's progress given,
    only the stretch of route ROUTE_MEMORY_BEHIND_M behind it and
    ROUTE_MEMORY_AHEAD_M ahead is rasterized, so a leg the route reaches much
    later, or drove long ago, is not painted as the road the car is on."""
    pts = ([(x, 0.0, 0.0) for x in range(0, 101)]
           + [(100.0, 10.0, 0.0)]
           + [(x, 10.0, 0.0) for x in range(100, -1, -1)])
    surface = RoadSurface(np.array(pts), np.full(len(pts), 1.0))
    col = BEV_N // 2 - 1          # the column the centerline runs through
    left = col - 8               # 10 m to the car's left, where the return leg is
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    # with no progress the whole route is drawn: the road runs the length of the
    # panel, and the return leg 10 m to the left of it shows up too
    whole = surface.grid_mask((50.0, 0.0, 0.0))
    assert whole[0, col] and whole[-1, col] and whole[:, left].any()
    # 50 m into the route, the road stops at the memory limits and the return
    # leg, 110 m of arc further on, is not drawn at all
    window = surface.grid_mask((50.0, 0.0, 0.0), s=50.0)
    assert window[:, col].any()
    forward = LIDAR_MAX_DIST - (np.flatnonzero(window[:, col]) + 0.5) * cell
    assert forward.max() <= ROUTE_MEMORY_AHEAD_M + cell
    assert forward.min() >= -ROUTE_MEMORY_BEHIND_M - cell
    assert not window[:, left].any()
    assert window.sum() < whole.sum()
    # the corridor gradient is cut by the same window as the mask
    assert np.array_equal(surface.corridor_grid((50.0, 0.0, 0.0), s=50.0) > 0,
                         window)
    # the road is still the road wherever the car stands on it: the memory is
    # what is painted, not what the car is allowed to be on
    assert surface.offset_at((50.0, 0.0, 0.0)) == 0.0


def test_road_surface_widths_fall_back_when_unknown():
    """A route with no navigraph and no recorded widths still gets a surface -
    a street-wide default - instead of nothing to be on."""
    centerline = [(float(x), 0.0, 0.0) for x in range(0, 21)]
    default = Route.from_geometry(None, centerline)
    assert default.on_road((10.0, 2.5, 0.0)) is True
    assert default.on_road((10.0, 4.5, 0.0)) is False
    # widths recorded with the route are used as they are
    narrow = Route.from_geometry(None, centerline, half_widths=[1.0] * 21)
    assert narrow.on_road((10.0, 0.9, 0.0)) is True
    assert narrow.on_road((10.0, 1.4, 0.0)) is False


def test_navigraph_road_half_width_finds_the_nearest_segment():
    """Navigraph.road_half_width_at: the local half-width of the segment a point
    sits on, interpolated along it, and NaN when nothing is near it."""
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), (2.0, 6.0))]))
    assert nav.road_half_width_at([0.0, 0.0, 0.0]) == pytest.approx(4.0)
    assert nav.road_half_width_at([-50.0, 0.0, 0.0]) == pytest.approx(2.0)
    assert nav.road_half_width_at([50.0, 0.0, 0.0]) == pytest.approx(6.0)
    assert math.isnan(nav.road_half_width_at([0.0, 200.0, 0.0]))


def test_rig_on_road_uses_the_route_road_surface():
    """VehicleRig.on_road: the car's position against the road the route runs
    on, not its distance from the centerline."""
    from types import SimpleNamespace

    from beamng_tech_env.core.rig import VehicleRig

    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    route = Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)],
                             (50.0, 0.0, 0.0))
    rig = VehicleRig()
    rig.beamng = object()
    rig._navigraph = nav
    rig._route = route

    def at(y):
        rig.vehicle = SimpleNamespace(state={"pos": [25.0, y, 0.5]})

    at(0.0)
    assert rig.on_road() is True
    at(4.2)
    assert rig.on_road() is True
    # 4.6 m from the centerline is past the edge of this road, however close
    # to the centerline it is
    at(4.6)
    assert rig.on_road() is False
    # with no route there is no route road, so the navigraph's own tolerance
    # (half-width + ON_ROAD_TOL) decides instead
    rig._route = None
    at(4.6)
    assert rig.on_road() is True
    at(6.0)
    assert rig.on_road() is False
    rig.vehicle = None
    assert rig.on_road() is None


def test_rig_route_surface_cells_cover_the_route():
    """VehicleRig.route_surface_cells: the route's road rasterized on the BEV
    grid for the debug window."""
    from types import SimpleNamespace

    from beamng_tech_env.core.constants import BEV_N
    from beamng_tech_env.core.rig import VehicleRig

    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    route = Route.from_points(nav, (0.0, 0.0, 0.0),
                             [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)],
                             (50.0, 0.0, 0.0))
    rig = VehicleRig()
    rig._navigraph = nav
    rig._route = route
    rig.vehicle = SimpleNamespace(state={"pos": [0.0, 0.0, 0.5],
                                         "dir": [1.0, 0.0, 0.0],
                                         "up": [0.0, 0.0, 1.0],
                                         "time": 1.0, "speed": 10.0})
    mask = rig.route_surface_cells()
    assert mask is not None
    assert mask.shape == (BEV_N, BEV_N)
    assert mask.sum() > 0
    rig._route = None
    assert rig.route_surface_cells() is None


def test_rig_corridor_is_cut_by_the_route_memory():
    """VehicleRig.route_surface_cells and VehicleRig._route_corridor: what is
    painted on the BEV is the stretch of route the car's progress keeps in play,
    so a leg the route reaches much later is not drawn as road beside the car."""
    from types import SimpleNamespace

    from beamng_tech_env.core.rig import VehicleRig

    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.0, "A", "B"),
        ((100, 0, 0), (100, 10, 0), 3.0, "B", "C"),
        ((100, 10, 0), (0, 10, 0), 3.0, "C", "D")]))
    route = Route.from_points(nav, (0.0, 0.0, 0.0),
                              [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0),
                               (100.0, 10.0, 0.0), (0.0, 10.0, 0.0)],
                              (0.0, 10.0, 0.0))
    rig = VehicleRig()
    rig._navigraph = nav
    rig._route = route
    state = {"pos": [50.0, 0.0, 0.5], "dir": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0], "time": 1.0, "speed": 20.0}
    rig.vehicle = SimpleNamespace(state=state)
    rig._route_s = None            # no progress: the whole route is drawn
    whole = rig.route_surface_cells()
    rig._route_s = 50.0            # 50 m in, the return leg is 110 m further on
    painted = rig.route_surface_cells()
    assert painted.sum() < whole.sum()
    assert not painted[:, BEV_N // 2 - 8].any()
    corridor = rig._route_corridor(state)
    assert corridor.max() > 0
    assert (corridor > 0).sum() < (whole > 0).sum()


def test_navigraph_is_on_road_lanes_connected():
    # two adjacent lanes (each 1.75 m wide) with a 0.3 m gap between their
    # edges (the road surface is continuous, the navigraph lanes are not): a
    # car in the gap is still on-road (within the tolerance)
    nav = Navigraph(_navigraph_data([
        ((-50, -1.9, 0), (50, -1.9, 0), 1.75),  # left lane: y in [-3.65, -0.15]
        ((-50, 1.9, 0), (50, 1.9, 0), 1.75),    # right lane: y in [0.15, 3.65]
    ]))
    assert nav.is_on_road([0.0, 0.0, 0.5]) is True
    assert nav.is_on_road([0.0, 0.0, 0.5], tol=0.1) is False  # 0.15 m from either edge


def test_navigraph_is_on_road_height_filter():
    # an overpass 8 m up directly above the car: the car on the road below is
    # on-road (the road below), a car at the overpass's height is on-road (the
    # overpass), and a car in mid-air between the two is not
    nav = Navigraph(_navigraph_data([
        ((-50, 0, 0), (50, 0, 0), 4.0),   # the road the car is on
        ((-50, 0, 8), (50, 0, 8), 4.0),   # an overpass 8 m up
    ]))
    assert nav.is_on_road([0.0, 0.0, 0.5]) is True
    assert nav.is_on_road([0.0, 0.0, 8.5]) is True
    assert nav.is_on_road([0.0, 0.0, 4.0]) is False


def test_navigraph_road_normal_at():
    # the road surface normal at the car's position (the nearest on-road
    # segment's normal, the same segment is_on_road tests): on-road returns the
    # segment's normal (the banked normal when the navigraph carries node
    # normals, the flat cross-product normal otherwise), off-road returns None
    # (no segment within the tolerance)
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    # flat road along X: the flat normal is (0, 0, 1)
    assert np.allclose(nav.road_normal_at([0.0, 0.0, 0.5]), [0.0, 0.0, 1.0])
    # off-road (20 m from the centerline, past the 4 m half-width + 1 m tol)
    assert nav.road_normal_at([0.0, 20.0, 0.5]) is None
    # banked road: the node normals are used (the banked normal, not the flat)
    bank = np.deg2rad(10.0)
    n = np.array([0.0, np.sin(bank), np.cos(bank)])
    nav2 = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)],
                                     normals={"n0a": list(n), "n0b": list(n)}))
    assert np.allclose(nav2.road_normal_at([0.0, 0.0, 0.5]), n)


def test_navigraph_surface_height_at():
    # the height of the road surface directly under the car, measured along the
    # BEV's up axis - the street level the BEV's height range is anchored on
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    up = [0.0, 0.0, 1.0]
    # a car 0.5 m above a flat road at z = 0: the surface is 0.5 m below it
    assert nav.surface_height_at([0.0, 0.0, 0.5], up) == pytest.approx(-0.5)
    # a point on the surface itself: 0
    assert nav.surface_height_at([10.0, 0.0, 0.0], up) == pytest.approx(0.0)
    # below the surface the height is positive (the range runs upward)
    assert nav.surface_height_at([10.0, 0.0, -2.0], up) == pytest.approx(2.0)
    # off the network (past the half-width + tolerance, or no segment nearby)
    assert nav.surface_height_at([0.0, 6.0, 0.5], up) is None
    assert nav.surface_height_at([100.0, 0.0, 0.5], up) is None
    assert Navigraph(_navigraph_data([])).surface_height_at([0, 0, 0], up) is None
    # an up axis edge-on to the surface: the line through the car never meets
    # the plane, so there is no height to report
    assert nav.surface_height_at([0.0, 0.0, 0.5], [1.0, 0.0, 0.0]) is None
    # the nearest ribbon wins: a road under the car and one 10 m to the side
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0),
                                    ((-50, 10, 2), (50, 10, 2), 4.0)]))
    assert nav.surface_height_at([0.0, 0.0, 1.0], up) == pytest.approx(-1.0)


def test_navigraph_surface_height_at_grade():
    # a road sloping up at dz/dx = 0.5 (26.6 deg), the car at its midpoint. The
    # height is measured along the given up axis, so the same point reads
    # differently along the world up and along the road normal
    nav = Navigraph(_navigraph_data([((-20, 0, -10), (20, 0, 10), 4.0)]))
    n = np.array([-1.0, 0.0, 2.0]) / np.sqrt(5.0)   # the road's surface normal
    pos = np.array([0.0, 0.0, 0.0]) + 0.5 * n       # 0.5 m above the surface
    assert nav.surface_height_at(pos, n) == pytest.approx(-0.5)
    # along the world up the vertical line to the tilted plane is longer by
    # 1 / cos(26.6 deg)
    assert nav.surface_height_at(pos, [0.0, 0.0, 1.0]) == \
        pytest.approx(-0.5 / np.sqrt(0.8))


def test_remove_road_surface_anchors_street_level_at_the_car():
    # the street level the BEV's height range starts from is the surface under
    # the car, not the average of every dropped return: on a grade the surface
    # further along the road is metres below the car, and averaging it would
    # drag the whole height scale down
    from types import SimpleNamespace

    from beamng_tech_env.core.rig import VehicleRig

    # a road sloping down toward +x at dz/dx = -0.5, half-width 4; the car sits
    # on it at the origin, where the surface is at z = 0
    nav = Navigraph(_navigraph_data([((-20, 0, 10), (20, 0, -10), 4.0)]))
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
             "up": [0.0, 0.0, 1.0], "vel": [10.0, 0.0, 0.0]}
    pc = np.array([
        [0.0, 0.0, 0.0],      # the surface under the car
        [5.0, 0.0, -2.5],     # the surface further along the grade
        [10.0, 0.0, -5.0],    # ... and further still
        [15.0, 0.0, -7.5],    # ... and further still
        [10.0, 0.0, -4.5],    # a curb half a metre above the surface -> kept
    ], np.float32)
    rig = VehicleRig()
    rig.beamng = object()
    rig._navigraph = nav
    rig.vehicle = SimpleNamespace(state=state)
    out = rig._remove_road_surface(pc.copy())
    assert out.shape[0] == 1
    assert rig._street_z == pytest.approx(0.0, abs=1e-6)


def test_remove_road_surface_skipped_off_road():
    # the road-surface flattening is skipped off-road: on-road the road-surface
    # returns are dropped (the BEV reads the road as empty), off-road they are
    # kept (the BEV shows the raw terrain height). The points are outside the
    # car body box (x = 10 > CAR_LEN / 2 = 3), so only the road-surface drop
    # distinguishes the two cases.
    from types import SimpleNamespace

    from beamng_tech_env.core.rig import VehicleRig

    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)]))
    state = {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
             "up": [0.0, 0.0, 1.0], "vel": [10.0, 0.0, 0.0]}
    # a road-surface return (z = 0) and an obstacle return (z = 1) ahead
    pc = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 1.0]], np.float32)
    rig = VehicleRig()
    rig.beamng = object()
    rig._navigraph = nav
    # on-road: the road-surface return is dropped, the obstacle is kept
    rig.vehicle = SimpleNamespace(state=state)
    out = rig._remove_road_surface(pc.copy())
    assert out.shape[0] == 1 and np.allclose(out[0], [10.0, 0.0, 1.0])
    # off-road (20 m from the centerline): the flattening is skipped, both kept
    rig.vehicle = SimpleNamespace(state=dict(state, pos=[0.0, 20.0, 0.0]))
    out = rig._remove_road_surface(pc.copy())
    assert out.shape[0] == 2


def test_navigraph_save_load(tmp_path):
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0),
                                     ((0, -30, 0), (0, 30, 0), 3.0)]))
    path = tmp_path / "nav.npz"
    nav.save(path)
    nav2 = Navigraph.load(path)
    assert nav2.num_segments == nav.num_segments
    assert np.allclose(nav2.a, nav.a)
    assert np.allclose(nav2.b, nav.b)
    assert np.allclose(nav2.normal, nav.normal)
    assert np.array_equal(nav.to_bev([0, 0, 0]), nav2.to_bev([0, 0, 0]))


def test_navigraph_save_load_normals_round_trip(tmp_path):
    # the banked normals are persisted and restored: the road-surface mask is
    # identical after a save/load round trip
    bank = np.deg2rad(10.0)
    n = np.array([0.0, np.sin(bank), np.cos(bank)])
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0)],
                                    normals={"n0a": list(n), "n0b": list(n)}))
    path = tmp_path / "nav.npz"
    nav.save(path)
    nav2 = Navigraph.load(path)
    assert np.allclose(nav2.normal, n, atol=1e-6)
    pc = np.array([[0.0, 3.0, -3.0 * np.tan(bank)], [0.0, 3.0, 0.0]])
    assert nav2.road_surface_mask(pc, [0, 0, 0]).tolist() == \
        nav.road_surface_mask(pc, [0, 0, 0]).tolist()


def test_navigraph_load_without_normals(tmp_path):
    # a file saved before the surface normals were added (no "normal" key)
    # loads with the flat (unbanked) normals as the fallback
    nav = Navigraph(_navigraph_data([((-50, 0, 0), (50, 0, 0), 4.0),
                                     ((0, -30, 0), (0, 30, 0), 3.0)]))
    path = tmp_path / "old.npz"
    np.savez_compressed(path, a=nav.a, b=nav.b,
                        hw_a=nav.hw_a, hw_b=nav.hw_b)
    nav2 = Navigraph.load(path)
    assert nav2.num_segments == nav.num_segments
    assert np.allclose(nav2.normal, nav.normal)
    assert np.array_equal(nav.to_bev([0, 0, 0]), nav2.to_bev([0, 0, 0]))


def test_navigraph_to_bev_merge_margin_fills_gap():
    # two parallel surfaces with a gap between them (a lane divider): the cell
    # in the gap is off-road unmerged, drivable once every surface is grown by
    # merge_margin. The geometry scales with the grid, so the gap lands on a
    # cell center whatever BEV_N is
    cell = 2.0 * LIDAR_MAX_DIST / BEV_N
    nav = Navigraph(_navigraph_data([
        ((0, -cell, 0), (10, -cell, 0), cell / 4),
        ((0, cell, 0), (10, cell, 0), cell / 4),
    ]))
    pos, fwd, left = [5, 0, 0], [1, 0, 0], [0, 1, 0]
    unmerged = nav.to_bev(pos, fwd=fwd, left=left)
    merged = nav.to_bev(pos, fwd=fwd, left=left, merge_margin=cell / 2)
    # the merge only grows the surface (a dilation), never shrinks it
    assert (merged > 0.5).sum() > (unmerged > 0.5).sum()
    # the gap cell (between the surfaces) is off-road unmerged...
    assert _bev_cell(unmerged, 5, 0) == 0.0
    # ...and filled by the merge
    assert _bev_cell(merged, 5, 0) == 1.0


# -- Route geometry (the route the game plans) ------------------------------

def _planned_route(nav, start, end, nodes=None):
    """A route the game's pathfinding would have returned: the node polyline is
    spelled out by the test (``nodes``, the road nodes the path ran through),
    since planning itself is the game's job (see plan_route_game)."""
    if nodes is None:
        nodes = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0)]
    return Route.from_points(nav, start, nodes, end)


def test_route_from_a_planned_path():
    # the game's path from (10,0,0) to (100,90,0) runs through nodes A, J and B:
    # the route starts at the car and ends at the goal, so it is
    # 10 + 100 + 100 + 90 = 220 m
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    # the dense centerline: the polyline resampled every metre, starting at
    # the car (on the road it is on) and ending at the goal
    assert route.centerline.shape == (221, 3)
    assert np.allclose(route.centerline[0], (10.0, 0.0, 0.0))
    assert np.allclose(route.centerline[-1], (100.0, 90.0, 0.0))
    # the waypoints: a target every 10 m (0..220 -> 23; the node boundaries
    # at 10 / 110 / 210 m already lie on the grid)
    assert route.waypoints.shape == (23, 3)
    # next_waypoint measures in world coordinates
    nxt = route.next_waypoint((52, 0, 0))
    assert nxt["index"] == 6
    assert np.allclose(nxt["waypoint"], (50.0, 0.0, 0.0))
    assert nxt["distance"] == pytest.approx(2.0, abs=1e-6)


def test_route_waypoints_merged_at_center():
    # a node boundary within WAYPOINT_MERGE_DIST of a 10 m grid target is
    # merged with it at the midpoint: the start 8.5 m from node A puts the A
    # boundary at s=8.5, 1.5 m off the s=10 target (J and B the same), so all
    # three boundaries merge with their grid neighbours
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (8.5, 0, 0), (100, 90, 0))
    wps = route.waypoints
    # 26 targets (the 0..210 m grid + the 218.5 m end + 3 boundaries) minus
    # the 3 merges
    assert wps.shape == (23, 3)
    # each merged pair sits at its midpoint (mean arc length); the route
    # ends by running back from B toward (100, 90, 0), so the s=210 target is
    # at (100, 98.5, 0)
    assert np.allclose(wps[1], (0.75, 0.0, 0.0))
    assert np.allclose(wps[11], (100.0, 0.75, 0.0))
    assert np.allclose(wps[21], (100.0, 99.25, 0.0))
    assert route._gate_s[1] == pytest.approx(9.25)
    assert route._gate_s[11] == pytest.approx(109.25)
    assert route._gate_s[21] == pytest.approx(209.25)
    # no two consecutive waypoints are closer than the merge distance
    d = np.linalg.norm(np.diff(wps, axis=0), axis=1)
    assert d.min() >= WAYPOINT_MERGE_DIST


def test_route_gates():
    # the waypoints are gates: green when the car's progress along the route
    # passes them toward the goal, red when it passes them the other way
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    # the first call only records the progress (nothing is marked)
    route.update_gates((10, 0, 0))
    assert (route.gate_states == 0).all()
    # drive forward to (60, 0, 0): progress 0 -> 70 m, gates 10..70 m green
    route.update_gates((60, 0, 0))
    s = route.gate_states
    assert (s[1:8] == 1).all()
    assert (s[8:] == 0).all()
    # reverse to (30, 0, 0): progress 70 -> 40 m, gates 50..70 m red
    route.update_gates((30, 0, 0))
    s = route.gate_states
    assert (s[1:5] == 1).all()
    assert (s[5:8] == -1).all()
    assert (s[8:] == 0).all()


def test_route_active_gates():
    # active_gates is the debug window's mask: the next gates ahead of the
    # car within WAYPOINT_DEBUG_MAX_DIST of route distance, not yet cleared;
    # the cleared gates (behind) and the far gates (beyond the max) are
    # dropped, so the window draws the near future of the route, not all of it
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    s = route._gate_s
    # at the start (progress 0): the next gates within the max, none cleared
    route.update_gates((10, 0, 0))
    mask = route.active_gates((10, 0, 0))
    assert not mask[0]  # the start gate is not "ahead" of the car
    assert mask.any()
    assert (s[mask] > 0).all()  # every active gate is ahead
    assert ((s[mask] - 0) <= WAYPOINT_DEBUG_MAX_DIST).all()  # within the max
    # drive to (60, 0, 0) (progress 70 m): the cleared gates (10..70 m) are
    # dropped, only the next gates (80..170 m) are active
    route.update_gates((60, 0, 0))
    mask = route.active_gates((60, 0, 0))
    assert (s[mask] > 70).all()  # ahead of the car
    assert ((s[mask] - 70) <= WAYPOINT_DEBUG_MAX_DIST).all()  # within the max
    assert (route.gate_states[mask] == 0).all()  # none cleared
    assert mask.sum() < route.waypoints.shape[0]  # a subset, not the whole route


def test_route_tangent():
    # the tangent is the unit direction of the route segment containing the
    # car's progress (progress): the attack angle
    # (VehicleRig.route_attack_angle) is measured against it
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    # the car at (55, 0, 0) sits on the A -> J segment (along +x)
    assert np.allclose(route.tangent((55, 0, 0)), (1.0, 0.0, 0.0))
    # the car at (100, 45, 0) sits on the J -> B segment (along +y)
    assert np.allclose(route.tangent((100, 45, 0)), (0.0, 1.0, 0.0))
    # a single-point route (start == end == the node) has no direction
    assert Route.from_points(nav, (0, 0, 0), [(0, 0, 0)], (0, 0, 0)).tangent(
        (0, 0, 0)) is None


def test_route_centerline_distance_is_a_ground_plane_distance():
    """How far the car is off the line it is meant to drive, measured sideways:
    the distance is to the dense centerline, not to its waypoint polyline, and a
    car on the line but high above it (a ramp, a raised road, a hop) is still on
    it, so the corridor the reward fades across is not broken by height."""
    nav = _navigraph_data([((0, 0, 0), (100, 0, 0), 3.5, "A", "J")])
    route = Route.from_points(nav, (0, 0, 0), [(0, 0, 0), (100, 0, 0)], (100, 0, 0))
    assert route.centerline_distance((55.0, 2.0, 0.0)) == pytest.approx(2.0)
    assert route.centerline_distance((50.0, 0.0, 10.0)) == pytest.approx(0.0)
    assert route.centerline_distance((50.0, 3.0, 100.0)) == pytest.approx(3.0)
    # past either end of the line the distance is to its end, not negative
    assert route.centerline_distance((-10.0, 0.0, 0.0)) == pytest.approx(10.0)


def test_route_centerline_distance_forgets_the_rest_of_the_route():
    """A route that comes back near ground it drove long ago is measured against
    the stretch the car is on: given the car's progress, only the part of the
    route behind it within ROUTE_MEMORY_BEHIND_M and ahead of it within
    ROUTE_MEMORY_AHEAD_M counts, so a leg the car has not reached yet, or
    drove a long way back, is not mistaken for the line being driven."""
    nav = _navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "B"),
        ((100, 0, 0), (100, 20, 0), 3.5, "B", "C"),
        ((100, 20, 0), (0, 20, 0), 3.5, "C", "D"),
        ((0, 20, 0), (0, 0, 0), 3.5, "D", "E")])
    route = Route.from_points(nav, (0, 0, 0),
                              [(0, 0, 0), (100, 0, 0), (100, 20, 0),
                               (0, 20, 0), (0, 0, 0)], (0, 0, 0))
    # the car at (40, 8, 0) is 8 m from the leg it drove 200 m of arc back, and
    # 12 m from the leg its progress puts it on
    assert route.centerline_distance((40.0, 8.0, 0.0)) == pytest.approx(8.0)
    assert route.centerline_distance((40.0, 8.0, 0.0), s=200.0) \
        == pytest.approx(12.0)
    # the return leg runs straight through (40, 20, 0), but 180 m of arc ahead is
    # further than the car's memory reaches
    assert route.centerline_distance((40.0, 20.0, 0.0)) == pytest.approx(0.0)
    assert route.centerline_distance((40.0, 20.0, 0.0), s=20.0) \
        == pytest.approx(20.0)
    # progress at the end of the route reaches only the 40 m of arc behind it
    assert route.centerline_distance((40.0, 8.0, 0.0), s=240.0) \
        == pytest.approx(math.sqrt(544.0))


def test_navigraph_road_distances():
    # the road distances the env ranks route goals by: a full Dijkstra on the
    # graph, inf where a node is unreachable (two disconnected segments)
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (10, 0, 0), 3.5, "A", "B"),
        ((50, 0, 0), (60, 0, 0), 3.5, "C", "D")]))
    dist = nav.road_distances((0, 0, 0))
    assert dist[nav._nearest_node((0, 0, 0))] == pytest.approx(0.0)
    assert dist[nav._nearest_node((10, 0, 0))] == pytest.approx(10.0)
    assert np.isinf(dist[nav._nearest_node((50, 0, 0))])


def test_navigraph_road_distances_one_way():
    # the game's one-way direction penalty (graphpath.getPath's dirMult): with
    # dir_mult=10, B -> A takes the two-way detour via C (~22.4 m) rather than
    # the one-way edge against its direction (10 m * 10 = 100)
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (10, 0, 0), 3.5, "A", "B", True),
        ((0, 0, 0), (5, 10, 0), 3.5, "A", "C"),
        ((10, 0, 0), (5, 10, 0), 3.5, "B", "C")]))
    a = nav._nearest_node((0, 0, 0))
    b = nav._nearest_node((10, 0, 0))
    assert nav.road_distances((10, 0, 0), dir_mult=10.0)[a] == pytest.approx(
        2 * np.sqrt(125.0), abs=1e-6)
    # with the game's default (no penalty) the direct edge wins both ways
    assert nav.road_distances((10, 0, 0))[a] == pytest.approx(10.0, abs=1e-6)
    assert nav.road_distances((0, 0, 0))[b] == pytest.approx(10.0, abs=1e-6)


def test_navigraph_save_load_graph(tmp_path):
    # the road network and the routing graph it caches are persisted together:
    # a loaded network finds the same nodes and the same road distances
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    npz = tmp_path / "nav.npz"
    nav.save(npz)
    nav2 = Navigraph.load(npz)
    assert nav2.num_segments == nav.num_segments
    assert np.allclose(nav2.road_distances((10, 0, 0)),
                       nav.road_distances((10, 0, 0)))
    assert nav2._nearest_node((100, 90, 0)) == nav._nearest_node((100, 90, 0))


def test_route_tail_drops_leading_segment():
    # Route.tail drops the leading segment: the tail route starts at the
    # requested waypoint (progress / centerline / gates restart there, the
    # dropped segment counts as already passed); index 0 keeps the whole
    # route, out-of-range indices and a cut at the route end yield None.
    # (The goal (100, 40, 0) snaps to node J, so the route does not fold
    # back on itself: progress of a point is unambiguous.)
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 40, 0),
                           [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)])
    i = 3
    tail = route.tail(i)
    assert tail is not None
    assert np.allclose(tail.waypoints[0], route.waypoints[i], atol=1e-6)
    assert tail.length == pytest.approx(
        route.length - route._gate_s[i], abs=1e-6)
    # progress restarts at the cut: 0 at the tail start, full at the end
    assert tail.progress(tuple(tail.waypoints[0])) == pytest.approx(
        0.0, abs=1e-6)
    assert tail.progress(tuple(tail.waypoints[-1])) == pytest.approx(
        tail.length, abs=1e-6)
    # the tail's centerline runs from the cut to the goal
    assert np.allclose(tail.centerline[0], route.waypoints[i], atol=1e-6)
    assert np.allclose(tail.centerline[-1], route.waypoints[-1], atol=1e-6)
    assert route.tail(0).length == pytest.approx(route.length, abs=1e-6)
    assert route.tail(-1) is None
    assert route.tail(route.waypoints.shape[0]) is None
    assert route.tail(route.waypoints.shape[0] - 1) is None


def test_route_sub_route_cuts_out_the_stretch_it_spans():
    # Route.sub_route rebuilds the part of a route between two arc lengths as a
    # route of its own, starting and ending exactly at the cuts
    straight = Route.from_geometry(
        None, np.array([[x, 0.0, 0.0] for x in range(0, 101)]))
    part = straight.sub_route(20.0, 80.0)
    assert part is not None
    assert part.length == pytest.approx(60.0, abs=1e-6)
    assert np.allclose(part.centerline[0], (20.0, 0.0, 0.0), atol=1e-6)
    assert np.allclose(part.centerline[-1], (80.0, 0.0, 0.0), atol=1e-6)
    # progress restarts at the cut
    assert part.progress((50.0, 0.0, 0.0)) == pytest.approx(30.0, abs=1e-6)
    assert part.gate_s[0] == pytest.approx(0.0)
    assert part.gate_s[-1] == pytest.approx(part.length, abs=1e-6)
    # a span with nothing left in it is not a route
    assert straight.sub_route(50.0, 50.0) is None
    assert straight.sub_route(99.0, 100.0).length == pytest.approx(1.0, abs=1e-6)


def test_route_trim_cuts_a_fold_off_one_end():
    # a route that runs out and back over the same ground folds once, and the
    # fold is gone as soon as one end of the doubled stretch is cut off
    out_and_back = np.array([[x, 0.0, 0.0] for x in range(0, 101)]
                            + [[x, 0.0, 0.0] for x in range(99, -1, -1)])
    route = Route.from_geometry(None, out_and_back)
    assert len(route.overlaps()) == 1
    trimmed = route.trim(min_length=60.0)
    assert trimmed is not None
    assert trimmed.overlaps() == []
    # the route is cut where it doubles back: 110 m of the 200 m is left, the
    # outbound run up to the turnaround plus the short stretch back over ground
    # the fold check does not count as driven twice
    assert trimmed.length == pytest.approx(110.0, abs=1e-6)
    assert np.allclose(trimmed.centerline[0], (0.0, 0.0, 0.0), atol=1e-6)
    assert np.allclose(trimmed.centerline[-1], (90.0, 0.0, 0.0), atol=1e-6)


def test_route_trim_only_cuts_enough_to_keep_the_route_long():
    # a route whose opening runs backwards before heading forward: cutting the
    # tail at the fold would leave only the detour, so the front cut (dropping
    # the detour) is the one that keeps a long enough route
    detour = np.array([[x, 0.0, 0.0] for x in range(0, -31, -1)]
                      + [[x, 0.0, 0.0] for x in range(-29, 171)])
    route = Route.from_geometry(None, detour)
    assert len(route.overlaps()) == 1
    trimmed = route.trim(min_length=60.0)
    assert trimmed is not None
    assert trimmed.length == pytest.approx(210.0, abs=1e-6)
    assert np.allclose(trimmed.centerline[0], (-20.0, 0.0, 0.0), atol=1e-6)
    assert np.allclose(trimmed.centerline[-1], (170.0, 0.0, 0.0), atol=1e-6)
    assert trimmed.overlaps() == []
    # when neither end leaves enough route, trimming is no good and the caller
    # plans for another goal instead
    assert route.trim(min_length=240.0) is None


def test_route_trim_leaves_a_clean_route_alone():
    straight = Route.from_geometry(
        None, np.array([[x, 0.0, 0.0] for x in range(0, 101)]))
    trimmed = straight.trim(min_length=10.0)
    assert trimmed is not None
    assert trimmed.length == pytest.approx(straight.length, abs=1e-6)


def test_route_from_geometry_keeps_the_recorded_gates():
    # a route rebuilt from the geometry recorded with an episode (the dense
    # centerline + the exact gates) is the same route: the gates and the length
    # survive the round trip, which is what lets the offline regeneration
    # recompute the route the model saw online. Without recorded gates they are
    # regenerated every 10 m along the centerline.
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (0.0, 0.0, 0.0), (100.0, 100.0, 0.0))
    rebuilt = Route.from_geometry(None, route.centerline, route.waypoints,
                                  route.gate_s)
    assert rebuilt.length == pytest.approx(route.length, abs=1e-6)
    assert np.allclose(rebuilt.waypoints, route.waypoints)
    assert np.allclose(rebuilt.gate_s, route.gate_s)
    assert np.allclose(rebuilt.centerline, route.centerline)
    assert rebuilt.progress((0.0, 0.0, 0.0)) == pytest.approx(0.0, abs=1e-6)
    assert rebuilt.progress((100.0, 100.0, 0.0)) == pytest.approx(route.length,
                                                                  abs=0.01)
    plain = Route.from_geometry(None, route.centerline)
    assert plain.gate_s[0] == pytest.approx(0.0)
    assert plain.gate_s[-1] == pytest.approx(plain.length, abs=1e-6)
    with pytest.raises(ValueError):
        Route.from_geometry(None, [(0.0, 0.0, 0.0)])


def test_route_channel_queries():
    # the pose-only route queries (the raw units the route channels are built
    # from): the attack angle and the turn of the stretch of line ahead
    straight = Route.from_geometry(
        None, np.array([[x, 0.0, 0.0] for x in range(0, 301, 10)]))
    assert straight.attack_angle((5.0, 0.0, 0.0), (1.0, 0.0, 0.0)) == pytest.approx(0.0)
    assert straight.attack_angle((5.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == pytest.approx(90.0)
    assert straight.attack_angle((5.0, 0.0, 0.0), (-1.0, 0.0, 0.0)) == pytest.approx(180.0)
    assert np.isnan(straight.attack_angle((5.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    # a straight route turns nowhere
    assert straight.turn_ahead((5.0, 0.0, 0.0)) == 0.0


def _straight_planner(start, end):
    """A planner that "plans" the straight line between two points, so the
    leg chaining of recording_route can be checked against exact lengths."""
    start = np.asarray(start, float)
    end = np.asarray(end, float)
    n = int(np.linalg.norm(end - start)) + 1
    return Route.from_geometry(None, np.linspace(start, end, n))


def test_recording_route_keeps_a_single_leg_when_the_driving_follows_it():
    poses = [(x, 0.0, 0.0) for x in range(0, 101, 5)]
    route = recording_route(_straight_planner, poses)
    assert route is not None
    assert route.length == pytest.approx(100.0)
    assert np.allclose(route.centerline[0], [0.0, 0.0, 0.0])
    assert np.allclose(route.centerline[-1], [100.0, 0.0, 0.0])


def test_recording_route_splits_only_where_the_driving_diverges():
    # a detour past the leg from the first to the last pose: the leg is split at
    # the pose where the driving leaves it, and each half is planned on its own
    # - recursively - so the route is never fitted to the car's path
    poses = [(0.0, 0.0, 0.0), (25.0, 25.0, 0.0), (50.0, 50.0, 0.0),
             (75.0, 25.0, 0.0), (100.0, 0.0, 0.0)]
    route = recording_route(_straight_planner, poses)
    # the first leg leaves the x-axis at the second pose; the leg from there to
    # the end is still 31 m from the third pose, so it splits again (three legs)
    leg = 25.0 * np.sqrt(2.0)
    assert route.length == pytest.approx(2 * leg + 50.0 * np.sqrt(2.0), abs=1e-6)
    # the legs join end to end: each split pose lies on the joined route, exactly
    # where the leg before it ends
    for k, joint in enumerate(poses[1:-1]):
        assert route.distance(joint) == pytest.approx(0.0, abs=1e-6)
        assert route.progress(joint) == pytest.approx((k + 1) * leg, abs=1e-6)
    assert np.allclose(route.centerline[0], [0.0, 0.0, 0.0])
    assert np.allclose(route.centerline[-1], [100.0, 0.0, 0.0])
    # below the divergence tolerance there is no split: the single leg stands
    route = recording_route(_straight_planner, poses, max_divergence=60.0)
    assert route.length == pytest.approx(100.0)


def test_recording_route_needs_enough_legs_to_follow_the_driving():
    # the single leg between the recording's ends does not follow the detour, so
    # the recording only gets a route once there are enough legs to cover it: a
    # route the driving does not follow is worse than no route
    poses = [(0.0, 0.0, 0.0), (25.0, 25.0, 0.0), (50.0, 50.0, 0.0),
             (75.0, 25.0, 0.0), (100.0, 0.0, 0.0)]
    assert recording_route(_straight_planner, poses, max_legs=1, max_hops=1) is None
    # the leg splits where the driving leaves it the most, so two legs already
    # cover the detour
    route = recording_route(_straight_planner, poses, max_legs=2)
    assert route is not None
    assert route.length == pytest.approx(141.421356, abs=1e-6)
    # the default cap is what the datasets use, and it accepts this recording
    assert np.allclose(recording_route(_straight_planner, poses).centerline,
                       route.centerline)


def test_recording_route_rejects_a_leg_that_loops_off_the_driving():
    # a leg that passes close to every pose but spends most of its length
    # somewhere the car never went (the game looping around a one-way road): the
    # chain is split until every leg is where the driving actually was
    poses = [(x, 0.0, 0.0) for x in range(0, 101, 5)]

    def loop_planner(start, end):
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        if np.linalg.norm(end - start) > 20.0:
            mid = (start + end) / 2.0 + np.array([0.0, 200.0, 0.0])
            return Route.from_geometry(None, [start, mid, end])
        return Route.from_geometry(None, [start, end])

    route = recording_route(loop_planner, poses)
    assert route is not None
    assert route.length == pytest.approx(100.0, abs=1e-6)
    assert polyline_distances(route._pts, poses).max() <= ROUTE_DIVERGENCE_MAX
    assert polyline_distances(poses, route._pts).max() <= ROUTE_DIVERGENCE_MAX
    # a leg that cannot be split any further still gets the recording rejected,
    # and the hop chain is capped too
    assert recording_route(loop_planner, poses, max_legs=2, max_hops=2) is None


def test_recording_route_prefers_the_simplest_chain_of_legs():
    # deepening stops at the first budget that matches, so a recording the game
    # can plan in one leg never pays for the extra legs a split would need
    poses = [(x, 0.0, 0.0) for x in range(0, 101, 5)]
    calls = []

    def counting_planner(start, end):
        calls.append((tuple(start), tuple(end)))
        return _straight_planner(start, end)

    route = recording_route(counting_planner, poses)
    assert route.length == pytest.approx(100.0)
    assert len(calls) == 1


def test_recording_route_splits_a_leg_the_game_detours():
    # the game can plan a leg that loops around a one-way road: splitting at the
    # pose where the driving leaves that leg keeps every pose within the
    # tolerance, and the smallest matching chain is the one kept
    poses = [(x, 0.0, 0.0) for x in range(0, 101, 5)]

    def detour_planner(start, end):
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        if np.linalg.norm(end - start) > 40.0:
            mid = (start + end) / 2.0 + np.array([0.0, 60.0, 0.0])
            return Route.from_geometry(None, [start, mid, end])
        return Route.from_geometry(None, [start, end])

    route = recording_route(detour_planner, poses)
    assert route is not None
    assert polyline_distances(route._pts, poses).max() <= ROUTE_DIVERGENCE_MAX


def test_recording_route_splits_keep_every_leg_plannable():
    # the game plans nothing between two poses that are effectively the same
    # point, so a split that shaves a stub off one end of the recording loses the
    # whole chain: a split is pushed along until both halves have real road
    poses = [(x * 0.5, 0.0, 0.0) for x in range(101)]

    def stub_planner(start, end):
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        if np.linalg.norm(end - start) < 2.0:
            return None  # the ends are the same place: no path to plan
        if np.linalg.norm(end - start) > 30.0:
            bump = start + np.array([0.5, 40.0, 0.0])
            return Route.from_geometry(None, [start, bump, end])
        return Route.from_geometry(None, [start, end])

    route = recording_route(stub_planner, poses)
    assert route is not None
    assert polyline_distances(route._pts, poses).max() <= ROUTE_DIVERGENCE_MAX
    assert polyline_distances(poses, route._pts).max() <= ROUTE_DIVERGENCE_MAX
    # a recording shorter than two legs' worth of road cannot be split at all
    assert recording_route(stub_planner, poses, min_leg_arc=60.0) is None


def test_recording_route_hops_when_splitting_finds_no_chain():
    # the game only plans along the road between poses that sit on its graph's
    # nodes, spaced 20 m apart here, and only for hops that short: splitting at
    # the worst pose never lands on that grid, so the evenly spaced hop chain is
    # what gets this recording a route
    poses = [(x * 0.5, 0.0, 0.0) for x in range(201)]

    def node_planner(start, end):
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        on_nodes = (abs(start[0] % 20.0) < 1e-9 and abs(end[0] % 20.0) < 1e-9
                    and np.linalg.norm(end - start) <= 20.0)
        if on_nodes:
            return Route.from_geometry(None, [start, end])
        mid = (start + end) / 2.0 + np.array([0.0, 60.0, 0.0])
        return Route.from_geometry(None, [start, mid, end])

    route = recording_route(node_planner, poses)
    assert route is not None
    assert route.length == pytest.approx(100.0, abs=1e-6)
    assert polyline_distances(route._pts, poses).max() <= ROUTE_DIVERGENCE_MAX
    assert polyline_distances(poses, route._pts).max() <= ROUTE_DIVERGENCE_MAX
    # a recording the game plans nowhere near, at any spacing, stays route-less
    assert recording_route(lambda a, b: Route.from_geometry(
        None, [a, (np.asarray(a) + np.asarray(b)) / 2.0 + np.array([0.0, 60.0, 0.0]), b]),
        poses) is None


def test_recording_route_hops_beyond_the_split_leg_limit():
    # the splitter only gets so many legs (max_legs), but the hop chain is
    # allowed many more: this recording is only routable in 10 m hops, which
    # needs more legs than the split chain is given
    poses = [(x * 0.5, 0.0, 0.0) for x in range(193)]  # 96 m of arc

    def short_leg_planner(start, end):
        start = np.asarray(start, float)
        end = np.asarray(end, float)
        if np.linalg.norm(end - start) <= 10.0:
            return Route.from_geometry(None, [start, end])
        mid = (start + end) / 2.0 + np.array([0.0, 60.0, 0.0])
        return Route.from_geometry(None, [start, mid, end])

    route = recording_route(short_leg_planner, poses, max_legs=4)
    assert route is not None
    assert route.length == pytest.approx(96.0, abs=1e-6)
    assert polyline_distances(route._pts, poses).max() <= ROUTE_DIVERGENCE_MAX
    assert polyline_distances(poses, route._pts).max() <= ROUTE_DIVERGENCE_MAX
    # the hop chain is capped too: 96 m in 10 m hops is 10 legs
    assert recording_route(short_leg_planner, poses, max_legs=1, max_hops=9) is None


def test_recording_route_needs_a_planner():
    assert recording_route(lambda a, b: None, [(0, 0, 0), (10, 0, 0)]) is None
    assert recording_route(_straight_planner, [(0, 0, 0)]) is None
    assert recording_route(_straight_planner, []) is None


def test_trim_to_span_drops_the_path_behind_the_start():
    # the game anchors a path at the node nearest the source, which can sit
    # behind it: the route is the stretch between the ends, not the spur
    nodes = [(0.0, 10.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0),
             (30.0, 5.0, 0.0)]
    assert _trim_to_span(nodes, (10.0, 0.0, 0.0), (30.0, 5.0, 0.0)) == [
        (10.0, 0.0, 0.0), (20.0, 0.0, 0.0), (30.0, 5.0, 0.0)]
    # a path that genuinely runs away before coming back is left as it is
    nodes = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)]
    assert _trim_to_span(nodes, (0.0, 0.0, 0.0), (20.0, 0.0, 0.0)) == nodes
    assert _trim_to_span([(1, 1, 1)], (0, 0, 0), (2, 0, 0)) == [(1, 1, 1)]


def _fake_bng():
    class _Bng:
        connection = object()
    return _Bng()


def test_plan_route_game(monkeypatch):
    # plan_route_game defers the pathfinding to the game: it sends a
    # QueueLuaCommandGE running map.getPointToPointPath with the game's
    # parameters and builds a Route from the returned node positions
    from beamngpy.connection.comm_base import CommBase
    captured = {}

    def fake_send_recv(connection, rtype, **kwargs):
        captured["type"] = rtype
        captured["chunk"] = kwargs["chunk"]
        captured["resp"] = kwargs["resp"]
        return {"resp": "0.0,0.0,0.0;100.0,0.0,0.0;100.0,100.0,0.0"}

    monkeypatch.setattr(CommBase, "_send_recv", staticmethod(fake_send_recv))
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = plan_route_game(_fake_bng(), nav, (10, 0, 0), (100, 90, 0))
    assert route is not None
    assert captured["type"] == "QueueLuaCommandGE"
    assert captured["resp"] is True
    assert "map.getPointToPointPath" in captured["chunk"]
    # the game's parameters (one-way penalty 1e3, height bias 4)
    assert "1000.0" in captured["chunk"]
    assert route.length == pytest.approx(220.0, abs=0.01)
    assert np.allclose(route.centerline[0], (10.0, 0.0, 0.0))
    assert np.allclose(route.centerline[-1], (100.0, 90.0, 0.0))


def test_plan_route_game_no_path(monkeypatch):
    # an empty game response (no path) yields None
    from beamngpy.connection.comm_base import CommBase
    monkeypatch.setattr(CommBase, "_send_recv", staticmethod(
        lambda connection, rtype, **kwargs: {"resp": ""}))
    nav = Navigraph(_navigraph_data([((0, 0, 0), (10, 0, 0), 3.5)]))
    assert plan_route_game(_fake_bng(), nav, (0, 0, 0), (60, 0, 0)) is None


def test_display_route_game(monkeypatch):
    # display_route_game sends a QueueLuaCommandGE that calls the game's own
    # navigation (core_groundMarkers.setPath) with the goal and the game's
    # one-way penalty
    from beamngpy.connection.comm_base import CommBase
    captured = {}

    def fake_send_recv(connection, rtype, **kwargs):
        captured["type"] = rtype
        captured["chunk"] = kwargs["chunk"]
        return {"resp": "true"}

    monkeypatch.setattr(CommBase, "_send_recv", staticmethod(fake_send_recv))
    display_route_game(_fake_bng(), (100.0, 90.0, 5.0))
    assert captured["type"] == "QueueLuaCommandGE"
    assert "core_groundMarkers.setPath" in captured["chunk"]
    assert "vec3(100.0, 90.0, 5.0)" in captured["chunk"]
    assert "1000.0" in captured["chunk"]
    assert "lockFixedNodes" not in captured["chunk"]
    assert "decalDrawingDistance" not in captured["chunk"]


def test_display_route_game_pins_a_stretch_to_the_junctions_walked(monkeypatch):
    # a stretch of a walked route is pinned to the junctions it passed through,
    # so the game draws the road walked rather than pathfinding its own way to
    # the far end, and the decals reach further ahead than the game's 120 m
    from beamngpy.connection.comm_base import CommBase
    captured = {}

    def fake_send_recv(connection, rtype, **kwargs):
        captured["chunk"] = kwargs["chunk"]
        return {"resp": "true"}

    monkeypatch.setattr(CommBase, "_send_recv", staticmethod(fake_send_recv))
    display_route_game(_fake_bng(), (200.0, 0.0, 0.0),
                       through=[(50.0, 0.0, 0.0), (100.0, 0.0, 0.0),
                                (150.0, 0.0, 0.0), (200.0, 0.0, 0.0)],
                       decal_distance=300.0, decal_blend=240.0)
    chunk = captured["chunk"]
    assert ("vec3(50.0, 0.0, 0.0), vec3(100.0, 0.0, 0.0), "
            "vec3(150.0, 0.0, 0.0), vec3(200.0, 0.0, 0.0)") in chunk
    assert "lockFixedNodes = true" in chunk
    assert "core_groundMarkers.decalDrawingDistance = 300.0" in chunk
    assert "core_groundMarkers.decalBlendEnd = 240.0" in chunk


def test_rig_route_centerline_and_waypoints():
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    from beamng_tech_env.core.rig import VehicleRig

    class FakeVehicle:
        state = {"pos": [55.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
                 "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}

    rig = VehicleRig()
    rig.vehicle = FakeVehicle()
    rig.set_route(route)
    # the route centerline is served from the in-memory route (no navigraph
    # / beamng needed); the car at (55, 0, 0) sits on the line
    centerline, dist = rig.road_centerline()
    assert centerline.shape[1] == 2
    # only the stretch inside the panel is handed to the debug window, so the
    # overlay never runs off the BEV into the telemetry panel
    assert centerline.min() >= -1.0 and centerline.max() <= BEV_N + 1.0
    assert dist == pytest.approx(0.0, abs=0.05)
    assert rig.road_centerline_dist() == pytest.approx(0.0, abs=0.05)
    # the route waypoints (gates) in BEV grid units for the debug window:
    # only the next ~100 m of the route (the cleared and far gates are
    # dropped by Route.active_gates), with the gate state per gate. The car
    # at (55, 0, 0) is at progress 65 m, so the active gates are the next
    # ~100 m (70..165 m) - a proper subset of the 23 total gates.
    wps = rig.route_waypoints()
    assert 0 < wps["points"].shape[0] < 23
    assert wps["state"].shape == (wps["points"].shape[0],)
    assert (wps["state"] == 0).all()  # the first call only records progress
    rig.set_route(None)
    assert rig.route_waypoints() is None
    # no route: no centerline (never a road-surface fallback), NaN distance
    centerline, dist = rig.road_centerline()
    assert len(centerline) == 0
    assert np.isnan(dist)
    assert np.isnan(rig.road_centerline_dist())


def test_progress_on_route_needs_a_perpendicular_on_the_route():
    # the reward's progress: where the line through the car perpendicular to the
    # route meets the route. Past either end of the route, or outside the
    # corridor, that line meets nothing - the car has left the route, has no
    # progress to be credited with, and the episode is truncated there. progress
    # (the nearest route point) just saturates at the ends, so it cannot tell
    # the car has left
    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)])
    assert route.progress_on_route((10.0, 2.0, 0.0)) == pytest.approx(10.0)
    assert route.progress_on_route((10.0, -2.0, 0.0)) == pytest.approx(10.0)
    # at the corridor's edge it still counts, just outside it it does not
    assert route.progress_on_route(
        (10.0, ROUTE_PROGRESS_MAX_DIST, 0.0)) == pytest.approx(10.0)
    assert np.isnan(route.progress_on_route(
        (10.0, ROUTE_PROGRESS_MAX_DIST + 0.5, 0.0)))
    # the ends are extended by ROUTE_PROGRESS_END_MARGIN: a car a few metres
    # behind the spawn point, or a few metres past the finish, is still on the
    # route, with its progress clamped to the route's ends
    assert route.progress_on_route((-4.0, 1.0, 0.0)) == pytest.approx(0.0)
    assert route.progress_on_route((104.0, 1.0, 0.0)) == pytest.approx(100.0)
    # beyond the margin the perpendicular meets nothing: the car has left the
    # route, while the nearest-point progress and the route distance still work
    assert np.isnan(route.progress_on_route((-6.0, 1.0, 0.0)))
    assert np.isnan(route.progress_on_route((106.0, 1.0, 0.0)))
    assert route.progress((-6.0, 1.0, 0.0)) == pytest.approx(0.0)
    assert route.distance((-6.0, 1.0, 0.0)) == pytest.approx(6.083, abs=1e-3)
    # cached, like progress: the same position gives the same answer
    assert np.isnan(route.progress_on_route((-6.0, 1.0, 0.0)))
    # the margin is a parameter, so the ends can be shortened
    assert np.isnan(route.progress_on_route((-4.0, 1.0, 0.0), end_margin=2.0))
    # a route with a corner: the car behind the route's start is off both
    # segments but within the end margin, so it counts at the start
    corner = Route.from_geometry(None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0),
                                        (100.0, 100.0, 0.0)])
    assert corner.progress_on_route((-1.0, 5.0, 0.0)) == pytest.approx(0.0)
    assert np.isnan(corner.progress_on_route((-8.0, 5.0, 0.0)))
    # the car level with the second segment counts along it
    assert corner.progress_on_route((105.0, 5.0, 0.0)) == pytest.approx(105.0)
    # at a corner the perpendicular meets neither segment: the car is at that
    # corner of the route, so it still counts as being on it
    assert corner.progress_on_route((101.0, -1.0, 0.0)) == pytest.approx(100.0)
    # past the route's last point, within the margin, it is at the finish
    assert corner.progress_on_route((101.0, 101.0, 0.0)) == pytest.approx(200.0)
    # further than the margin past either end there is no progress at all
    assert np.isnan(corner.progress_on_route((-8.0, -1.0, 0.0)))
    assert np.isnan(corner.progress_on_route((101.0, 106.0, 0.0)))


def test_progress_past_a_vertex_is_not_held_at_the_vertex():
    # only the route's two outer ends are extended by the end margin. Extending
    # the first segment forwards past its end as well makes a car that has just
    # driven past the first vertex count at the vertex, and the anchor on the
    # progress from the previous step holds it there until the car is
    # end_margin metres past: a stretch of no progress on a route it is driving,
    # then a jump
    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0),
                                       (20.0, 0.0, 0.0)])
    assert route.progress_on_route((11.0, 0.0, 0.0)) == pytest.approx(11.0)
    s = 0.0
    for x in range(1, 20):
        s = route.progress_on_route((float(x), 0.0, 0.0), near_s=s,
                                   travel=(10.0, 0.0, 0.0))
        assert s == pytest.approx(float(x))
    # the outer ends still count, within the margin
    assert route.progress_on_route((-4.0, 0.0, 0.0)) == pytest.approx(0.0)
    assert route.progress_on_route((24.0, 0.0, 0.0)) == pytest.approx(20.0)
    assert np.isnan(route.progress_on_route((26.0, 0.0, 0.0)))


def test_progress_on_route_can_be_anchored_on_the_last_step():
    # a route that comes back close to a stretch it drove long ago: the nearest
    # route point is then the return leg, and the car reads as being 604 m into
    # a route it has just started. Anchoring the search on the progress from the
    # previous step keeps it on the stretch the car is driving
    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (300.0, 0.0, 0.0),
                                       (300.0, 4.0, 0.0), (0.0, 4.0, 0.0)])
    pos = (0.0, 3.0, 0.0)
    assert route.progress_on_route(pos) == pytest.approx(604.0)
    assert route.progress_on_route(pos, near_s=0.0) == pytest.approx(0.0)
    # the anchor is a search window (ROUTE_PROGRESS_TRACK_WINDOW), not a hard
    # limit: nothing near the anchor falls back to the global nearest point
    assert route.progress_on_route(pos, near_s=1000.0) == pytest.approx(604.0)
    # the tangent, and with it the attack angle, follows the same anchor: facing
    # +x is along the leg the car is on, and back along the return leg
    assert route.attack_angle(pos, (1.0, 0.0, 0.0), 0.0) == pytest.approx(0.0)
    assert abs(route.attack_angle(pos, (1.0, 0.0, 0.0), 604.0)) > 170.0


def test_a_short_double_back_is_told_apart_by_the_direction_of_travel():
    """An out and back over the same road puts two stretches where the car is,
    closer together in arc than the tracking window, so the anchor on its own
    cannot tell the legs apart and the progress alternates between them from
    step to step. The direction the car is travelling decides, and the progress
    then walks the route once instead of flipping back and forth."""
    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (25.0, 0.0, 0.0),
                                       (0.0, 0.0, 0.0)])
    s = 0.0
    for x in range(1, 26):
        s = route.progress_on_route((float(x), 0.0, 0.0), near_s=s,
                                    travel=(10.0, 0.0, 0.0))
        assert s == pytest.approx(float(x))
    for x in range(24, -1, -1):
        s = route.progress_on_route((float(x), 0.0, 0.0), near_s=s,
                                    travel=(-10.0, 0.0, 0.0))
        assert s == pytest.approx(50.0 - x)
    # part way along the out and back the two legs are the same distance from
    # the previous progress, so travel is all there is to go on
    assert route.progress_on_route((10.0, 0.0, 0.0), near_s=25.0,
                                   travel=(10.0, 0.0, 0.0)) == pytest.approx(10.0)
    assert route.progress_on_route((10.0, 0.0, 0.0), near_s=25.0,
                                   travel=(-10.0, 0.0, 0.0)) == pytest.approx(40.0)
    # a car standing still has no direction to judge by, so the leg it was on is
    # kept, and so is a car too slow to have a direction worth trusting
    assert route.progress_on_route((10.0, 0.0, 0.0), near_s=25.0) \
        == pytest.approx(10.0)
    assert route.progress_on_route((10.0, 0.0, 0.0), near_s=25.0,
                                   travel=(0.1, 0.0, 0.0)) == pytest.approx(10.0)


def test_gates_of_a_doubled_back_route_are_crossed_once():
    """The gate states come from the same anchored progress as the reward, so the
    return leg of an out and back does not read as driving back through gates the
    car has already passed."""
    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (25.0, 0.0, 0.0),
                                       (0.0, 0.0, 0.0)])
    for x in range(26):
        route.update_gates((float(x), 0.0, 0.0), travel=(10.0, 0.0, 0.0))
    for x in range(25, -1, -1):
        route.update_gates((float(x), 0.0, 0.0), travel=(-10.0, 0.0, 0.0))
    states = route.gate_states
    assert (states >= 0).all()
    assert int((states == 1).sum()) >= 4


def test_overlaps_find_every_stretch_the_route_drives_twice():
    """Route.overlaps compares every point of the route against every other point
    that lands within ROUTE_DOUBLE_DIST of it in the world, so a fold is found
    wherever it lies - at the start, in the middle - and not just between gates.
    The two stretches of a fold are reported as their arc extents. A route that
    crosses its own path at a right angle, passes 25 m beside a part of itself,
    runs under a bridge over it, or merely touches itself at one point is not
    driving that ground twice."""
    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0),
                                       (0.0, 0.0, 0.0), (0.0, 50.0, 0.0)])
    folds = route.overlaps()
    assert len(folds) == 1
    assert folds[0] == pytest.approx((0.0, 40.0, 60.0, 95.0), abs=10.0)

    # a spur in the middle of the route folds back over the ground 200 m in
    spur = Route.from_geometry(None, [(0.0, 0.0, 0.0), (200.0, 0.0, 0.0),
                                      (260.0, 0.0, 0.0), (200.0, 0.0, 0.0),
                                      (200.0, 60.0, 0.0)])
    folds = spur.overlaps()
    assert len(folds) == 1
    a_start, a_end, b_start, b_end = folds[0]
    assert 0.0 < a_start < 200.0 < a_end < b_start < b_end < spur.length

    crossing = Route.from_geometry(None, [(0.0, 0.0, 0.0), (40.0, 0.0, 0.0),
                                          (40.0, 40.0, 0.0), (0.0, 40.0, 0.0),
                                          (0.0, -20.0, 0.0)])
    assert crossing.overlaps() == []

    parallel = Route.from_geometry(None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0),
                                          (110.0, 25.0, 0.0), (210.0, 25.0, 0.0)])
    assert parallel.overlaps() == []

    bridge = Route.from_geometry(None, [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0),
                                        (60.0, 0.0, 10.0), (110.0, 0.0, 10.0)])
    assert bridge.overlaps() == []

    # a 6 m spur: ground the route touches but does not drive twice, since the
    # two stretches are only 10 m of arc apart
    touch = Route.from_geometry(None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0),
                                       (110.0, 0.0, 0.0), (104.0, 0.0, 0.0),
                                       (104.0, 50.0, 0.0)])
    assert touch.overlaps() == []
    assert Route.from_geometry(None, [(0.0, 0.0, 0.0), (600.0, 0.0, 0.0)]) \
        .overlaps() == []

    # widening the search to the BEV range finds stretches the car sees in one
    # scan even when they are not the same ground
    assert len(parallel.overlaps(max_dist=LIDAR_MAX_DIST)) == 1


def test_tangent_reads_past_a_short_stitch_join():
    """The game's polyline can join the car to the nearest graph node with a
    sub-metre segment that points back at the car. A car sitting on that stitch
    is not driving back along its route: the direction it is on is the stretch
    ahead, so the attack angle measures 0, not 180, for a spawn facing along the
    route. Segments of normal length still decide on their own."""
    route = Route.from_geometry(
        None, [(0.0, 0.0, 0.0), (-0.6, 0.0, 0.0), (40.0, 0.0, 0.0),
               (40.0, 40.0, 0.0)])
    assert route.attack_angle((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0) \
        == pytest.approx(0.0)
    assert abs(route.attack_angle((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.0)) \
        > 170.0
    # a segment of normal length is the route's own direction
    assert route.attack_angle((10.0, 0.0, 0.0), (1.0, 0.0, 0.0), 9.4) \
        == pytest.approx(0.0)
    # the stitch is at the route's start, so the spawn faces the way it goes
    assert route.start_direction() == pytest.approx([1.0, 0.0, 0.0])
    # a stitch right at the route's end has nothing ahead: the segment before it
    # decides
    route = Route.from_geometry(
        None, [(0.0, 0.0, 0.0), (40.0, 0.0, 0.0), (40.3, 0.0, 0.0)])
    assert route.tangent((40.3, 0.0, 0.0), 40.3) == pytest.approx([1.0, 0.0, 0.0])


def test_rig_route_progress_on_route():
    # the rig exposes the strict progress for the reward, and keeps the
    # nearest-point progress for the geometry and the gates
    from beamng_tech_env.core.rig import VehicleRig

    route = Route.from_geometry(None, [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)])

    class FakeVehicle:
        state = {"pos": [50.0, 3.0, 0.0], "vel": [0.0, 0.0, 0.0],
                 "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}

    rig = VehicleRig()
    rig.vehicle = FakeVehicle()
    rig.set_route(route)
    assert rig.route_progress_on_route() == pytest.approx(50.0)
    assert rig.route_progress() == pytest.approx(50.0)
    rig.vehicle.state["pos"] = [50.0, 100.0, 0.0]  # far off the route
    assert np.isnan(rig.route_progress_on_route())
    assert rig.route_progress() == pytest.approx(50.0)
    rig.set_route(None)
    assert np.isnan(rig.route_progress_on_route())

    # the attack angle on the route centerline: the signed angle between the
    # car's heading and the route direction at the car's position
    # (Route.tangent), 0 when aligned, ±180 when facing back
    nav = Navigraph(_navigraph_data([
        ((0, 0, 0), (100, 0, 0), 3.5, "A", "J"),
        ((100, 0, 0), (100, 100, 0), 3.5, "J", "B")]))
    route = _planned_route(nav, (10, 0, 0), (100, 90, 0))
    from beamng_tech_env.core.rig import VehicleRig

    class FakeVehicle:
        state = {"pos": [55.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
                 "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}

    rig = VehicleRig()
    rig.vehicle = FakeVehicle()
    rig.set_route(route)
    # the car at (55, 0, 0) sits on the A -> J segment: the route direction
    # is +x, so the angle is measured against +x
    state = rig.vehicle.state
    state["dir"] = [1.0, 0.0, 0.0]
    assert rig.route_attack_angle() == pytest.approx(0.0)
    state["dir"] = [-1.0, 0.0, 0.0]
    assert rig.route_attack_angle() == pytest.approx(180.0)
    state["dir"] = [0.0, 1.0, 0.0]
    assert rig.route_attack_angle() == pytest.approx(90.0)  # facing left
    state["dir"] = [0.0, -1.0, 0.0]
    assert rig.route_attack_angle() == pytest.approx(-90.0)  # facing right
    s = 0.5 ** 0.5
    state["dir"] = [s, s, 0.0]
    assert rig.route_attack_angle() == pytest.approx(45.0)
    # no route: NaN
    rig.set_route(None)
    assert np.isnan(rig.route_attack_angle())


def test_rig_route_corridor_cells():
    """The corridor the rig stamps on the BEV: the road the route runs on, shaded
    from the centerline out to its edges, and nothing at all with no route."""
    nav = Navigraph(_navigraph_data([((0, 0, 0), (100, 0, 0), 3.5, "A", "J")]))
    route = _planned_route(nav, (10, 0, 0), (90, 0, 0))
    from beamng_tech_env.core.rig import VehicleRig

    class FakeVehicle:
        state = {"pos": [0.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
                 "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}

    rig = VehicleRig()
    rig.vehicle = FakeVehicle()
    rig.set_route(route)
    corridor = rig._route_corridor(FakeVehicle.state)
    assert corridor.shape == (BEV_N, BEV_N) and corridor.dtype == np.uint8
    # a 3.5 m wide street with the car on the line: the corridor is several cells
    # wide, the start of the band on the line and the end at the road's edge.
    # The route starts 10 m ahead of the car, so a row ahead of it is on the road
    row = 21
    inside = np.flatnonzero(corridor[row])
    assert inside.size > 3
    assert corridor[row, inside.min()] == BEV_CORRIDOR_MAX
    assert corridor[row, inside.max()] == BEV_CORRIDOR_MAX
    assert corridor[row, BEV_N // 2] == BEV_CORRIDOR_MIN
    assert corridor[row, inside.min() - 1] == 0
    rig.set_route(None)
    assert rig._route_corridor(FakeVehicle.state) is None


def test_road_surface_corridor_outside_the_bev_range():
    # a route that never comes within the BEV range paints no corridor
    surface = RoadSurface(np.array([[200.0, 0.0, 0.0], [201.0, 0.0, 0.0]]),
                         [3.0, 3.0])
    assert not surface.corridor_grid([0.0, 0.0, 0.0]).any()


def _circle_line(radius, angle_deg, steps=400):
    """A circular arc of ``radius`` metres turning ``angle_deg`` degrees, sampled
    finely enough to stand for the corner a planned route runs through."""
    th = math.radians(angle_deg)
    t = np.linspace(0.0, th, steps)
    return np.column_stack([radius * np.sin(t), radius * (1.0 - np.cos(t)),
                            np.zeros(steps)])


def _tightest_radius(route, s, window):
    """The tightest radius the route's per-metre corner fitting finds between half
    a ``CORNER_READ_M`` behind arc length ``s`` and ``window`` metres ahead of it."""
    radii, _ = route._radius_fits(s - CORNER_READ_M / 2.0, s + window)
    if radii.size == 0:
        return math.inf
    radius = float(np.min(radii))
    return math.inf if math.isinf(radius) else max(radius, 1.0)


def test_ideal_speed_is_the_ceiling_on_a_straight():
    route = Route.from_geometry(None, np.array([(x, 0.0, 0.0)
                                                for x in range(401)], float))
    assert math.isinf(_tightest_radius(route, 200.0, 30.0))
    assert route.ideal_speed((200.0, 0.0, 0.0), 60.0, s=200.0) == IDEAL_SPEED_MAX_KPH


def test_ideal_speed_follows_the_corner_radius():
    """The tighter the bend, the slower the route asks for, down to the floor a
    hairpin gets so the car is never asked to stand still."""
    ideals = []
    for radius in (10.0, 20.0, 40.0):
        line = _circle_line(radius, 90.0)
        route = Route.from_geometry(None, line)
        s = radius * math.radians(90.0) / 2.0  # the car mid-corner
        mid = line[int(round(s / route.length * (line.shape[0] - 1)))]
        ideals.append(route.ideal_speed(mid, 60.0, s=s))
        assert _tightest_radius(route, s, route.lookahead(60.0)) == pytest.approx(
            radius, rel=1e-3)
    assert ideals[0] < ideals[1] < ideals[2]
    # the window is sampled at whole metres of arc, so the nearest sample to the
    # car is half a metre from where it actually is and the taper adds a little
    assert ideals[1] == pytest.approx(math.sqrt(CORNER_LAT_ACCEL * 20.0) * 3.6,
                                      rel=0.02)
    assert ideals[2] < IDEAL_SPEED_MAX_KPH


def test_ideal_speed_floors_at_a_hairpin():
    line = _circle_line(2.0, 180.0)
    route = Route.from_geometry(None, line)
    assert _tightest_radius(route, route.length / 2.0, route.lookahead(60.0)) < 5.0
    assert route.ideal_speed(line[200], 60.0, s=route.length / 2.0) == IDEAL_SPEED_MIN_KPH


def test_ideal_speed_slows_for_a_corner_that_is_still_ahead():
    """A straight that runs into a tight corner: the car starts being asked to
    slow down while the corner is still in front of it, not only once it is in
    it."""
    line = np.vstack([np.array([(x, 0.0, 0.0) for x in range(101)], float),
                      _circle_line(10.0, 90.0) + (100.0, 0.0, 0.0)])
    route = Route.from_geometry(None, line)
    # the corner is out of the window at all: the straight is the ceiling
    far = route.ideal_speed((5.0, 0.0, 0.0), 60.0, s=5.0)
    # 90 m ahead it is in the window, and the target is already coming down
    near = route.ideal_speed((95.0, 0.0, 0.0), 60.0, s=95.0)
    assert far == IDEAL_SPEED_MAX_KPH
    assert near < far

    # a car at the ceiling already needs more window than LOOKAHEAD_MAX_M allows,
    # so the window sits at the cap for it and for anything faster
    assert route.lookahead(140.0) == LOOKAHEAD_MAX_M
    assert route.lookahead(IDEAL_SPEED_MAX_KPH) == LOOKAHEAD_MAX_M


def test_ideal_speed_starts_dropping_at_the_braking_distance():
    """A car at the ceiling is asked to slow for a far corner as soon as braking
    for it stops being possible, not when the bend enters a shorter window."""
    line = np.vstack([np.array([(x, 0.0, 0.0) for x in range(201)], float),
                      _circle_line(1.0, 180.0) + (200.0, 0.0, 0.0)])
    route = Route.from_geometry(None, line)
    # the hairpin is 80 m ahead of the car at s=120: a car at the ceiling has to
    # be reading it by then, and the target is already below the ceiling there
    assert route.lookahead(IDEAL_SPEED_MAX_KPH) > 80.0
    assert route.ideal_speed((120.0, 0.0, 0.0), IDEAL_SPEED_MAX_KPH, s=120.0) < IDEAL_SPEED_MAX_KPH
    # far enough back that the car still has room, the ceiling stands
    assert route.ideal_speed((10.0, 0.0, 0.0), IDEAL_SPEED_MAX_KPH, s=10.0) == IDEAL_SPEED_MAX_KPH
    # and the target keeps falling as the corner closes, down to the floor
    targets = [route.ideal_speed((float(x), 0.0, 0.0), IDEAL_SPEED_MAX_KPH, s=float(x))
               for x in range(120, 204)]
    assert all(b <= a for a, b in zip(targets, targets[1:]))
    assert targets[-1] == pytest.approx(IDEAL_SPEED_MIN_KPH, abs=0.5)


def test_ideal_speed_ramps_down_to_a_bend_instead_of_snapping():
    # a bend is either inside the lookahead window or not, so a target read off
    # the tightest radius in the window alone jumps to the corner speed the
    # moment the bend enters it: tens of kph in one step of driving. Read as the
    # speed the car can still brake down to by the time it gets there, the target
    # falls metre by metre as the bend closes
    line = np.vstack([np.array([(x, 0.0, 0.0) for x in range(101)], float),
                      _circle_line(15.0, 90.0) + (100.0, 0.0, 0.0)])
    route = Route.from_geometry(None, line)
    ideals = [route.ideal_speed((float(x), 0.0, 0.0), 80.0, s=float(x))
              for x in range(55, 121)]
    # the bend is read from far enough off that the target has already started
    # coming down before the car reaches it, and it falls smoothly from there
    assert ideals[0] < IDEAL_SPEED_MAX_KPH
    assert max(abs(b - a) for a, b in zip(ideals, ideals[1:])) <= 3.0
    # mid-corner the target is the corner speed itself, floor aside
    assert ideals[-1] == pytest.approx(math.sqrt(CORNER_LAT_ACCEL * 15.0) * 3.6)
    assert ideals[0] > ideals[40] > ideals[-1]


def test_ideal_speed_ramps_back_up_after_a_corner():
    # the other side of the same problem: a car that has just come out of a
    # hairpin cannot be asked to be at the straight's ceiling in the next metre,
    # so the target rises with the room the car has had to speed up over
    line = np.vstack([np.array([(x, 0.0, 0.0) for x in range(101)], float),
                      _circle_line(4.0, 180.0) + (100.0, 0.0, 0.0),
                      np.array([(x, 8.0, 0.0) for x in range(101, 301)], float)])
    route = Route.from_geometry(None, line)
    ideals = [route.ideal_speed((0.0, 0.0, 0.0), 60.0, s=float(s))
              for s in range(112, 151)]
    assert ideals[0] < IDEAL_SPEED_MAX_KPH
    assert max(abs(b - a) for a, b in zip(ideals, ideals[1:])) <= 3.0
    assert ideals[-1] > ideals[0]
    # far enough past the hairpin for the car to have gotten up to speed, the
    # straight is back at the ceiling
    assert route.ideal_speed((0.0, 0.0, 0.0), 60.0, s=300.0) == pytest.approx(
        IDEAL_SPEED_MAX_KPH, abs=0.5)


def test_lookahead_reaches_the_braking_distance():
    """The window has to reach as far as the car needs to brake to the slowest
    corner the route can ask for, so the target starts coming down while the bend
    is still ahead instead of when the car is on top of it - and it never shrinks
    below what a car at the ceiling needs, so braking does not make the target
    snap back up. The band as it stands needs more than LOOKAHEAD_MAX_M from the
    ceiling down to the floor, so the window sits at that cap for any car at or
    above the ceiling."""
    route = Route.from_geometry(None, np.array([(x, 0.0, 0.0)
                                                for x in range(301)], float))
    v_max = IDEAL_SPEED_MAX_KPH / 3.6
    v_min = IDEAL_SPEED_MIN_KPH / 3.6
    ceiling_window = min(LOOKAHEAD_MAX_M,
                         LOOKAHEAD_MIN_M + (v_max * v_max - v_min * v_min)
                         / (2.0 * BRAKE_ACCEL))
    assert route.lookahead() == pytest.approx(ceiling_window)
    assert route.lookahead(IDEAL_SPEED_MAX_KPH) == pytest.approx(ceiling_window)
    # a slower car still reads the corner it is braking for
    assert route.lookahead(0.0) == pytest.approx(ceiling_window)
    assert route.lookahead(IDEAL_SPEED_MIN_KPH) == pytest.approx(ceiling_window)
    # a car over the ceiling reads as far ahead as one at it, up to the cap
    assert route.lookahead(120.0) >= route.lookahead(IDEAL_SPEED_MAX_KPH)
    # past the cap a faster car does not read the whole map ahead of it
    assert route.lookahead(1000.0) == LOOKAHEAD_MAX_M


def test_turn_ahead_is_the_heading_change_over_the_span():
    """The turn channel reads the road just in front of the car exactly: the
    heading the centerline gains across the span, metre by metre, so it never
    claims a turn bigger than the road makes."""
    line = _circle_line(20.0, 90.0)
    route = Route.from_geometry(None, line)
    s = 5.0
    pos = line[int(round(s / route.length * (line.shape[0] - 1)))]
    assert route.turn_ahead(pos, s=s) == pytest.approx(
        math.degrees(TURN_AHEAD_M / 20.0), abs=0.2)
    # the same arc mirrored is a right turn, so the channel is negative
    mirrored = np.column_stack([line[:, 0], -line[:, 1], line[:, 2]])
    right = Route.from_geometry(None, mirrored)
    assert right.turn_ahead((pos[0], -pos[1], 0.0), s=s) == pytest.approx(
        -math.degrees(TURN_AHEAD_M / 20.0), abs=0.2)
    # a straight has no turn to read
    straight = Route.from_geometry(None, [(x, 0.0, 0.0) for x in range(101)])
    assert straight.turn_ahead((50.0, 0.0, 0.0), s=50.0) == 0.0
    # a bend that turns the road more than a half turn over the span is stopped
    # at one
    hairpin = Route.from_geometry(None, _circle_line(3.0, 180.0))
    assert hairpin.turn_ahead(hairpin.centerline[0], s=0.0) == pytest.approx(
        180.0, abs=1.0)


def test_turn_ahead_counts_only_the_corner_the_span_reaches():
    """A 90 deg turn reads the part of itself the span covers, so nowhere along
    the approach does the channel report more than the 90 deg the road turns."""
    straight = np.array([(x, 0.0, 0.0) for x in range(31)], float)
    corner = _circle_line(6.0, 90.0) + (30.0, 0.0, 0.0)
    tail = np.array([(36.0, 6.0 + y, 0.0) for y in range(1, 21)], float)
    route = Route.from_geometry(None, np.vstack([straight, corner, tail]))
    # a span that ends before the corner starts reads no turn
    assert route.turn_ahead((15.0, 0.0, 0.0), s=15.0) == 0.0
    # the span starts 2 m into the corner and runs past it: the heading gains
    # the 2 / 6 rad it has already made up to the quarter turn
    assert route.turn_ahead((32.0, 0.0, 0.0), s=32.0) == pytest.approx(
        90.0 - math.degrees(2.0 / 6.0), abs=0.3)
    # nowhere along the route does it read more turn than the corner has
    turns = [route.turn_ahead((float(x), 0.0, 0.0), s=float(x))
             for x in range(0, 40)]
    assert max(abs(t) for t in turns) <= 90.0
    # at the mouth of the corner it is reading the corner, not the straight
    assert turns[30] > 85.0
