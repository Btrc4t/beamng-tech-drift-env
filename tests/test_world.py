"""Pure-math tests for the vector world (no game needed).

``RoadSpine`` reduces the route's road to a connected chain of trapezoids whose
nodes carry the road's half-width, ``spine_fidelity`` measures how much the
simplification hides, and ``spine_surface_iou`` checks the chain against the
raster the on-road test actually uses. ``ego_local_corners`` and
``box_world_corners`` place the car's bounding box.
"""
import math

import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    BEV_N,
    SPINE_BEHIND_M,
    SPINE_DRAW_STEP_M,
    SPINE_MAX_NODES,
    SPINE_NODE_MIN_M,
    SPINE_RADIUS_M,
    WORLD_SCHEMA,
)
from beamng_tech_env.core.render3d import road_quads
from beamng_tech_env.core.roads import Route
from beamng_tech_env.core.world import (
    BOX_BOTTOM,
    BOX_FACES,
    BOX_ORDER,
    RoadSpine,
    box_extents,
    box_world_corners,
    build_spine,
    ego_local_corners,
    ground_box,
    ground_origin,
    ground_point,
    road_sides,
    spine_fidelity,
    spine_stats,
    spine_surface_iou,
    to_bev_frame,
    to_car_frame,
    world_record,
    write_obj,
)


def _route(points, half_widths):
    return Route.from_geometry(None, np.asarray(points, float),
                               half_widths=np.asarray(half_widths, float))


def _straight(length=400, half=3.0):
    return _route([[float(i), 0.0, 0.0] for i in range(length)], [half] * length)


def _hairpin(radius=6.0, half=4.0, run=150):
    """A road that runs in, turns through a half circle and runs back out beside
    the way it came: the tightest turn a route can hold."""
    pts, widths = [], []
    for i in range(run):
        pts.append([float(i), 0.0, 0.0])
        widths.append(half)
    for i in range(1, int(math.pi * radius) + 1):
        a = i / radius
        pts.append([run + radius * math.sin(a), -radius * (1 - math.cos(a)), 0.0])
        widths.append(half)
    for i in range(run):
        pts.append([run + i, -2 * radius, 0.0])
        widths.append(half)
    return _route(pts, widths)


def _covers(quads, point):
    """Whether any trapezoid of a ribbon contains ``point``."""
    x, y = point[0], point[1]
    for quad in quads:
        poly = np.asarray(quad)[:, :2]
        inside = False
        for k in range(4):
            x0, y0 = poly[k]
            x1, y1 = poly[(k + 1) % 4]
            if y0 == y1:
                continue
            if (y0 > y) != (y1 > y) and x0 + (y - y0) * (x1 - x0) / (y1 - y0) > x:
                inside = not inside
        if inside:
            return True
    return False


def _car_axes(route, index):
    """``(pos, fwd, left, arc)`` at one point of the route's centerline."""
    line = route.centerline
    pos = line[index]
    tangent = line[index + 1] - line[index - 1]
    fwd = tangent / np.linalg.norm(tangent)
    left = np.cross([0, 0, 1], fwd)
    arc = float(np.linalg.norm(np.diff(line[:index + 1], axis=0), axis=1).sum())
    return pos, fwd, left / np.linalg.norm(left), arc


def test_straight_road_needs_few_nodes():
    route = _straight(400)
    spine = build_spine(route)
    devs, werrs = spine_fidelity(spine, route.centerline, route.road_half_widths)
    assert spine.num_nodes < 25
    assert max(devs) <= 0.5
    assert max(werrs) == 0.0
    assert spine_stats(spine).startswith("18 nodes / 17 quads")


def test_a_curve_costs_more_nodes_than_a_straight_of_the_same_length():
    straight = build_spine(_straight(251))
    arc = _route([[100.0 + 40.0 * np.cos(i / 40.0), 40.0 * np.sin(i / 40.0), 0.0]
                 for i in range(251)], [3.0] * 251)
    curved = build_spine(arc)
    assert curved.num_nodes > straight.num_nodes
    devs, _ = spine_fidelity(curved, arc.centerline, arc.road_half_widths)
    # the spine may hide at most the flatten tolerance of a bend
    assert max(devs) <= 0.5


def test_spine_covers_the_same_cells_as_the_exact_road():
    route = _route([[float(i), 6.0 * np.sin(i / 25.0), 0.0] for i in range(400)],
                   [3.0] * 400)
    spine = build_spine(route)
    pos, fwd, left, _ = _car_axes(route, 200)
    # the cells the exact ribbon covers and the cells the simplified chain covers
    # are the same set: what a chord cuts off a bend is under the tolerance
    assert spine_surface_iou(spine, route, pos, fwd, left) > 0.95
    pos, fwd, left, arc = _car_axes(route, 200)
    window = spine.window(arc)
    # the exact ribbon over the same stretch of route, rasterized the same way
    line = route.centerline[window.src[0]:window.src[-1] + 1]
    widths = route.road_half_widths[window.src[0]:window.src[-1] + 1]
    ribbon = RoadSpine(line, widths).cell_mask(pos, fwd, left)
    cells = window.cell_mask(pos, fwd, left)
    # the window covers essentially the same road as the exact ribbon within the
    # grid, and it definitely covers the cell the car sits in
    union = int((cells | ribbon).sum())
    assert union and int((cells & ribbon).sum()) / union > 0.95
    assert cells[BEV_N // 2, BEV_N // 2]


def test_window_reaches_the_radius_ahead_and_keeps_a_short_tail_behind():
    route = _straight(400)
    spine = build_spine(route)
    window = spine.window(200.0)
    # ahead the window reaches the radius; behind it keeps only SPINE_BEHIND_M of
    # route, so the chain spans the circle in front and a short tail behind
    assert abs(window.pts[0][0] - (200.0 - SPINE_BEHIND_M)) < 1e-9
    assert abs(window.pts[-1][0] - (200.0 + SPINE_RADIUS_M)) < 1e-9
    assert abs(window.s[-1] - (SPINE_RADIUS_M + SPINE_BEHIND_M)) < 1e-9
    assert window.num_nodes < spine.num_nodes
    # at the ends of the road the window is clamped to the road, never past it:
    # at the start the whole radius lies ahead, at the end only the tail behind
    assert spine.window(0.0).s[-1] == SPINE_RADIUS_M
    assert spine.window(400.0).s[-1] == SPINE_BEHIND_M
    # a pose past the end of the road is read as the car standing at that end
    assert spine.window(5000.0).s[-1] == SPINE_BEHIND_M
    # a different radius or tail gives a different window
    small = spine.window(200.0, radius=5.0, behind=2.0)
    assert small.s[-1] == 7.0
    assert small.num_nodes < window.num_nodes


def test_the_radius_is_measured_in_space_not_along_the_route():
    """A road that runs out, loops back and runs off again is carried for more
    route than the radius, because what counts is how far each waypoint really
    is from the car."""
    spine = RoadSpine([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [40.0, 40.0, 0.0],
                       [0.0, 40.0, 0.0], [-40.0, 40.0, 0.0],
                       [-80.0, 40.0, 0.0]], [4.0] * 6)
    window = spine.window(0.0)
    # the carried arc is longer than the radius, yet every waypoint is inside it
    assert window.s[-1] > SPINE_RADIUS_M
    distances = np.linalg.norm(window.pts - spine.pts[0], axis=1)
    assert distances.max() <= SPINE_RADIUS_M + 1e-9
    # it ends exactly where the road crosses the circle: the node beyond it is
    # moved onto the circle rather than dropped
    assert distances[-1] == pytest.approx(SPINE_RADIUS_M)
    # the cut lands 36 m past the node before it, far outside the spacing, so the
    # road is carried as three waypoints: the car, the bend, the cut
    assert window.num_nodes == 3


def test_waypoints_bunched_within_the_spacing_collapse_to_the_last_one():
    """A cut at the edge of the radius, or a busy junction, can leave waypoints a
    metre apart. They are dropped whole - a waypoint is the pair of margin points
    drawn as one quad - and only the last waypoint of the bunch is kept."""
    spine = RoadSpine([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                       [20.0, 0.0, 0.0], [21.0, 0.0, 0.0], [40.0, 0.0, 0.0]],
                      [4.0] * 6)
    spaced = spine.spaced()
    np.testing.assert_allclose(spaced.pts, [[2.0, 0.0, 0.0], [21.0, 0.0, 0.0],
                                           [40.0, 0.0, 0.0]])
    # both margin points of a kept waypoint stay together, and every quad left
    # still has area
    assert spaced.margins().shape == (spaced.num_nodes, 2, 3)
    for quad in spaced.quads():
        assert np.linalg.norm(np.cross(quad[1] - quad[0], quad[2] - quad[1])) > 1.0
    # a bunch is removed as a group of waypoints, never as one point of the pair
    # that makes a quad
    assert len(spine.margins()) - len(spaced.margins()) == 3
    # every window comes out spaced inside it, so a cut landing next to an existing
    # node does not put a waypoint on top of it; the ends of the window are where the
    # road is cut, so the first step of the chain may be shorter than the spacing
    route = _route([[float(i), 5.0 * np.sin(i / 18.0), 0.0] for i in range(1200)],
                   [3.0] * 1200)
    window = build_spine(route).window(600.0)
    gaps = np.linalg.norm(np.diff(window.pts, axis=0), axis=1)
    assert gaps[1:].min() >= SPINE_NODE_MIN_M


def test_collapsing_close_waypoints_does_not_lose_the_road():
    """A tight bend sampled at metre scale is one bunch, and the few waypoints
    left describe the same road the dense chain does."""
    line = [[float(i), 3.0 * np.sin(i / 6.0), 0.0] for i in range(60)]
    widths = [3.0] * 60
    route = _route(line, widths)
    spine = RoadSpine(line, widths)
    merged = spine.spaced()
    assert merged.num_nodes < spine.num_nodes
    pos, fwd, left, _ = _car_axes(route, 30)
    assert spine_surface_iou(merged, route, pos, fwd, left) > 0.9


def test_thinning_stays_under_a_node_cap_without_losing_the_road():
    route = _route([[float(i), 5.0 * np.sin(i / 18.0), 0.0] for i in range(1200)],
                   [3.0] * 1200)
    spine = build_spine(route)
    assert spine.num_nodes > SPINE_MAX_NODES
    pos, fwd, left, arc = _car_axes(route, 600)
    window = spine.window(arc)
    assert window.num_nodes <= SPINE_MAX_NODES
    assert window.thinned() is window
    thin = window.thinned(max_nodes=4)
    assert thin.num_nodes == 4
    # forcing the cap costs accuracy, but not much: a chord over a bend still
    # covers the road it replaces. A whole radius each way is twice the road the
    # cap used to have to describe, so the loss is a little larger
    assert spine_surface_iou(thin, route, pos, fwd, left) > 0.80
    # thinning keeps the provenance, so fidelity can still be measured
    devs, _ = spine_fidelity(thin, route.centerline, route.road_half_widths)
    assert len(devs) == 3
    assert thin.pts[0].tolist() == window.pts[0].tolist()
    assert thin.pts[-1].tolist() == window.pts[-1].tolist()


def test_quads_are_connected_and_carry_the_road_width():
    spine = build_spine(_straight(100, half=4.0))
    quads = spine.quads()
    assert quads.shape == (spine.num_nodes - 1, 4, 3)
    # consecutive quads share the edge at the node between them
    for i in range(quads.shape[0] - 1):
        np.testing.assert_allclose(quads[i][2], quads[i + 1][1], atol=1e-9)
        np.testing.assert_allclose(quads[i][3], quads[i + 1][0], atol=1e-9)
    # every quad is as wide as the road it stands for
    for quad in quads:
        assert abs(np.linalg.norm(quad[0] - quad[1]) - 8.0) < 1e-6


def test_the_ribbon_does_not_draw_road_under_a_car_that_left_it():
    """A car that has cut the corner of a hairpin is off the road, and the ribbon
    the 3D panel draws must not put road under it. The first line of the channel
    used to be a cross-section invented across the car, which painted over ground
    the on-road rule has just called off-road."""
    route = _hairpin()
    spine = build_spine(route)
    pos, fwd, left, _ = _car_axes(route, 180)
    car = pos - left * 6.0                       # 6 m past the road's edge
    axes = np.column_stack([fwd, left, [0.0, 0.0, 1.0]])
    assert not route.on_road(car)
    for step in (None, SPINE_DRAW_STEP_M):
        front, back = road_sides(spine, car, axes, step=step)
        assert not _covers(road_quads(front, back), (0.0, 0.0))
    # the road is still drawn where it really is, beside the car
    front, back = road_sides(spine, car, axes, step=SPINE_DRAW_STEP_M)
    foot = spine.arc_at(car)
    cross = to_car_frame(spine.cross_section(foot + 1.0)[0], car, axes)
    assert _covers(road_quads(front, back), cross[:2])


def test_the_drawn_chain_keeps_the_corner_the_ladder_cuts_off():
    """The ladder's lines are up to 21 metres of route apart, so joining them with
    straight chords leaves out the road at the inside of a bend. The chain the panel
    draws is sampled every SPINE_DRAW_STEP_M metre of route and keeps it."""
    route = _hairpin()
    spine = build_spine(route)
    pos, fwd, left, _ = _car_axes(route, 159)
    axes = np.column_stack([fwd, left, [0.0, 0.0, 1.0]])
    ladder = road_sides(spine, pos, axes)
    drawn = road_sides(spine, pos, axes, step=SPINE_DRAW_STEP_M)
    assert drawn[0].shape[0] > ladder[0].shape[0]
    corner = np.array([151.5, -13.75, 0.0])      # road the ladder's chord skips
    assert route.on_road(corner)
    local = to_car_frame(corner, pos, axes)[:2]
    assert _covers(road_quads(*drawn), local)
    assert not _covers(road_quads(*ladder), local)


def test_cell_mask_only_grows_outwards():
    route = _straight(100, half=1.0)
    spine = build_spine(route)
    pos, fwd, left, _ = _car_axes(route, 50)
    tight = spine.cell_mask(pos, fwd, left)
    loose = spine.cell_mask(pos, fwd, left, reach=2.0)
    assert (tight & ~loose).sum() == 0
    assert loose.sum() > tight.sum()
    assert tight.shape == (BEV_N, BEV_N)


def test_egobox_round_trips_through_the_car_frame():
    corners = np.array([[3, 1, 0], [3, 1, 1.5], [3, -1, 1.5], [3, -1, 0],
                        [-3, 1, 0], [-3, 1, 1.5], [-3, -1, 1.5], [-3, -1, 0]],
                       float)
    pos, rot = np.array([10.0, 20.0, 0.0]), np.eye(3)
    local = ego_local_corners(corners, pos, rot)
    assert box_extents(local) == pytest.approx((6.0, 2.0, 1.5))
    np.testing.assert_allclose(box_world_corners(local, pos, rot), corners,
                               atol=1e-9)
    bev = to_bev_frame(box_world_corners(local, pos, rot), pos, rot[:, 0],
                       rot[:, 1], rot[:, 2])
    np.testing.assert_allclose(bev, local, atol=1e-9)


def test_world_record_is_serialisable_and_stamped():
    spine = build_spine(_straight(120))
    corners = np.array([[3, 1, 0], [3, 1, 1.5], [3, -1, 1.5], [3, -1, 0],
                        [-3, 1, 0], [-3, 1, 1.5], [-3, -1, 1.5], [-3, -1, 0]],
                       float)
    window = spine.window(60.0)
    record = world_record(window, ego_local=corners,
                          ego_world=corners + [60, 0, 0],
                          pose=([60, 0, 0], [1, 0, 0], [0, 1, 0]))
    assert record["schema"] == WORLD_SCHEMA
    assert record["units"] == "m"
    assert record["obstacles"] == []
    assert len(record["ego"]["corners_car_frame"]) == len(BOX_ORDER)
    assert len(record["spine"]["nodes"]) == window.num_nodes
    assert len(BOX_FACES) == 6


def test_write_obj_writes_one_face_per_shape(tmp_path):
    spine = build_spine(_straight(100))
    quads = spine.window(50.0).quads()
    corners = np.array([[3, 1, 0], [3, 1, 1.5], [3, -1, 1.5], [3, -1, 0],
                        [-3, 1, 0], [-3, 1, 1.5], [-3, -1, 1.5], [-3, -1, 0]],
                       float)
    path = tmp_path / "world.obj"
    faces = write_obj(path, quads, [corners])
    text = path.read_text()
    assert faces == quads.shape[0] + 6
    assert text.count("f ") == faces
    assert text.count("v ") == 4 * quads.shape[0] + 8


def test_spine_needs_two_nodes():
    with pytest.raises(ValueError):
        RoadSpine(np.array([[0, 0, 0], [1, 0, 0]]), [3.0])
    spine = RoadSpine(np.array([[0, 0, 0], [10, 0, 0]]), [3.0, 4.0])
    assert spine.s[-1] == pytest.approx(10.0)
    assert spine.num_nodes == 2


def test_margins_are_the_two_edges_of_the_road():
    spine = build_spine(_straight(100, half=4.0))
    edges = spine.margins()
    assert edges.shape == (spine.num_nodes, 2, 3)
    # a flat road running along x: left margin at y = +4, right at -4
    np.testing.assert_allclose(edges[:, 0], spine.pts + np.array([0, 4, 0]),
                               atol=1e-9)
    np.testing.assert_allclose(edges[:, 1], spine.pts - np.array([0, 4, 0]),
                               atol=1e-9)
    # the quads are nothing but consecutive margin pairs joined up
    quads = spine.quads()
    np.testing.assert_allclose(quads[:, 0], edges[:-1, 0], atol=1e-9)
    np.testing.assert_allclose(quads[:, 1], edges[:-1, 1], atol=1e-9)
    np.testing.assert_allclose(quads[:, 2], edges[1:, 1], atol=1e-9)
    np.testing.assert_allclose(quads[:, 3], edges[1:, 0], atol=1e-9)
    # so the road's width is readable off the points alone
    np.testing.assert_allclose(np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1),
                              8.0, atol=1e-6)


def test_a_banked_road_tilts_its_margins_with_the_bank():
    tilt = np.deg2rad(30.0)
    up = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
    spine = RoadSpine([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], [3.0, 3.0],
                      up=[up, up])
    edges = spine.margins()
    side = np.cross(up, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(edges[0, 0], 3.0 * side, atol=1e-9)
    np.testing.assert_allclose(edges[0, 1], -3.0 * side, atol=1e-9)
    # the line across the road lies in the tilted surface: square to the bank,
    # not level, so one margin sits higher than the other
    assert abs(float(np.dot(edges[0, 0] - edges[0, 1], up))) < 1e-9
    assert edges[0, 0][2] > edges[0, 1][2]


def test_ground_origin_is_the_middle_of_the_box_bottom():
    corners = np.array([[3, 1, 0], [3, 1, 1.5], [3, -1, 1.5], [3, -1, 0],
                        [-3, 1, 0], [-3, 1, 1.5], [-3, -1, 1.5], [-3, -1, 0]],
                       float)
    np.testing.assert_allclose(ground_origin(corners), [0.0, 0.0, 0.0],
                               atol=1e-9)
    # a box whose bounding box is not centred on the car's reference point
    shifted = corners + np.array([1.0, -0.5, 0.2])
    np.testing.assert_allclose(ground_origin(shifted), [1.0, -0.5, 0.2],
                               atol=1e-9)
    box = ground_box(shifted)
    assert box[list(BOX_BOTTOM)][:, 2].max() == pytest.approx(0.0)
    assert box[list(BOX_FACES[4])][:, 2].min() == pytest.approx(1.5)
    # the same point, seen from wherever the box is placed
    np.testing.assert_allclose(ground_point(shifted, [10.0, 20.0, 5.0],
                                           np.eye(3)), [11.0, 19.5, 5.2],
                               atol=1e-9)


def test_to_car_frame_undoes_placing_the_box():
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    origin = np.array([5.0, 5.0, 1.0])
    local = np.array([[2.0, 1.0, 0.5], [0.0, 0.0, 0.0]])
    world = origin + local @ rot.T
    np.testing.assert_allclose(to_car_frame(world, origin, rot), local, atol=1e-9)
    # a stack of quads comes back with the shape it went in
    quads = np.tile(local, (3, 4, 1))
    assert to_car_frame(quads, origin, rot).shape == quads.shape


def test_world_record_leads_with_the_margin_points():
    spine = build_spine(_straight(120, half=2.5))
    window = spine.window(60.0)
    record = world_record(window, pose=([60, 0, 0], [1, 0, 0], [0, 1, 0]))
    edges = record["spine"]["edges"]
    assert len(edges) == window.num_nodes
    assert all(len(pair) == 2 and all(len(point) == 3 for point in pair)
               for pair in edges)


def test_surface_at_reads_the_road_under_a_point_on_the_route():
    """The height of the ribbon where the car stands, which is what levels the
    drawn road with the car's ground plane. The arc is measured along the spine's
    own polyline, so it lands where the window that cuts the spine cuts it."""
    spine = RoadSpine([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                      [3.0, 3.0, 3.0])
    pt, half, normal, _src, tangent = spine.surface_at(15.0)
    assert pt[0] == pytest.approx(15.0)
    assert pt[2] == pytest.approx(0.0)
    assert half == pytest.approx(3.0)
    assert np.linalg.norm(normal) == pytest.approx(1.0)
    # a graded spine keeps its slope: half way up the climbing segment, the
    # surface is half its rise
    graded = RoadSpine([[0.0, 0.0, 0.0], [20.0, 0.0, 2.0]], [3.0, 3.0])
    assert graded.surface_at(graded.s[1] / 2.0)[0][2] == pytest.approx(1.0)
    # the arc is clamped to the ends of the spine, so a car past either end still
    # gets a surface rather than nothing
    assert spine.surface_at(-5.0)[0][0] == pytest.approx(0.0)
    assert spine.surface_at(100.0)[0][0] == pytest.approx(20.0)
