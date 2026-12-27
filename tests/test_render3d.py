"""The 3D view's maths and its rasterizer, without a game or a display.

``camera_basis`` builds the camera in the car frame, ``_clip_near`` cuts faces at
the near plane, ``car_faces`` scales the baked low-poly hull to the face the car
stands on, and ``render_view`` projects the road quads and that car and paints them
far-to-near, settling the car's own overlapping faces against a depth buffer. The
tests check the geometry (perspective, depth order, what falls outside the view) and
that a frame is cheap enough to draw every tick.
"""
import time

import numpy as np
import pytest

from beamng_tech_env.core.car_mesh import FACES, TYRE_FACES
from beamng_tech_env.core.constants import (
    CAM_BACK_M,
    CAM_HEIGHT_M,
    CAM_LOOK_AHEAD_M,
    CAM_NEAR_M,
    SPINE_MAX_NODES,
)
from beamng_tech_env.core.render3d import (
    _AXIS_LENGTH_M,
    _SKY,
    _clip_near,
    _outward,
    camera_basis,
    car_faces,
    quads_from_points,
    render_view,
    road_quads,
)
from beamng_tech_env.core.world import RoadSpine

cv2 = pytest.importorskip("cv2")

# an ego box standing on the origin plane: 4.6 m long, 1.9 wide, 1.38 tall
_EGO = np.array([[2.3, 0.95, 0.0], [2.3, 0.95, 1.38], [2.3, -0.95, 1.38],
                 [2.3, -0.95, 0.0], [-2.3, 0.95, 0.0], [-2.3, 0.95, 1.38],
                 [-2.3, -0.95, 1.38], [-2.3, -0.95, 0.0]], float)
# the face that box stands on, which is all the 3D panel needs to build the car
_BASE = _EGO[[0, 3, 7, 4]]


def _road(width=8.0, ahead=60.0, behind=20.0, step=5.0):
    """A flat ribbon of quads running along +x, ``width`` wide, at z = 0."""
    quads = []
    s = -behind
    while s + step <= ahead:
        quads.append([[s, width / 2, 0], [s, -width / 2, 0],
                      [s + step, -width / 2, 0], [s + step, width / 2, 0]])
        s += step
    return np.asarray(quads, float)


def test_camera_sits_behind_and_above_the_car_and_is_orthonormal():
    eye, forward, right, up, focal = camera_basis(540)
    np.testing.assert_allclose(eye, [-CAM_BACK_M, 0.0, CAM_HEIGHT_M], atol=1e-9)
    for axis in (forward, right, up):
        assert np.linalg.norm(axis) == pytest.approx(1.0)
    assert abs(float(np.dot(forward, right))) < 1e-9
    assert abs(float(np.dot(forward, up))) < 1e-9
    assert abs(float(np.dot(right, up))) < 1e-9
    assert np.dot(right, np.cross(forward, up)) == pytest.approx(1.0)
    assert focal > 0


def test_a_face_behind_the_camera_is_cut_or_dropped():
    behind = np.array([[-5.0, 0.0, 0.0], [-5.0, 1.0, 0.0], [-4.0, 1.0, 0.0]])
    assert _clip_near(behind, CAM_NEAR_M).shape[0] < 3
    straddling = np.array([[-1.0, 0.0, 0.0], [-1.0, 2.0, 0.0],
                          [3.0, 2.0, 0.0], [3.0, 0.0, 0.0]])
    clipped = _clip_near(straddling, CAM_NEAR_M)
    assert clipped.shape[0] >= 3
    assert clipped[:, 0].min() >= CAM_NEAR_M - 1e-9


def test_nothing_in_the_world_leaves_the_panel_empty():
    """With no road and no car there is nothing to draw but the car's own frame, so
    the panel is empty apart from the axis stubs at its origin."""
    img = render_view(cv2, np.empty((0, 4, 3)), None, 320, 240)
    assert img.shape == (240, 320, 3)
    eye, forward, right, up, focal = camera_basis(240)
    rel = -eye
    depth = float(rel @ forward)
    x = int(round(160 + focal * (rel @ right) / depth))
    y = int(round(120 - focal * (rel @ up) / depth))
    drawn = np.nonzero((img != np.array(_SKY, np.uint8)).any(axis=2))
    assert drawn[0].size > 0
    assert abs(drawn[0] - y).max() <= 40 and abs(drawn[1] - x).max() <= 40


def _painted(img):
    """The pixels that are not the empty-sky background, as a (height, width) bool."""
    return (img != np.array(_SKY, np.uint8)).all(axis=2)


def test_the_road_and_the_car_are_both_painted():
    img = render_view(cv2, _road(), _EGO, 540, 540)
    painted = _painted(img)
    assert painted.sum() > 5000
    # the ribbon fills the lower part of the panel: a point straight down from
    # the camera is well below the picture's middle
    assert painted[img.shape[0] - 20, img.shape[1] // 2]
    # the empty sky above the horizon stays sky
    assert not painted[0, img.shape[1] // 2]


def test_the_car_is_drawn_over_the_road_under_it():
    """Painter's order: the ego box is nearer than the road, so the road does not
    hide the car where the two overlap."""
    img = render_view(cv2, _road(), _EGO, 540, 540)
    plain = render_view(cv2, _road(), None, 540, 540)
    on_ego = _painted(render_view(cv2, np.empty((0, 4, 3)), _EGO, 540, 540))
    changed = (img != plain).all(axis=2)
    assert changed.sum() > 500
    assert (on_ego & changed).sum() > 500


def test_the_beam_readings_are_drawn_as_rays_out_of_the_car():
    """Every beam reading is a ray from the car painted over the road: the picture
    changes where the rays run, the tip of a ray lands where its end point projects
    to, and a ray wholly behind the eye is not drawn at all."""
    size = 540
    beams = np.array([[[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
                      [[0.0, 0.0, 0.0], [0.0, 6.0, 0.0]],
                      [[0.0, 0.0, 0.0], [-30.0, 0.0, 0.0]]])
    lit = render_view(cv2, _road(), _EGO, size, size, None, beams)
    bare = render_view(cv2, _road(), _EGO, size, size)
    changed = (lit != bare).all(axis=2)
    assert changed.sum() > 30

    eye, forward, right, up, focal = camera_basis(size)

    def pixel(point):
        rel = np.asarray(point, float) - eye
        depth = float(rel @ forward)
        return (int(round(size / 2.0 + focal * (rel @ right) / depth)),
                int(round(size / 2.0 - focal * (rel @ up) / depth)))

    tip = pixel([30.0, 0.0, 0.0])
    assert changed[max(tip[1] - 3, 0):tip[1] + 4,
                   max(tip[0] - 3, 0):tip[0] + 4].any()
    np.testing.assert_array_equal(
        render_view(cv2, _road(), _EGO, size, size, None,
                   [[[-20.0, 0.0, 0.0], [-30.0, 0.0, 0.0]]]), bare)


def test_every_channel_point_is_marked_where_the_camera_sees_it():
    """The margin points the channels carry are the samples the model is handed,
    so each one gets a translucent green marker: the marker is green-dominant
    wherever it lands, a point behind the eye gets none, and a channel slot with
    nothing in it is not marked."""
    size = 540
    points = np.array([[[10.0, -2.5, 0.0], [10.0, 2.5, 0.0]],
                       [[40.0, -2.5, 0.0], [40.0, 2.5, 0.0]]])
    marked = render_view(cv2, quads_from_points(points), _EGO, size, size,
                         obs_points=(points, None))
    bare = render_view(cv2, quads_from_points(points), _EGO, size, size)
    eye, forward, right, up, focal = camera_basis(size)

    def pixel(point):
        rel = np.asarray(point, float) - eye
        depth = float(rel @ forward)
        return (int(round(size / 2.0 + focal * (rel @ right) / depth)),
                int(round(size / 2.0 - focal * (rel @ up) / depth)))

    for point in points.reshape(-1, 3):
        x, y = pixel(point)
        patch = marked[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
        green = (patch[..., 1] > patch[..., 0]) & (patch[..., 1] > patch[..., 2])
        assert green.any(), f"no green marker at {(x, y)} for {point}"
    assert (marked != bare).any()
    # the empty slots of a fixed-size channel are not road and get no marker
    empty = render_view(cv2, quads_from_points(points), _EGO, size, size,
                        obs_points=(np.zeros((4, 2, 3), float), None))
    np.testing.assert_array_equal(empty, bare)
    # a point behind the camera is not on the panel at all
    behind = render_view(cv2, quads_from_points(points), _EGO, size, size,
                         obs_points=(np.array([[-40.0, 0.0, 0.0]]), None))
    np.testing.assert_array_equal(behind, bare)


def test_a_marker_stays_visible_under_the_car():
    """Markers are drawn last, over the road and the hull alike: a sample the
    car is standing on is still shown, so the panel reports what the policy is
    handed rather than what happens to be in front of it."""
    size = 540
    car = render_view(cv2, np.empty((0, 4, 3)), _EGO, size, size)
    marked = render_view(cv2, np.empty((0, 4, 3)), _EGO, size, size,
                        obs_points=(np.array([[0.0, 0.0, 0.7]]), None))
    changed = (marked != car).all(axis=2)
    assert changed.sum() > 0
    tint = marked[changed]
    assert (tint[:, 1] > tint[:, 0]).all() and (tint[:, 1] > tint[:, 2]).all()
    # translucent rather than a solid blob: the blend keeps the hull behind it
    assert (tint[:, 2] > 0).any() and (tint[:, 0] > 0).any()


def test_distance_shrinks_a_road_point_toward_the_horizon():
    """The far end of a straight road converges toward the middle of the panel
    while the near end spreads out - the perspective the renderer is meant to
    give the flat ribbon."""
    quads = np.array([[[2.0, 4.0, 0.0], [2.0, -4.0, 0.0],
                       [6.0, -4.0, 0.0], [6.0, 4.0, 0.0]],
                      [[50.0, 4.0, 0.0], [50.0, -4.0, 0.0],
                       [54.0, -4.0, 0.0], [54.0, 4.0, 0.0]]])
    img = render_view(cv2, quads, None, 640, 640)
    painted = _painted(img)
    rows = np.nonzero(painted.any(axis=1))[0]
    # the near quad paints much lower on the panel than the far one
    assert rows.max() - rows.min() > 50


def test_the_empty_waypoints_of_a_short_road_draw_nothing():
    """The fixed-size channel's spare rows carry no road, so rendering the
    padded points paints exactly the road the real waypoints make - no spur from
    the end of the road back through the car."""
    spine = RoadSpine(np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0],
                               [18.0, 0.0, 0.0]]), [4.0, 4.0, 4.0])
    points = np.zeros((SPINE_MAX_NODES, 2, 3), float)
    points[:spine.num_nodes] = spine.margins()
    assert quads_from_points(points).shape == spine.quads().shape
    np.testing.assert_array_equal(render_view(cv2, points, _EGO, 320, 320),
                                  render_view(cv2, spine.quads(), _EGO, 320, 320))


def test_the_two_sides_of_the_road_are_stitched_into_one_ribbon():
    """The quads made by the chain of waypoints ahead of the car and the chain behind
    it meet at the car's own cross-section, so the drawn surface has no gap where the
    car stands and no spur running back through it from the empty rows."""
    front = np.array([[[0.0, 4.0, 0.0], [0.0, -4.0, 0.0]],
                      [[10.0, 4.0, 0.0], [10.0, -4.0, 0.0]],
                      [[20.0, 4.0, 0.0], [20.0, -4.0, 0.0]]])
    back = np.zeros((3, 2, 3), float)
    back[1] = [[-10.0, 4.0, 0.0], [-10.0, -4.0, 0.0]]
    stitched = road_quads(front, back)
    assert stitched.shape == (3, 4, 3)
    # the front chain makes its two quads, the empty rows behind it make none, and
    # the car's cross-section is closed against the first waypoint that has road
    np.testing.assert_array_equal(stitched[:2], quads_from_points(front))
    np.testing.assert_array_equal(stitched[2], [[0.0, 4.0, 0.0], [0.0, -4.0, 0.0],
                                               [-10.0, -4.0, 0.0], [-10.0, 4.0, 0.0]])
    # a road that does not reach behind the car at all draws just its front side
    assert road_quads(front, np.zeros((3, 2, 3))).shape == (2, 4, 3)
    whole = np.vstack([quads_from_points(front),
                       [[[0.0, 4.0, 0.0], [0.0, -4.0, 0.0],
                         [-10.0, -4.0, 0.0], [-10.0, 4.0, 0.0]]]])
    np.testing.assert_array_equal(render_view(cv2, stitched, _EGO, 320, 320),
                                  render_view(cv2, whole, _EGO, 320, 320))


def test_the_car_frame_is_drawn_at_the_point_the_road_is_measured_from():
    """Every road coordinate the model is handed is measured in the car's own frame,
    so the panel draws that frame: its origin on the road under the middle of the car,
    with a stub of each axis out of it in Blender's colours - forward red, left green,
    up blue - drawn over the car rather than under it."""
    size = 540
    bare = render_view(cv2, np.empty((0, 4, 3)), None, size, size)
    eye, forward, right, up, focal = camera_basis(size)

    def pixel(point):
        rel = np.asarray(point, float) - eye
        depth = float(rel @ forward)
        return (int(round(size / 2.0 + focal * (rel @ right) / depth)),
                int(round(size / 2.0 - focal * (rel @ up) / depth)))

    # BGR: red is the blue channel, green the green one, blue the red one
    colours = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
    for axis, colour in enumerate(colours):
        for part in (0.6, 0.9):
            x, y = pixel(np.eye(3)[axis] * _AXIS_LENGTH_M * part)
            patch = bare[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
            assert (patch == np.array(colour, np.uint8)).any(), \
                f"no {axis} stub at {(x, y)}"
    # drawn last, so a stub shows over the car it starts inside
    car = render_view(cv2, np.empty((0, 4, 3)), _EGO, size, size)
    x, y = pixel([0.0, 0.0, 0.0])
    assert tuple(car[y, x]) in colours

def test_a_frame_is_cheap_enough_to_render_every_tick():
    """The panel is redrawn every tick of the display thread, so a frame has to
    stay well under a frame budget - with the sample markers on it, the way the
    window actually draws it."""
    road = _road(ahead=40.0, behind=20.0, step=1.5)
    samples = np.array([[[d, 4.0, 0.0], [d, -4.0, 0.0]] for d in
                        (-4.0, -2.0, 0.0, 1.0, 2.0, 4.0, 7.0, 12.0, 20.0, 33.0)])
    render_view(cv2, road, _EGO, 540, 540, obs_points=(samples, None))
    start = time.perf_counter()
    for _ in range(20):
        render_view(cv2, road, _EGO, 540, 540, obs_points=(samples, None))
    per_frame = (time.perf_counter() - start) / 20
    assert per_frame < 0.02, f"3D view took {per_frame * 1000:.1f} ms per frame"


def test_the_camera_follows_the_travel_direction_not_the_nose():
    """The view is aimed where the car is going, and the eye sits behind it along
    that same direction, so a drifting car is seen turned in the picture."""
    travel = np.array([0.0, 1.0, 0.0])  # the car is sliding to its own left
    eye, forward, right, up, focal = camera_basis(540, travel)
    np.testing.assert_allclose(eye, [-CAM_BACK_M * travel[0],
                                     -CAM_BACK_M * travel[1], CAM_HEIGHT_M],
                               atol=1e-9)
    target = np.array([CAM_LOOK_AHEAD_M * travel[0], CAM_LOOK_AHEAD_M * travel[1],
                       0.0])
    np.testing.assert_allclose(forward, (target - eye) / np.linalg.norm(target - eye),
                               atol=1e-9)
    assert float(np.dot(eye, travel)) < 0.0  # the eye is behind the car
    assert np.dot(eye, np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0)
    # a direction too small to be a direction falls back to the heading
    np.testing.assert_allclose(camera_basis(540, [0.0, 0.0, 0.0])[1],
                               camera_basis(540)[1], atol=1e-9)


def test_the_view_runs_down_the_road_the_car_is_going_along():
    """A ribbon ahead of the car, seen down its length, sits in the middle of the
    panel; seen from the side it runs off to one edge of it."""
    quads = np.array([[[x, -4.0, 0.0], [x, 4.0, 0.0], [x + 10.0, 4.0, 0.0],
                       [x + 10.0, -4.0, 0.0]] for x in range(0, 40, 10)])

    def painted_extent(travel):
        img = render_view(cv2, quads, None, 640, 640, np.array(travel, float))
        painted = _painted(img)
        cols = np.nonzero(painted.any(axis=0))[0]
        assert cols.size
        return float(cols.mean()), int(painted.sum())

    head_on = painted_extent([1.0, 0.0, 0.0])
    side_on = painted_extent([0.0, 1.0, 0.0])
    assert abs(head_on[0] - 320.0) < 60.0
    assert side_on[0] > 320.0 + 60.0


def test_the_car_is_the_baked_hull_with_four_tyres():
    """The panel's car is the low-poly hull baked into the package, stretched to
    the box the game reports: a body with its greenhouse, the six faces of that
    greenhouse in glass, and a tyre standing on the road at each corner."""
    faces = car_faces(_BASE, 1.38)
    assert len(faces) == len(FACES) + 4 * len(TYRE_FACES)
    kinds = {kind for _, kind in faces}
    assert kinds == {"car", "glass", "wheel"}
    glass = [v for v, kind in faces if kind == "glass"]
    assert len(glass) == 6  # the windscreen, the rear glass and the two side rows
    wheels = [v for v, kind in faces if kind == "wheel"]
    assert len(wheels) == 4 * len(TYRE_FACES)  # each tyre is a solid prism
    assert any(v[:, 2].min() == pytest.approx(0.0) for v in wheels)
    for verts in wheels:
        assert verts[:, 2].min() >= -1e-9  # no tyre sinks through the road
    for verts, kind in faces:
        assert verts[:, 2].min() >= -1e-9
        assert verts[:, 2].max() <= 1.38 + 1e-9
        if kind != "wheel":
            assert verts[:, 0].max() <= 2.3 + 1e-9 and verts[:, 0].min() >= -2.3 - 1e-9
            assert verts[:, 1].max() <= 0.95 + 1e-9
    roof = [v for v, kind in faces if kind == "car" and np.allclose(v[:, 2], 1.38)]
    assert roof and roof[0][:, 0].max() < 2.3  # the roof is smaller than the base
    assert max(abs(v[:, 1]).max() for v in wheels) > 0.9  # the tyres stand proud
    assert not car_faces(np.zeros((4, 3)), 1.38)


def test_the_steering_turns_the_front_tyres_only():
    """The front tyres swing with the steering the model is handed, while the rear
    ones keep pointing straight ahead, so the panel shows the car turned rather
    than sliding."""
    straight = car_faces(_BASE, 1.38)
    turned = car_faces(_BASE, 1.38, np.deg2rad(50.0))

    def axles(faces):
        wheels = [v for v, kind in faces if kind == "wheel"]
        front = [v for v in wheels if float(v[:, 0].mean()) > 0.0]
        back = [v for v in wheels if float(v[:, 0].mean()) <= 0.0]
        return front, back

    front_s, back_s = axles(straight)
    front_t, back_t = axles(turned)
    assert len(front_s) == len(front_t) == len(back_s) == len(back_t) == 20
    for still, swung in zip(back_s, back_t):
        np.testing.assert_allclose(still, swung)  # the rear axle does not move
    assert max(float(np.abs(s - t).max()) for s, t in zip(front_s, front_t)) > 0.2
    # the axle of a turned tyre no longer points straight out to the side
    for group in (front_t[:10], front_t[10:]):
        cap = group[5]
        assert len(cap) == 8  # the flat face of the tyre
        axis = _outward(cap) / np.linalg.norm(_outward(cap))
        assert abs(axis[0]) > 0.5
    for group in (front_s[:10], front_s[10:]):
        axis = _outward(group[5]) / np.linalg.norm(_outward(group[5]))
        assert abs(axis[0]) < 1e-6


def test_the_car_is_rounded_in_rather_than_a_box():
    """The hull is narrower at the roof than at the road and lower at the nose and
    tail than at the greenhouse, so the car paints strictly less than the bounding
    box the game reports around it."""
    size = 640
    box = np.array([[[2.3, -0.95, 0.0], [2.3, 0.95, 0.0], [2.3, 0.95, 1.38],
                     [2.3, -0.95, 1.38]],
                    [[-2.3, -0.95, 0.0], [-2.3, 0.95, 0.0], [-2.3, 0.95, 1.38],
                     [-2.3, -0.95, 1.38]],
                    [[-2.3, -0.95, 1.38], [-2.3, 0.95, 1.38], [2.3, 0.95, 1.38],
                     [2.3, -0.95, 1.38]],
                    [[-2.3, -0.95, 0.0], [-2.3, 0.95, 0.0], [2.3, 0.95, 0.0],
                     [2.3, -0.95, 0.0]],
                    [[-2.3, -0.95, 0.0], [-2.3, -0.95, 1.38], [2.3, -0.95, 1.38],
                     [2.3, -0.95, 0.0]],
                    [[-2.3, 0.95, 0.0], [-2.3, 0.95, 1.38], [2.3, 0.95, 1.38],
                     [2.3, 0.95, 0.0]]])
    def painted(img):
        return int((img != _SKY).any(axis=2).sum())
    car = render_view(cv2, np.empty((0, 4, 3)), _BASE, size, size,
                      np.array([0.707, 0.707, 0.0]), car_height=1.38)
    assert painted(render_view(cv2, box, None, size, size)) > painted(car)
    assert len({tuple(c) for c in car.reshape(-1, 3)} - {_SKY}) > 4
    # more than one flat silhouette: body, glass, tyres and their outlines


def test_the_road_the_car_sits_on_never_cuts_the_car():
    """A road segment between the camera and the car is nearer than the car, but
    it is the surface the car rests on: painting it over the car would slice a
    piece off it, so the car is drawn last. The outlined pixels of the car are left
    out, since an anti-aliased edge blends with whatever lies under it."""
    quads = np.array([[[-30.0, -6.0, 0.0], [-30.0, 6.0, 0.0],
                       [30.0, 6.0, 0.0], [30.0, -6.0, 0.0]]])
    size = 640
    alone = render_view(cv2, np.empty((0, 4, 3)), _BASE, size, size, car_height=1.38)
    img = render_view(cv2, quads, _BASE, size, size, car_height=1.38)
    body = cv2.erode(((alone != _SKY).any(axis=2) * 255).astype(np.uint8),
                     np.ones((3, 3), np.uint8), iterations=2)
    # the corner markers are on the car in both pictures, but they are translucent,
    # so each one takes the colour behind it: the road shows through them
    markers = (img[..., 1] > img[..., 0]) & (img[..., 1] > img[..., 2])
    inside = np.nonzero((body > 0) & ~markers)
    assert inside[0].size > 1000
    np.testing.assert_array_equal(img[inside[0], inside[1]],
                                  alone[inside[0], inside[1]])
