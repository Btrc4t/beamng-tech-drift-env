"""The vector world drawn as a real 3D view, with nothing but numpy and cv2.

``render_view`` takes the two things the world model actually carries - the road
as the margin points of its waypoints, joined into a chain of trapezoids, and the
car as the four corners of the face it stands on, both in the car's own frame -
and rasterizes them from a camera behind and above the car, aimed along the
direction the car is travelling. It is a plain perspective projection: build the
camera basis, transform the vertices, clip what falls behind the near plane, paint
the road far-to-near, then the car on top of it. A waypoint with no road - both of
its points at zero - joins to nothing, so the ribbon stops where the road does.

That is the whole trick. There is no lighting and no scene graph: a few dozen
polygons per frame, the road's already computed by
:class:`beamng_tech_env.core.world.RoadSpine` and the car is the hull baked into
:mod:`beamng_tech_env.core.car_mesh`, scaled by :func:`car_faces` to whatever
box the game reports, since nothing over tcom delivers the driving vehicle's own
mesh. So a frame costs a couple of matrix multiplies and a handful of polygon
fills. The display thread calls it every tick and still drops frames rather than
holding up the agent loop.

Every point handed in is ``(forward, left, up)`` in metres relative to the
origin of the car frame (see :func:`world.ego_box_frame` for where that origin
is), which is also the origin the camera is placed in: only the camera's heading
changes between frames, so the car turns in the picture when it drifts while the
road it is on stays down the middle.
"""
import numpy as np

from beamng_tech_env.core.car_mesh import FACES, TYRE_FACES, TYRE_PLACES, TYRE_VERTS, VERTS
from beamng_tech_env.core.constants import (
    CAM_BACK_M,
    CAM_FOV_DEG,
    CAM_HEIGHT_M,
    CAM_LOOK_AHEAD_M,
    CAM_NEAR_M,
    LIDAR_MAX_DIST,
)

_UP = np.array([0.0, 0.0, 1.0])  # the car frame's vertical axis

# BGR: the road surface reads as a cool grey-blue that lightens toward the
# car, its margins as a pale line, the car as a warm solid with a bright
# outline, its tyres as dark discs and its glass a shade darker than the body -
# all distinct from the grayscale BEV this panel used to show
_ROAD_FACE = (52, 78, 96)
_ROAD_EDGE = (200, 220, 240)
_EGO_FACE = (70, 130, 210)
_EGO_EDGE = (255, 255, 255)
_WHEEL_FACE = (26, 30, 36)
_WHEEL_EDGE = (86, 96, 106)
_GLASS_FACE = (44, 74, 120)
_SKY = (24, 26, 30)
_FACE_COLORS = {"road": _ROAD_FACE, "car": _EGO_FACE,
                "wheel": _WHEEL_FACE, "glass": _GLASS_FACE}
_EDGE_COLORS = {"road": _ROAD_EDGE, "car": _EGO_EDGE,
                "wheel": _WHEEL_EDGE, "glass": _EGO_EDGE}
_DEPTH_LIGHT_M = 45.0  # (m) over how far the road dims with distance
# the beam rays read the same way they do on the BEV panel: near red, far green
_BEAM_DOT_PX = 2
_CAR_HEIGHT_M = 1.4  # (m) the roof height assumed when a view carries none
# (deg) the road wheels turn at full lock: nothing over tcom reports the road
# wheel angle, so the normalised steering channel is read against this
_STEER_MAX_DEG = 50.0
_BODY_VERTS = np.array(VERTS, float)
_TYRE_VERTS = np.array(TYRE_VERTS, float)
_TYRE_PLACES = np.array(TYRE_PLACES, float)


def camera_basis(height, travel=None):
    """The camera in the car frame: ``eye, forward, right, up, focal``.

    The eye sits CAM_BACK_M behind the car along ``travel`` and CAM_HEIGHT_M
    above its ground plane, looking at a point CAM_LOOK_AHEAD_M ahead along the
    same direction, so the view points where the car is going rather than where
    its nose points: a drifting car shows up turned in the picture while the road
    it is on still runs down the middle of the view. ``travel`` is the unit
    direction in ``(forward, left, up)`` car-frame metres (the rig reports the
    heading turned by the drift angle); without it the view follows the heading.
    ``right`` is the cross product of the view direction with the frame's vertical
    axis, which keeps the horizon level however the car banks, and ``focal`` maps
    a metre at unit depth to that many pixels.
    """
    direction = np.asarray(travel, float) if travel is not None else None
    if direction is None or direction.shape != (3,) \
            or np.linalg.norm(direction) < 1e-6:
        direction = np.array([1.0, 0.0, 0.0])
    else:
        direction = direction / np.linalg.norm(direction)
    eye = -CAM_BACK_M * direction + CAM_HEIGHT_M * _UP
    forward = CAM_LOOK_AHEAD_M * direction - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, _UP)
    right /= max(np.linalg.norm(right), 1e-9)
    up = np.cross(right, forward)
    focal = (height / 2.0) / np.tan(np.deg2rad(CAM_FOV_DEG) / 2.0)
    return eye, forward, right, up, focal


def quads_from_points(points):
    """The road surface as one trapezoid per segment, from ``(K, 2, 3)`` points.

    ``points`` is one chain of the road: two margin points per waypoint, left and
    right, ordered along it. A waypoint whose two points are both zero is not a place
    on the road at all - it is the empty slot the tensor uses when a side has fewer
    waypoints than it holds - so it is skipped together with any segment touching it.
    Consecutive surviving waypoints share an edge, so the ribbon stays connected.
    """
    pts = np.asarray(points, float)
    if pts.ndim != 3 or pts.shape[1:] != (2, 3) or pts.shape[0] < 2:
        return np.zeros((0, 4, 3), float)
    real = np.nonzero(np.abs(pts).sum(axis=(1, 2)) > 0.0)[0]
    pairs = [(i, j) for i, j in zip(real[:-1], real[1:]) if j == i + 1]
    if not pairs:
        return np.zeros((0, 4, 3), float)
    quads = np.empty((len(pairs), 4, 3), float)
    for k, (i, j) in enumerate(pairs):
        quads[k, 0] = pts[i, 0]
        quads[k, 1] = pts[i, 1]
        quads[k, 2] = pts[j, 1]
        quads[k, 3] = pts[j, 0]
    return quads


def road_quads(front, back):
    """The road as trapezoids, from the two chains of margin points the car carries.

    ``front`` is the road in front of the car, starting with the cross-section the
    road makes where the middle of its base projects onto it, and ``back`` the road
    behind it, each ordered outward from the car. The two chains join at that
    cross-section: its pair is closed against the first waypoint behind the car, so
    the surface is one ribbon rather than two strips with a gap where the car stands.
    """
    quads = quads_from_points(front)
    behind = np.asarray(back, float)
    if behind.ndim != 3 or behind.shape[1:] != (2, 3):
        return quads
    real = np.nonzero(np.abs(behind).sum(axis=(1, 2)) > 0.0)[0]
    if not real.size:
        return quads
    quads = np.vstack([quads, quads_from_points(behind)])
    car = np.asarray(front, float)
    if car.ndim == 3 and car.shape[0] and np.abs(car[0]).sum() > 0.0:
        far = behind[real[0]]
        quads = np.vstack([quads,
                           np.array([car[0, 0], car[0, 1], far[1], far[0]]).reshape(1, 4, 3)])
    return quads


def _clip_near(poly, near):
    """The camera-space polygon cut at ``depth >= near``, as (depth, right, up).

    Clipping happens in camera space, where the near plane is simply
    ``depth = near``: a face the camera sits inside is cut where its edges
    cross the plane, so a quad straddling the eye still shows the piece of it
    that is in front.
    """
    kept = []
    count = poly.shape[0]
    for i in range(count):
        cur, nxt = poly[i], poly[(i + 1) % count]
        d0, d1 = cur[0], nxt[0]
        if d0 >= near:
            kept.append(cur)
        if (d0 - near) * (d1 - near) < 0:
            t = (d0 - near) / (d0 - d1)
            kept.append(cur + t * (nxt - cur))
    return np.asarray(kept)


def car_faces(base, height=None, steer=0.0):
    """The car standing on the road, from the four corners of its base.

    ``base`` is the bottom face of the car's bounding box in the car frame, and
    ``height`` the metres from the ground to its roof. The hull baked into
    :mod:`beamng_tech_env.core.car_mesh` is stretched along each axis to that
    box, so the car keeps the model's shape - low nose, low tail, greenhouse in
    the middle - at whatever size the game reports for the vehicle driving.
    ``steer`` is the road-wheel angle (radians, positive to the left) the front
    tyres are turned by; the rear ones keep pointing straight ahead.
    """
    base = np.asarray(base, float)
    length = float(base[:, 0].max() - base[:, 0].min())
    width = float(base[:, 1].max() - base[:, 1].min())
    height = float(height) if height is not None else _CAR_HEIGHT_M
    if length <= 0.0 or width <= 0.0 or height <= 0.0:
        return []
    origin = np.array([float(base[:, 0].mean()), float(base[:, 1].mean()), 0.0])
    scale = np.array([length, width, height])

    body = origin + _BODY_VERTS * scale
    faces = [(body[list(idx)], kind) for idx, kind in FACES]
    for place in _TYRE_PLACES:
        # the tyre is turned about the vertical line through its axle, in metres,
        # so the angle is the angle the wheels of the car actually take
        axle = origin + place * scale
        local = _TYRE_VERTS * scale
        if place[0] > 0.0 and steer:
            cos, sin = np.cos(steer), np.sin(steer)
            local = np.stack([local[:, 0] * cos - local[:, 1] * sin,
                              local[:, 0] * sin + local[:, 1] * cos,
                              local[:, 2]], axis=1)
        tyre = axle + local
        faces.extend((tyre[list(idx)], "wheel") for idx in TYRE_FACES)
    return faces


def _outward(verts):
    """Newell's normal of a polygon, pointing the way its vertices wind around it."""
    fan = verts[1:-1] - verts[0]
    return np.cross(fan, verts[2:] - verts[0]).sum(axis=0)


def _paint_face(cv2, img, zbuffer, screen, color, edge, depth, normal, point, eye,
                basis, focal, cx, cy, width, height):
    """Fill one face of the car only where it is the nearest surface at each pixel.

    ``normal`` and ``point`` are the face's plane in the car frame, ``screen`` its
    projected corners. The depth of the plane at a pixel comes from the plane
    equation, so a face loses only the pixels a nearer face already covers rather
    than the whole face, which is what keeps a tyre solid where a panel behind it
    would otherwise show through.
    """
    x0 = max(int(screen[:, 0].min()) - 1, 0)
    x1 = min(int(screen[:, 0].max()) + 2, width)
    y0 = max(int(screen[:, 1].min()) - 1, 0)
    y1 = min(int(screen[:, 1].max()) + 2, height)
    if x1 <= x0 or y1 <= y0:
        return
    # the corners are held inside the patch, each axis on its own: clipping both
    # columns against the x bounds would collapse the face into a band
    pts = np.stack([np.clip(screen[:, 0], x0 - 1, x1),
                    np.clip(screen[:, 1], y0 - 1, y1)], axis=1)
    pts = (pts - np.array([x0, y0])).astype(np.int32).reshape(-1, 1, 2)
    patch = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(patch, [pts], 255)
    along = float(normal @ basis[0])
    sideways = normal @ basis[1]
    vertical = normal @ basis[2]
    start = float(normal @ (point - eye))
    rows = (cy - np.arange(y0, y1)) / focal
    cols = (np.arange(x0, x1) - cx) / focal
    # a pixel sees the plane where the ray through it meets it: the ray runs from
    # the eye along ``forward + cols * right + rows * up``, so the distance along
    # it is where the plane equation is satisfied
    along_pixel = along + rows[:, None] * vertical + cols[None, :] * sideways
    if abs(along) < 1e-6:
        plane_depth = np.full(patch.shape, depth)
    else:
        plane_depth = np.where(np.abs(along_pixel) > 1e-6, start / along_pixel, depth)
    shown = (patch > 0) & (plane_depth < zbuffer[y0:y1, x0:x1])
    if not shown.any():
        return
    pixels = img[y0:y1, x0:x1]
    pixels[shown] = color
    zbuffer[y0:y1, x0:x1][shown] = plane_depth[shown]
    outline = np.zeros_like(patch)
    cv2.polylines(outline, [pts], True, 255, 1)
    pixels[(outline > 0) & shown] = edge


def _faces(road, ego, car_height=None, steer=0.0):
    """Every drawable face as ``(vertices, kind)`` in car-frame metres.

    The road contributes one trapezoid per spine segment, the car its hull and its
    four tyres, the front ones turned by ``steer``. Nothing else is drawn: the
    world the model carries is exactly these two shapes.
    """
    faces = []
    for quad in np.asarray(road, float):
        if quad.shape[0] >= 3:
            faces.append((quad, "road"))
    if ego is not None:
        ego = np.asarray(ego, float)
        if ego.ndim == 2 and ego.shape[0] >= 4:
            lowest = ego[:, 2] <= float(ego[:, 2].min()) + 1e-9
            base = ego[lowest] if int(lowest.sum()) >= 4 else ego[:4]
            height = float(ego[:, 2].max() - ego[:, 2].min()) if ego.shape[0] > 4 \
                else car_height
            faces.extend(car_faces(base, height, steer))
    return faces


def _clip_segment(cam, near):
    """The part of a two-point ray in front of ``near``, as camera coordinates.

    ``cam`` is the ray's ``(start, end)`` in ``(depth, right, up)`` camera space.
    A ray that starts behind the eye (a beam pointing at the car from behind) is
    cut where it crosses the near plane, so it still shows the stretch of it the
    camera can see; a ray entirely behind it is dropped.
    """
    start, end = cam[0], cam[1]
    d0, d1 = float(start[0]), float(end[0])
    if d0 < near and d1 < near:
        return None
    if d0 < near:
        t = (near - d0) / (d1 - d0)
        return np.stack([start + t * (end - start), end])
    if d1 < near:
        t = (d1 - near) / (d1 - d0)
        return np.stack([start, end + t * (start - end)])
    return cam


def _beam_color(dist):
    """Near readings red, far ones green, the same ramp the BEV panel's rays use."""
    t = min(max(float(dist) / LIDAR_MAX_DIST, 0.0), 1.0)
    return (0, int(255 * t), int(255 * (1.0 - t)))


def _draw_beams(cv2, img, beams, eye, forward, right, up, focal, cx, cy):
    """Each beam's reading as a ray out of the car, drawn on top of the scene.

    ``beams`` is ``(N, 2, 3)``: the start and end point of every ray in car-frame
    metres. The rays are drawn last so they read over the road and the car: they
    are the readings the policy is handed, not geometry in the scene, and a beam
    cut short shows as a dot where it stops instead of a line that runs on.
    """
    for start, end in np.asarray(beams, float):
        rel = np.stack([start - eye, end - eye], axis=0)
        cam = np.stack([rel @ forward, rel @ right, rel @ up], axis=1)
        seg = _clip_segment(cam, CAM_NEAR_M)
        if seg is None:
            continue
        color = _beam_color(np.linalg.norm(end - start))
        p0 = (int(round(cx + focal * seg[0][1] / seg[0][0])),
             int(round(cy - focal * seg[0][2] / seg[0][0])))
        p1 = (int(round(cx + focal * seg[1][1] / seg[1][0])),
             int(round(cy - focal * seg[1][2] / seg[1][0])))
        cv2.line(img, p0, p1, color, 1, cv2.LINE_AA)
        cv2.circle(img, p1, _BEAM_DOT_PX, color, -1, cv2.LINE_AA)


def render_view(cv2, road, ego, width, height, travel=None, beams=None,
                car_height=None, steering=None):
    """Rasterize the road ribbon and the car from the car's camera.

    ``road`` is either the ``(K, 2, 3)`` margin points of the spine or the
    ``(K-1, 4, 3)`` quads they make, both in the car frame; points are joined
    into segments by :func:`quads_from_points`, which leaves the empty waypoints
    out. ``ego`` is the car's base - the ``(4, 3)`` corners of the face it stands
    on - or, for an older view, its ``(8, 3)`` box corners, from which the base
    and the roof height are read; ``car_height`` is the metres from the ground to
    the roof when the base alone is given. ``steering`` is the normalised wheel
    position in [-1, 1], +1 being right, which turns the front tyres by up to
    _STEER_MAX_DEG. ``travel`` is the unit direction the car is going, which the
    camera is aimed along (the heading when it is omitted).
    ``beams``, when given, is ``(N, 2, 3)`` - the start and end point of every beam
    ray in car-frame metres - drawn after everything else. Returns a
    ``(height, width, 3)`` uint8 BGR image: each face projected with its own depth,
    painted far-to-near, with the road margins stroked so the chain of segments
    reads as one connected surface rather than a scatter of trapezoids.
    """
    road = np.asarray(road, float) if road is not None else np.zeros((0, 4, 3))
    if road.ndim != 3 or road.shape[0] == 0:
        road = np.zeros((0, 4, 3), float)
    elif road.shape[1] == 2:
        road = quads_from_points(road)
    eye, forward, right, up, focal = camera_basis(height, travel)
    cx, cy = width / 2.0, height / 2.0

    road_faces, car_faces_list = [], []
    wheel = float(steering) if steering is not None else 0.0
    steer = -np.deg2rad(min(max(wheel, -1.0), 1.0) * _STEER_MAX_DEG) \
        if np.isfinite(wheel) else 0.0
    for verts, kind in _faces(road, ego, car_height, steer):
        verts = np.asarray(verts, float)
        # the hull is closed, so half of its faces point away from the camera:
        # painting them would let the underside of the car cover the roof
        normal = None
        if kind != "road":
            normal = _outward(verts)
            if normal @ (eye - verts.mean(axis=0)) <= 0.0:
                continue
        rel = verts - eye
        cam = np.stack([rel @ forward, rel @ right, rel @ up], axis=1)
        clipped = _clip_near(cam, CAM_NEAR_M)
        if clipped.shape[0] < 3:
            continue
        depth = float(clipped[:, 0].mean())
        # the nearer a face is, the brighter it reads: the road right at the
        # car stands out and the ribbon fades toward the horizon
        lift = 1.0 - min(max(depth, 0.0) / _DEPTH_LIGHT_M, 1.0)
        base = _FACE_COLORS.get(kind, _EGO_FACE)
        color = tuple(int(min(255.0, c + lift * 60.0)) for c in base)
        screen = np.stack([cx + focal * clipped[:, 1] / clipped[:, 0],
                           cy - focal * clipped[:, 2] / clipped[:, 0]], axis=1)
        # a face seen edge-on projects to a line: filling it would paint nothing
        # but stroking it would, so it is dropped rather than drawn as a spurious
        # edge
        area = 0.5 * abs(float(np.sum(screen[:-1, 0] * screen[1:, 1]
                                      - screen[1:, 0] * screen[:-1, 1])))
        if area < 1.0:
            continue
        edge = _ROAD_EDGE if kind == "road" else _EDGE_COLORS.get(kind, _EGO_EDGE)
        if kind == "road":
            road_faces.append((depth, screen, color, edge))
        else:
            car_faces_list.append((depth, screen, color, edge, normal, verts[0]))

    img = np.full((height, width, 3), _SKY, np.uint8)
    for _, screen, color, edge in sorted(road_faces, key=lambda f: -f[0]):
        pts = np.clip(screen, -4.0 * width, 4.0 * width).astype(np.int32)
        pts = pts.reshape(-1, 1, 2)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, edge, 1, cv2.LINE_AA)
    # the car comes last, over the road: the ribbon is a surface the car rests
    # on, so a segment between the camera and the car would otherwise cut a
    # slice out of it where the two meet at ground level. Its own faces overlap
    # on screen, so they are settled pixel by pixel against a depth buffer
    # rather than by painter order: a tyre that stands proud of the panel under
    # it covers that panel, and a panel behind a tyre never shows through it
    zbuffer = np.full((height, width), np.inf)
    basis = np.stack([forward, right, up])
    for depth, screen, color, edge, normal, point in sorted(
            car_faces_list, key=lambda f: -f[0]):
        _paint_face(cv2, img, zbuffer, screen, color, edge, depth, normal, point,
                    eye, basis, focal, cx, cy, width, height)
    if beams is not None:
        _draw_beams(cv2, img, beams, eye, forward, right, up, focal, cx, cy)
    return img
