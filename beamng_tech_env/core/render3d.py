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

The margin points the observation channels carry are marked in translucent green
over everything else, and the car frame they are measured in - its origin under the
middle of the car, with a stub of each axis - is drawn over them. The ribbon painted
between the points is a convenience of the panel; the marked points are what the
policy is actually handed.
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
_ORIGIN = np.zeros(3, float)  # the car frame's own origin, under its base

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
# the sampled points the observation channels carry, marked over everything: the
# ribbon between them is a convenience, what the policy is handed is these points
_POINT_COLOR = (0, 220, 60)  # BGR green
_POINT_ALPHA = 0.5          # how much green over whatever the marker covers
# the car frame's axes, in the colours Blender uses for x, y and z, drawn short
# so the panel shows the frame every road coordinate is measured in
_AXIS_COLOR = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 0, 0)}  # BGR, by axis
_AXIS_LENGTH_M = 1.0  # (m) how far each axis is drawn from the origin
_AXIS_PX = 2           # (px) the thickness of an axis line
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


DEFAULT_CAR_SIZE = (4.6, 1.9, 1.4)  # (m) length, width, roof height of a generic car


def default_car_base():
    """The face a car stands on when the episode never recorded one.

    An offline replay has no vehicle to measure, so the panel stands a generic car
    at the origin: the ``(4, 3)`` corners of a 4.6 m by 1.9 m footprint, the metres
    from that face to the roof coming from ``DEFAULT_CAR_SIZE``.
    """
    length, width, _ = DEFAULT_CAR_SIZE
    half_l, half_w = length / 2.0, width / 2.0
    return np.array([[-half_l, -half_w, 0.0], [half_l, -half_w, 0.0],
                     [half_l, half_w, 0.0], [-half_l, half_w, 0.0]], float)


def car_geometry(base, height=None, steer=0.0):
    """The car's hull as one cloud of vertices plus the faces that index it.

    Returns ``(verts, faces, normals, centres, kinds)``: ``verts`` the ``(M, 3)``
    corners in car-frame metres, ``faces`` the index of each face into it,
    ``normals`` and ``centres`` the plane and the middle of every face, and
    ``kind`` per face. Everything the panel needs for one car is built with a
    handful of array operations rather than a per-face walk, which is what keeps
    the frame cheap: the normals of the baked hull are known at import time and
    only have to be carried through the stretch and the wheel turn here.
    """
    base = np.asarray(base, float)
    length = float(base[:, 0].max() - base[:, 0].min())
    width = float(base[:, 1].max() - base[:, 1].min())
    height = float(height) if height is not None else _CAR_HEIGHT_M
    if length <= 0.0 or width <= 0.0 or height <= 0.0:
        return None
    origin = np.array([float(base[:, 0].mean()), float(base[:, 1].mean()), 0.0])
    scale = np.array([length, width, height])

    parts = [origin + _BODY_VERTS * scale]
    faces = [list(idx) for idx, _ in FACES]
    # a face normal stretches the opposite way to the surface it belongs to
    normals = [_BODY_NORMALS / scale]
    centres = [origin + _BODY_CENTRES * scale]

    cos, sin = np.cos(steer), np.sin(steer)
    turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    local = _TYRE_VERTS * scale
    normal = _TYRE_NORMALS / scale
    centre = _TYRE_CENTRES * scale
    for k, place in enumerate(_TYRE_PLACES):
        # the tyre is turned about the vertical line through its axle, in metres,
        # so the angle is the angle the wheels of the car actually take
        turned = place[0] > 0.0 and steer != 0.0
        parts.append(origin + place * scale + (local @ turn.T if turned else local))
        faces.extend([i + len(parts[0]) + _TYRE_VERTS.shape[0] * k
                      for i in idx] for idx in TYRE_FACES)
        normals.append(normal @ turn.T if turned else normal)
        centres.append(origin + place * scale + (centre @ turn.T if turned else centre))

    kinds = [kind for _, kind in FACES] + ["wheel"] * (len(_TYRE_PLACES) * len(TYRE_FACES))
    return (np.concatenate(parts), faces, np.concatenate(normals),
            np.concatenate(centres), kinds)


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
    geometry = car_geometry(base, height, steer)
    if geometry is None:
        return []
    verts, faces, _, _, kinds = geometry
    return [(verts[idx], kind) for idx, kind in zip(faces, kinds)]


def _outward(verts):
    """Newell's normal of a polygon, pointing the way its vertices wind around it."""
    fan = verts[1:-1] - verts[0]
    return np.cross(fan, verts[2:] - verts[0]).sum(axis=0)


def _unit(verts):
    normal = _outward(verts)
    length = float(np.linalg.norm(normal))
    return normal / length if length > 1e-9 else normal


# the hull and the tyre are fixed, so their faces' normals and middles are worked
# out once here in fractions of the car and only carried through the stretch and
# the wheel turn for each frame (see car_geometry)
_BODY_NORMALS = np.array([_unit(np.array([VERTS[i] for i in idx])) for idx, _ in FACES])
_BODY_CENTRES = np.array([np.array([VERTS[i] for i in idx]).mean(axis=0)
                          for idx, _ in FACES])
_TYRE_NORMALS = np.array([_unit(np.array([TYRE_VERTS[i] for i in idx]))
                          for idx in TYRE_FACES])
_TYRE_CENTRES = np.array([np.array([TYRE_VERTS[i] for i in idx]).mean(axis=0)
                          for idx in TYRE_FACES])


def _paint_face(cv2, img, zbuffer, region, pts, color, edge, depth, normal, point,
                eye, basis, focal, cx, cy):
    """Fill one face of the car only where it is the nearest surface at each pixel.

    ``pts`` are the face's projected corners, held inside the frame, and ``region``
    the ``(x, y)`` origin of ``zbuffer``, which covers only the patch of the panel
    the car occupies rather than the whole frame. ``normal`` and ``point`` are the
    face's plane in the car frame. The depth of the plane at a pixel comes from the
    plane equation, so a face loses only the pixels a nearer face already covers
    rather than the whole face, which is what keeps a tyre solid where a panel
    behind it would otherwise show through.
    """
    ox, oy = region
    width, height = zbuffer.shape[1], zbuffer.shape[0]
    x0 = max(int(pts[:, 0].min()) - ox, 0)
    x1 = min(int(pts[:, 0].max()) + 1 - ox, width)
    y0 = max(int(pts[:, 1].min()) - oy, 0)
    y1 = min(int(pts[:, 1].max()) + 1 - oy, height)
    if x1 <= x0 or y1 <= y0:
        return
    pts = (pts - np.array([ox + x0, oy + y0])).astype(np.int32).reshape(-1, 1, 2)
    patch = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(patch, [pts], 255)
    along = float(normal @ basis[0])
    sideways = normal @ basis[1]
    vertical = normal @ basis[2]
    start = float(normal @ (point - eye))
    rows = (cy - (oy + np.arange(y0, y1, dtype=np.float32))) / focal
    cols = (ox + np.arange(x0, x1, dtype=np.float32) - cx) / focal
    # a pixel sees the plane where the ray through it meets it: the ray runs from
    # the eye along ``forward + cols * right + rows * up``, so the distance along
    # it is where the plane equation is satisfied
    if abs(along) < 1e-6:
        plane_depth = np.full(patch.shape, depth, np.float32)
    else:
        slant = (rows * vertical)[:, None] + (cols * sideways)[None, :] + along
        plane_depth = np.where(np.abs(slant) > 1e-6, start / slant, depth)
    cells = zbuffer[y0:y1, x0:x1]
    shown = (patch > 0) & (plane_depth < cells)
    if not shown.any():
        return
    pixels = img[oy + y0:oy + y1, ox + x0:ox + x1]
    pixels[shown] = color
    cells[shown] = plane_depth[shown]
    outline = np.zeros_like(patch)
    cv2.polylines(outline, [pts], True, 255, 1)
    pixels[(outline > 0) & shown] = edge


def _car_from_ego(ego, car_height, steer):
    """The car's geometry from whatever the view carries about it.

    ``ego`` is the four corners of the face the car stands on, or an older view's
    eight box corners, from which the base and the height to the roof are read.
    """
    if ego is None:
        return None
    ego = np.asarray(ego, float)
    if ego.ndim != 2 or ego.shape[0] < 4:
        return None
    lowest = ego[:, 2] <= float(ego[:, 2].min()) + 1e-9
    base = ego[lowest] if int(lowest.sum()) >= 4 else ego[:4]
    height = float(ego[:, 2].max() - ego[:, 2].min()) if ego.shape[0] > 4 \
        else car_height
    return car_geometry(base, height, steer)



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


def _marker_radius(width):
    """How big a sample marker is on a panel this wide, in pixels."""
    return max(2, int(round(width / 135.0)))


def _mark_observation_points(cv2, img, points, eye, basis, focal, cx, cy):
    """Mark every point the observation channels carry, over everything else.

    ``points`` is the road's front and back margin chains as the channels hold
    them - ``(K, 2, 3)`` each - and every waypoint's two margin points get a
    translucent green marker. They are drawn last, so a marker shows through the
    car standing in front of it: the point is what the model is handed, the ribbon
    painted between the points is only how the panel joins them up.

    A waypoint with nothing in it - both margin points at zero, the empty slot of
    a fixed-size channel - is left out, as is anything behind the camera or off the
    panel, since neither is part of what the policy is shown.
    """
    height, width = img.shape[:2]
    radius = _marker_radius(width)
    chains = [np.asarray(chain, float) for chain in points if chain is not None]
    chains = [chain.reshape(-1, 3) for chain in chains
              if chain.ndim >= 2 and chain.shape[-1] == 3]
    if not chains:
        return
    pts = np.concatenate(chains)
    pts = pts[np.abs(pts).sum(axis=1) > 0.0]
    if not pts.size:
        return
    cam = (pts - eye) @ basis.T
    cam = cam[cam[:, 0] >= CAM_NEAR_M]
    if not cam.size:
        return
    xs = np.round(cx + focal * cam[:, 1] / cam[:, 0]).astype(int)
    ys = np.round(cy - focal * cam[:, 2] / cam[:, 0]).astype(int)
    on_panel = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not on_panel.any():
        return
    offsets = np.arange(-radius, radius + 1)
    disc = (offsets[:, None] ** 2 + offsets[None, :] ** 2) <= radius * radius
    mask = np.zeros((height, width), np.uint8)
    for x, y in zip(xs[on_panel], ys[on_panel]):
        x0, y0 = x - radius, y - radius
        x1, y1 = min(x + radius + 1, width), min(y + radius + 1, height)
        if x1 <= max(x0, 0) or y1 <= max(y0, 0):
            continue
        sx0, sy0 = max(0, -x0), max(0, -y0)
        x0, y0 = max(x0, 0), max(y0, 0)
        mask[y0:y1, x0:x1] |= disc[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    covered = mask > 0
    img[covered] = (((1.0 - _POINT_ALPHA) * img[covered]
                    + _POINT_ALPHA * np.array(_POINT_COLOR, np.float32))
                   .astype(np.uint8))


def _draw_frame_axes(cv2, img, eye, basis, focal, cx, cy):
    """The car frame itself, drawn short over everything else.

    Every road coordinate the model is handed is measured in the car's own frame,
    so the panel marks it: the origin at the road under the middle of the car, with
    a stub of each axis out of it - forward in red, left in green, up in blue, the
    colours Blender uses for x, y and z. A stub whose end falls behind the camera is
    not drawn.
    """
    height, width = img.shape[:2]
    axes = np.array([axis * _AXIS_LENGTH_M for axis in np.eye(3)], float)
    cam = (np.vstack([_ORIGIN, axes]) - eye) @ basis.T
    if cam[0, 0] < CAM_NEAR_M:
        return
    corner = np.empty((4, 2), np.int32)
    corner[:, 0] = np.clip(cx + focal * cam[:, 1] / cam[:, 0], -4.0 * width, 4.0 * width)
    corner[:, 1] = np.clip(cy - focal * cam[:, 2] / cam[:, 0], -4.0 * height, 4.0 * height)
    for i in range(3):
        tip = cam[i + 1, 0]
        if tip < CAM_NEAR_M:
            continue
        cv2.line(img, tuple(corner[0]), tuple(corner[i + 1]), _AXIS_COLOR[i], _AXIS_PX,
                 cv2.LINE_AA)


def render_view(cv2, road, ego, width, height, travel=None, beams=None,
                car_height=None, steering=None, obs_points=None):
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
    ray in car-frame metres - drawn after everything else. ``obs_points`` is the road's
    front and back margin chains as the observation channels carry them: every point in
    them is marked in translucent green over the scene, so the panel shows the samples
    the model is handed rather than a continuous world. The car
    frame those coordinates are measured in - its origin and a stub of each of its
    three axes - is drawn over the scene as well. Returns a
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
    basis = np.stack([forward, right, up])  # rows are the camera's own axes

    def shade(kind, depth):
        """The colour of a face, brighter the nearer it is to the camera.

        The road right at the car stands out and the ribbon fades toward the
        horizon, which is what makes the surface read as a road rather than a flat
        sheet.
        """
        lift = 1.0 - min(max(depth, 0.0) / _DEPTH_LIGHT_M, 1.0)
        return tuple(int(min(255.0, c + lift * 60.0))
                     for c in _FACE_COLORS.get(kind, _EGO_FACE))

    for quad in road:
        cam = (quad - eye) @ basis.T
        if cam[:, 0].min() < CAM_NEAR_M:
            cam = _clip_near(cam, CAM_NEAR_M)
            if cam.shape[0] < 3:
                continue
        screen = np.stack([cx + focal * cam[:, 1] / cam[:, 0],
                           cy - focal * cam[:, 2] / cam[:, 0]], axis=1)
        # a segment too short to cover a pixel is left out rather than drawn as a
        # line at the horizon
        area = 0.5 * abs(float(np.sum(screen[:-1, 0] * screen[1:, 1]
                                     - screen[1:, 0] * screen[:-1, 1])))
        if area < 1.0:
            continue
        depth = float(cam[:, 0].mean())
        road_faces.append((depth,
                           np.clip(screen, -4.0 * width, 4.0 * width).astype(np.int32),
                           shade("road", depth), _ROAD_EDGE))

    car = _car_from_ego(ego, car_height, steer)
    if car is not None:
        verts, faces, normals, centres, kinds = car
        # every corner of the hull goes into camera space in one go, and the faces
        # are slices of that array rather than projections of their own
        cam = (verts - eye) @ basis.T
        corners = np.empty((verts.shape[0], 2), float)
        corners[:, 0] = cx + focal * cam[:, 1] / cam[:, 0]
        corners[:, 1] = cy - focal * cam[:, 2] / cam[:, 0]
        # the hull is closed, so roughly half of its faces point away from the
        # camera: painting them would let the underside of the car cover the roof
        facing = np.einsum("ij,ij->i", normals, eye - centres)
        for i, idx in enumerate(faces):
            if facing[i] <= 0.0:
                continue
            face = cam[idx]
            if face[:, 0].min() < CAM_NEAR_M:
                face = _clip_near(face, CAM_NEAR_M)
                if face.shape[0] < 3:
                    continue
                screen = np.stack([cx + focal * face[:, 1] / face[:, 0],
                                   cy - focal * face[:, 2] / face[:, 0]], axis=1)
            else:
                screen = corners[idx]
            # a face seen edge-on projects to a line: filling it would paint
            # nothing but stroking it would, so it is dropped rather than drawn as
            # a spurious edge
            area = 0.5 * abs(float(np.sum(screen[:-1, 0] * screen[1:, 1]
                                         - screen[1:, 0] * screen[:-1, 1])))
            if area < 1.0:
                continue
            clipped = np.clip(screen, -4.0 * width, 4.0 * width).astype(np.int32)
            depth = float(face[:, 0].mean())
            kind = kinds[i]
            car_faces_list.append((depth, clipped, shade(kind, depth),
                                   _EDGE_COLORS.get(kind, _EGO_EDGE),
                                   normals[i], verts[idx[0]]))

    img = np.full((height, width, 3), _SKY, np.uint8)
    for _, pts, color, edge in sorted(road_faces, key=lambda f: -f[0]):
        pts = pts.reshape(-1, 1, 2)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, edge, 1, cv2.LINE_AA)
    # the car comes last, over the road: the ribbon is a surface the car rests
    # on, so a segment between the camera and the car would otherwise cut a
    # slice out of it where the two meet at ground level. Its own faces overlap
    # on screen, so they are settled pixel by pixel against a depth buffer
    # rather than by painter order: a tyre that stands proud of the panel under
    # it covers that panel, and a panel behind a tyre never shows through it
    if car_faces_list:
        xs = np.concatenate([f[1][:, 0] for f in car_faces_list])
        ys = np.concatenate([f[1][:, 1] for f in car_faces_list])
        ox = max(int(xs.min()) - 1, 0)
        oy = max(int(ys.min()) - 1, 0)
        region_w = min(int(xs.max()) + 2, width) - ox
        region_h = min(int(ys.max()) + 2, height) - oy
        zbuffer = np.full((region_h, region_w), np.inf, np.float32)
        basis = np.stack([forward, right, up])
        for depth, pts, color, edge, normal, point in sorted(
                car_faces_list, key=lambda f: -f[0]):
            _paint_face(cv2, img, zbuffer, (ox, oy), pts, color, edge, depth,
                        normal, point, eye, basis, focal, cx, cy)
    if beams is not None:
        _draw_beams(cv2, img, beams, eye, forward, right, up, focal, cx, cy)
    samples = [chain for chain in (obs_points or ()) if chain is not None]
    if samples:
        _mark_observation_points(cv2, img, samples, eye, basis, focal, cx, cy)
    _draw_frame_axes(cv2, img, eye, basis, focal, cx, cy)
    return img
