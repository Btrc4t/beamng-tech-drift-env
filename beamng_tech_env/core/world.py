"""The world as vectors: the road the route runs on, and the car sitting on it.

Everything the env knows about the road is a raster: :class:`RoadSurface`
fills the route's ribbon into 0.25 m cells, :meth:`Navigraph.to_bev` and
``corridor_grid`` paint it onto the BEV grid. That is cheap to test against
but tells a reader nothing about the road's shape, and it throws away the
height and the bank the game actually reports.

:class:`RoadSpine` keeps the same road as geometry instead: one connected
curve through space whose every waypoint carries the road's two margin points,
``(K, 2, 3)`` - the left edge and the right edge of the road at that waypoint
(:func:`RoadSpine.margins`). Consecutive waypoints join into a trapezoid
(:func:`RoadSpine.quads`), adjacent trapezoids share an edge, so the surface is
a chain of simple shapes rather than a bitmap, and the two points are all the
road is: width, centerline and tilt are all read back off them. The spine is
*adaptive* - a node is kept only where the road really bends, really changes
width, or hits a graph node the route was planned through - so a dead straight
stretch costs a couple of nodes and a junction-dense stretch costs many.

The car is the second piece: its oriented bounding box, eight corners in the
order the game itself returns them (``GetBBoxCorners`` /
``veh:getSpawnWorldOOBB``), measured once per reset from the game and then
carried in the car's own frame so every step can place it without another
round trip.

Everything here is pure computation on data the route already carries, so it
runs identically live and from a recording. ``world_record`` serialises the
whole thing (``WORLD_SCHEMA``) and ``write_obj`` dumps it as a Wavefront .obj
for looking at in any 3D viewer.
"""
import numpy as np

from beamng_tech_env.core.constants import (
    BEV_N,
    LIDAR_MAX_DIST,
    SPINE_AHEAD_OFFSETS,
    SPINE_BEHIND_M,
    SPINE_BEHIND_OFFSETS,
    SPINE_FLATTEN_TOL_M,
    SPINE_MAX_NODES,
    SPINE_MAX_SEG_M,
    SPINE_MIN_SEG_M,
    SPINE_NODE_MIN_M,
    SPINE_RADIUS_M,
    SPINE_WIDTH_TOL_M,
    WORLD_SCHEMA,
)

# The eight corners of a bounding box, in the order the game's OrientedBox3F
# numbers them (techCore.lua's GetBBoxCorners walks getPoint(0..7)), so a
# box read straight from the game needs no reordering.
BOX_ORDER = (
    "front_bottom_right",
    "front_top_right",
    "front_top_left",
    "front_bottom_left",
    "rear_bottom_right",
    "rear_top_right",
    "rear_top_left",
    "rear_bottom_left",
)
# the six faces of that corner ordering, wound so the normals point out
BOX_FACES = (
    (0, 1, 2, 3),  # front
    (4, 7, 6, 5),  # rear
    (0, 4, 5, 1),  # right
    (3, 2, 6, 7),  # left
    (1, 5, 6, 2),  # top
    (0, 3, 7, 4),  # bottom
)
# the last face of that ordering is the one resting on the road, so its centre
# is where the car's own frame puts its origin
BOX_BOTTOM = BOX_FACES[-1]

_UP = np.array([0.0, 0.0, 1.0])


def _node_importance(pts, half, i):
    """How much a spine node's shape depends on node ``i``: how sharply the
    polyline turns there, plus how much the road's width steps there. A node
    that only nudges the line is the one to drop first."""
    a = pts[i] - pts[i - 1]
    b = pts[i + 1] - pts[i]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-9:
        return 0.0
    turn = float(np.arccos(np.clip(a @ b / denom, -1.0, 1.0)))
    return turn + abs(half[i] - min(half[i - 1], half[i + 1]))


def _unit(vec, fallback):
    """``vec`` normalised, or ``fallback`` when it is (nearly) zero."""
    n = float(np.linalg.norm(vec))
    return np.asarray(vec, float) / n if n > 1e-9 else np.asarray(fallback, float)


def _chord_deviation(pts, a, b):
    """The largest sideways distance of ``pts`` from the line a -> b (metres).

    This is the deviation a spine segment is allowed to hide: the road between
    two kept nodes is replaced by the straight chord between them, and nothing
    on that stretch may be further than the flatten tolerance from it."""
    ab = b - a
    length = float(np.linalg.norm(ab))
    if length < 1e-9:
        return float(np.linalg.norm(pts - a, axis=1).max())
    rel = pts - a
    along = (rel @ ab) / length
    perp = rel - along[:, None] * (ab / length)
    return float(np.linalg.norm(perp, axis=1).max())


class RoadSpine:
    """The route's road as one connected curve with a width at every node.

    ``pts`` are the nodes, in the direction of travel, on the road surface;
    ``half`` is the road's half-width (metres) at each of them; ``up`` is the
    road surface normal there (the bank), and ``s`` is the arc length along the
    route. ``src`` records which dense centerline metre each node came from,
    which is what lets the simplification be checked against the raster.
    """

    def __init__(self, pts, half, up=None, src=None, tangent=None):
        pts = np.asarray(pts, float)
        half = np.asarray(half, float)
        if pts.shape[0] < 2:
            raise ValueError("a road spine needs at least two nodes")
        if half.shape[0] != pts.shape[0]:
            raise ValueError("a road spine needs one half-width per node")
        self.pts = pts
        self.half = half
        self.up = (np.asarray(up, float) if up is not None
                   else np.tile(_UP, (pts.shape[0], 1)))
        # the direction the road runs at each node, from the dense centerline it
        # came from (falling back to the spine's own chords), so a quad's sides
        # are square to the road at their end rather than to the chord between
        # the two nodes
        seg = np.diff(pts, axis=0)
        self.seglen = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        if tangent is None:
            tangent = np.empty((pts.shape[0], 3), float)
            tangent[0] = seg[0]
            tangent[-1] = seg[-1]
            if pts.shape[0] > 2:
                tangent[1:-1] = pts[2:] - pts[:-2]
        self.tangent = tangent / np.maximum(
            np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
        self.s = np.concatenate(([0.0], np.cumsum(self.seglen)))
        self.src = (np.asarray(src, int) if src is not None
                    else np.arange(pts.shape[0]))

    @property
    def num_nodes(self):
        """How many nodes the spine has."""
        return int(self.pts.shape[0])

    def window(self, s, radius=SPINE_RADIUS_M, behind=SPINE_BEHIND_M):
        """The spine within ``radius`` metres of the car, measured in a straight
        line, with the road behind it cut back to ``behind`` metres of route.

        The car stands at arc length ``s`` along the spine. Walking out from it
        along the road in both directions, the window first stops at the exact
        point where the road leaves the circle of ``radius`` metres around the car,
        so every waypoint the model is handed is genuinely that close to it - the
        distance is measured in space, not along the route, so a road that curves
        back toward the car is still cut where it runs out of the circle. Once the
        whole circle is gathered, the stretch behind the car is trimmed to
        ``behind`` metres of route: the road ahead is what the policy is driving
        into, and behind only has to say where the car came from.
        Returns a new :class:`RoadSpine` whose own arc length starts at 0 at its
        first node, or None when the road is too short to give a window. The cut
        is made where the centerline leaves the circle, so a margin point of the
        last waypoint can still sit a little past it, and waypoints bunched within
        ``SPINE_NODE_MIN_M`` of each other collapse to the last of the bunch.
        """
        total = float(self.s[-1])
        s = min(max(float(s), 0.0), total)
        reach = float(radius)
        anchor = self.surface_at(s)[0]
        arcs = self.s
        n = self.num_nodes

        def inside(p):
            return float(np.linalg.norm(p - anchor)) <= reach

        def crossing(arc, node):
            """The arc, on the stretch from ``arc`` to node ``node``, where the
            road is exactly ``reach`` metres from the car."""
            p0 = self.surface_at(arc)[0]
            d = self.pts[node] - p0
            f = p0 - anchor
            a = float(d @ d)
            if a <= 1e-12:
                return arc
            b = 2.0 * float(f @ d)
            disc = b * b - 4.0 * a * (float(f @ f) - reach * reach)
            if disc <= 0.0:
                return arc
            t = min(max((-b + float(np.sqrt(disc))) / (2.0 * a), 0.0), 1.0)
            return arc + t * (float(arcs[node]) - arc)

        # the node of the spine the car sits on, then walk outward from it
        i = min(max(int(np.searchsorted(arcs, s, side="right")) - 1, 0), n - 1)
        lo = hi = s
        j = i + 1
        while j < n and inside(self.pts[j]):
            hi = float(arcs[j])
            j += 1
        if j < n:
            hi = crossing(hi, j)
        j = i
        while j >= 0 and inside(self.pts[j]):
            lo = float(arcs[j])
            j -= 1
        if j >= 0:
            lo = crossing(lo, j)
        # the circle is gathered first, then the road behind the car is trimmed
        lo = max(lo, s - float(behind))
        if hi - lo < 1.0:
            return None
        start = min(max(int(np.searchsorted(arcs, lo, side="right")) - 1, 0),
                    n - 1)
        end = min(max(int(np.searchsorted(arcs, hi, side="left")), start), n - 1)
        if start == end:
            return RoadSpine(*self._slice_between(start, lo, hi)).spaced(keep_ends=True)
        pts = list(self.pts[start:end + 1])
        half = list(self.half[start:end + 1])
        up = list(self.up[start:end + 1])
        src = list(self.src[start:end + 1])
        tan = list(self.tangent[start:end + 1])
        if self.s[start] < lo:
            pts[0], half[0], up[0], src[0], tan[0] = self._at_arc(lo, start)
        if self.s[end] > hi:
            pts[-1], half[-1], up[-1], src[-1], tan[-1] = self._at_arc(hi, end - 1)
        return RoadSpine(pts, half, up, src, tan).spaced(keep_ends=True)

    def spaced(self, min_spacing=SPINE_NODE_MIN_M, keep_ends=False):
        """A copy of the spine with waypoints bunched within ``min_spacing``
        metres collapsed to the last waypoint of the bunch.

        Cutting the window at the edge of the radius, or a road whose nodes are
        packed together at a junction, can leave waypoints a metre or two apart.
        Each waypoint closer than ``min_spacing`` to the one after it is absorbed
        into it, so only the last waypoint of a bunch is kept and every step of the
        chain left is a full spacing. A waypoint goes as a whole: it is the pair of
        margin points drawn as one quad, and a quad is never left with a single
        point of that pair. A stretch shorter than the spacing is still a road, so its
        two ends are kept rather than dropped; None comes back only when the spine has
        fewer than two waypoints to begin with.

        ``keep_ends`` holds on to the first waypoint as well. At the start of a
        window that point is where the road was cut, and absorbing it into the next
        one would pull the end of the ribbon inward, past the car it was gathered
        around.
        """
        n = self.num_nodes
        if n < 2:
            return None

        def gap(i, j):
            return float(np.linalg.norm(self.pts[i] - self.pts[j]))

        # walking backwards means the waypoint kept from a bunch is always the
        # one furthest along the road, and every step left is a full spacing
        keep = [n - 1]
        for i in range(n - 2, -1, -1):
            if gap(keep[-1], i) >= min_spacing:
                keep.append(i)
        keep.reverse()
        if keep_ends and keep[0] != 0 and gap(0, keep[0]) >= 0.1:
            # the first waypoint of a window is where the road was cut, not a
            # waypoint the simplification picked, so it stays: absorbing it would
            # pull the end of the ribbon inward, short of the car it was gathered
            # around. It is dropped only if it coincides with the next one
            keep.insert(0, 0)
        if len(keep) < 2:
            keep = [0, n - 1]
        return RoadSpine([self.pts[i] for i in keep],
                         [self.half[i] for i in keep],
                         [self.up[i] for i in keep],
                         [self.src[i] for i in keep],
                         [self.tangent[i] for i in keep])

    def surface_at(self, s):
        """``(point, half-width, normal, src node, tangent)`` of the road surface
        at arc length ``s`` along the spine, clamped to its ends.

        Where the car stands on the road, in world metres: the ribbon's height at
        the car, which is what levels the drawn road with the car's ground plane
        (see :func:`ground_origin`).
        """
        s = min(max(float(s), 0.0), float(self.s[-1]))
        i = min(max(int(np.searchsorted(self.s, s, side="right")) - 1, 0),
                self.num_nodes - 1)
        return self._at_arc(s, i)

    def _at_arc(self, s, i):
        """``(point, half-width, up, src, tangent)`` at arc length ``s``, taken
        along the segment that starts at node ``i``."""
        j = min(i + 1, self.num_nodes - 1)
        span = float(self.s[j] - self.s[i])
        t = 0.0 if span < 1e-9 else (float(s) - float(self.s[i])) / span
        t = min(max(t, 0.0), 1.0)
        pt = self.pts[i] + t * (self.pts[j] - self.pts[i])
        width = float(self.half[i] + t * (self.half[j] - self.half[i]))
        normal = _unit(self.up[i] + t * (self.up[j] - self.up[i]), _UP)
        index = int(round(float(self.src[i] + t * (self.src[j] - self.src[i])))
                    if self.src is not None else i)
        direction = _unit(self.tangent[i] + t * (self.tangent[j] - self.tangent[i]),
                          self.tangent[i])
        return pt, width, normal, index, direction

    def _slice_between(self, i, lo, hi):
        """The arguments for a :class:`RoadSpine` made of the two points of the
        segment starting at node ``i`` that lie at arc ``lo`` and arc ``hi``."""
        a = self._at_arc(lo, i)
        b = self._at_arc(hi, i)
        return ([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [a[3], b[3]],
                [a[4], b[4]])



    def thinned(self, max_nodes=SPINE_MAX_NODES):
        """A copy of the spine with at most ``max_nodes`` nodes.

        Nodes are dropped one at a time, always the one the shape cares least
        about: where the polyline turns least and the width changes least. The
        result is still a connected chain of quads, just a coarser one - what a
        fixed-size observation tensor needs when a stretch of route is denser
        than the tensor can hold.
        """
        if self.num_nodes <= max_nodes:
            return self
        pts, half, up, src, tan = (self.pts.copy(), self.half.copy(),
                                   self.up.copy(), self.src.copy(),
                                   self.tangent.copy())
        while pts.shape[0] > max_nodes:
            costs = [_node_importance(pts, half, i)
                     for i in range(1, pts.shape[0] - 1)]
            worst = int(np.argmin(costs)) + 1
            pts = np.delete(pts, worst, axis=0)
            half = np.delete(half, worst)
            up = np.delete(up, worst, axis=0)
            src = np.delete(src, worst)
            tan = np.delete(tan, worst, axis=0)
        return RoadSpine(pts, half, up, src, tan)

    def margins(self):
        """The road's edges as ``(K, 2, 3)`` points: the left margin and the
        right margin of the road at every spine node, in world metres.

        This is the road's whole shape in the form the world model carries: the
        surface between two waypoints is the quad their four margin points form,
        and the width, the centerline and the tilt are all read back off them.
        The sideways direction is the node's own surface normal crossed with the
        direction the road runs there, so a banked road's margins tilt with the
        bank instead of staying level.
        """
        side = np.cross(self.up, self.tangent)
        side = side / np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]
        offsets = side * self.half[:, None]
        return np.stack([self.pts + offsets, self.pts - offsets], axis=1)

    def arc_at(self, point):
        """The arc position of a world point along the spine's chain.

        The point is projected on the segment it is closest to, so the car's own
        position tells the model where along the gathered road it stands even when
        no waypoint sits exactly there.
        """
        point = np.asarray(point, float)
        best_arc, best_dist = 0.0, float("inf")
        for i in range(self.num_nodes - 1):
            start, end = self.pts[i], self.pts[i + 1]
            step = end - start
            length = float(step @ step)
            if length < 1e-12:
                continue
            t = min(max(float((point - start) @ step) / length, 0.0), 1.0)
            dist = float(np.linalg.norm(point - (start + t * step)))
            if dist < best_dist:
                best_dist, best_arc = dist, float(self.s[i] + t * np.sqrt(length))
        return best_arc

    def margins_at(self, s):
        """The road's two margin points at arc ``s``, as ``(2, 3)`` world metres.

        The left margin first, the right margin second, both square to the road at
        that point and tilted by its bank - the same pair a spine node carries.
        """
        pt, half, side = self.cross_section(s)
        return np.stack([pt + side * half, pt - side * half])

    def samples_around(self, s, ahead=SPINE_AHEAD_OFFSETS, behind=SPINE_BEHIND_OFFSETS):
        """The ladder of route distances around the car: ``(ahead, behind)``.

        ``ahead`` and ``behind`` are metres outward from the car, nearest first, the
        constant ladder widening as it runs out. A route that ends before the ladder
        reaches it simply gives no sample past its end, so the channel's spare rows
        stay empty instead of repeating the last waypoint of the road.
        """
        total = float(self.s[-1])
        s = min(max(float(s), 0.0), total)
        front = [s + float(step) for step in ahead if s + float(step) <= total]
        back = [s - float(step) for step in behind if s - float(step) >= 0.0]
        return front, back

    def cross_section(self, s):
        """``(centerline point, half-width, sideways unit direction)`` at arc ``s``.

        Where the road is crossed at the car's own position: the two margin points
        of that cross-section are ``point +/- side * half``, with ``side`` square to
        the road at ``s`` and tilting with its bank.
        """
        pt, half, up, _, tangent = self.surface_at(s)
        side = _unit(np.cross(up, tangent), _UP)
        return pt, float(half), side

    def quads(self):
        """The road surface as one trapezoid per spine segment, (K-1, 4, 3).

        Each quad is the two margin points of one waypoint followed by the two of
        the next, wound left -> right -> right -> left, so consecutive quads share
        an edge and the chain is connected. See :meth:`margins` for where the
        points come from."""
        m = self.margins()
        quads = np.empty((self.num_nodes - 1, 4, 3), float)
        quads[:, 0] = m[:-1, 0]
        quads[:, 1] = m[:-1, 1]
        quads[:, 2] = m[1:, 1]
        quads[:, 3] = m[1:, 0]
        return quads

    def nodes_to_grid(self, pos, fwd, left, n=BEV_N, range_m=LIDAR_MAX_DIST):
        """The spine's nodes in BEV grid (row, col) units, (K, 2).

        Same grid as the BEV (row 0 = forward, col 0 = the car's left, the car
        at the centre); nodes outside the grid are clamped to its edge rather
        than dropped, exactly as ``Navigraph.surface_outlines`` does."""
        cell = 2.0 * range_m / n
        dp = self.pts - np.asarray(pos, float)
        row = (range_m - dp @ np.asarray(fwd, float)) / cell
        col = (range_m - dp @ np.asarray(left, float)) / cell
        return np.clip(np.stack([row, col], axis=1), 0.0, float(n))

    def quads_to_grid(self, pos, fwd, left, n=BEV_N, range_m=LIDAR_MAX_DIST,
                      clamp=True):
        """The road surface as (K-1, 4, 2) grid (row, col) quads. See
        :meth:`nodes_to_grid` for the convention.

        ``clamp`` pins every vertex to the grid edge, which is what drawing
        wants (a quad that runs off the grid still shows the part of it that is
        on). Rasterizing wants the opposite: an unclamped quad that lies wholly
        outside never touches a cell, instead of being smeared along the border.
        """
        cell = 2.0 * range_m / n
        quads = self.quads()
        dp = quads - np.asarray(pos, float)
        row = (range_m - dp @ np.asarray(fwd, float)) / cell
        col = (range_m - dp @ np.asarray(left, float)) / cell
        grid = np.stack([row, col], axis=2)
        return np.clip(grid, 0.0, float(n)) if clamp else grid

    def cell_mask(self, pos, fwd, left, n=BEV_N, range_m=LIDAR_MAX_DIST,
                  reach=0.0):
        """Rasterize the spine onto the BEV grid as an (n, n) bool occupancy
        mask, so it can be compared with ``RoadSurface.grid_mask``.

        A cell counts when it *reaches* the road, which is the rule the raster
        uses: the quad is grown by half a cell (plus ``reach`` metres for a
        merge margin) and every cell whose centre lands in the grown shape is
        filled. The growth is the exact Minkowski sum of the quad with a
        half-cell square, built by pushing each edge out by the square's reach
        along that edge's normal, so nothing outside numpy is needed.
        """
        cell = 2.0 * range_m / n
        mask = np.zeros((n, n), bool)
        for quad in self.quads_to_grid(pos, fwd, left, n, range_m, clamp=False):
            _fill_polygon(mask, _dilate(quad, cell / 2.0 + reach))
        return mask

    def to_dict(self):
        """The spine as plain lists for the world record (metres, world frame).

        ``edges`` is the representation itself, two margin points per waypoint;
        the arrays after it are the same road in the form the fidelity audit
        compares against the raster.
        """
        return {
            "edges": self.margins().tolist(),
            "nodes": self.pts.tolist(),
            "half_widths": self.half.tolist(),
            "normals": self.up.tolist(),
            "tangents": self.tangent.tolist(),
            "arc": self.s.tolist(),
        }


def _densify(start, arcs, step):
    """The arcs of ``arcs`` with points inserted every ``step`` metres of route.

    ``arcs`` run outward from ``start`` along the route (ahead increasing, behind
    decreasing) and may stop short when the route ends. The extra points are places
    on the same road, not new ladder lines: they exist so a drawing can follow the
    curve between two ladder lines instead of cutting across the chord."""
    out = []
    prev = float(start)
    for arc in arcs:
        gap = float(arc) - prev
        inner = int(abs(gap) // step)
        for k in range(1, inner + 1):
            out.append(prev + gap * k / (inner + 1))
        out.append(float(arc))
        prev = float(arc)
    return out


def road_sides(spine, origin, axes, step=None):
    """The road the channel carries, split into the two sides of the car.

    ``origin`` is the middle of the car's base; the car's place on the road is where
    that point projects onto the spine, and the road is crossed there: ``front``
    starts with the cross-section the road makes at that projection and runs outward
    along the route at the ladder of metres in SPINE_AHEAD_OFFSETS, ``back`` runs the
    other way at SPINE_BEHIND_OFFSETS, nearest waypoint first. A route that ends
    before the ladder reaches it stops early, so the spare rows of the channel stay
    empty. The road's height is anchored at the car, so the surface under it sits in
    the car's ground plane and the first pair is level with it.

    Every line, the first one included, is the road's own pair of margin points
    square to the road and tilted with its bank: the cross-section at the car is not
    a line drawn across the car with the road's width put on it, which paints ground
    the road never covers and shows the panel a car standing on road the on-road rule
    has just called off-road.

    ``step``, when given, adds lines between the ladder ones every ``step`` metres
    of route. The channel stays the ladder; the denser chain is only for drawing,
    because joining ladder lines 21 metres of route apart with a straight chord cuts
    a tight bend's corner off and leaves out the road the bend itself covers.
    """
    s = spine.arc_at(origin)
    ahead, behind = spine.samples_around(s)
    if step is not None:
        ahead, behind = _densify(s, ahead, step), _densify(s, behind, step)
    lift = float(to_car_frame(spine.cross_section(s)[0], origin, axes)[2])

    def level(arcs):
        """The margins at a run of arcs, in the car's frame, with the road's height
        at the car taken out of them."""
        if not arcs:
            return np.zeros((0, 2, 3), float)
        pts = to_car_frame([spine.margins_at(arc) for arc in arcs], origin, axes)
        pts[..., 2] -= lift
        return pts

    return (level([s] + list(ahead)), level(behind))


def _clip_halfplane(poly, normal, point, reach):
    """The part of ``poly`` on the inside side of the line through ``point``
    whose outward normal is ``normal``, moved ``reach`` units outward."""
    clipped = []
    count = poly.shape[0]
    for k in range(count):
        cur, nxt = poly[k], poly[(k + 1) % count]
        d0 = (cur - point) @ normal - reach
        d1 = (nxt - point) @ normal - reach
        if d0 <= 0:
            clipped.append(cur)
        if (d0 < 0 < d1) or (d1 < 0 < d0):
            t = d0 / (d0 - d1)
            clipped.append(cur + t * (nxt - cur))
    return np.asarray(clipped)


def _dilate(poly, reach):
    """``poly`` grown outwards by a square of half-side ``reach`` (grid units).

    The grown shape is the set of points within ``reach`` of ``poly`` sideways or
    forwards. For a convex polygon that is the intersection of half-planes: every
    edge's line pushed out by how far the square reaches in that edge's normal
    direction (``reach * (|nx| + |ny|)``), plus the square's own four axis-aligned
    extremes pushed out by ``reach``. Clipping starts from a box big enough to
    hold the answer, since clipping a polygon can only shrink it.
    """
    poly = np.asarray(poly, float)
    centre = poly.mean(axis=0)
    planes = []
    for k in range(poly.shape[0]):
        a, b = poly[k], poly[(k + 1) % poly.shape[0]]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length < 1e-9:
            continue
        normal = np.array([edge[1], -edge[0]]) / length
        # the normal that points away from the shape's middle is the outward one,
        # whatever order the vertices were wound in
        if (centre - a) @ normal > 0:
            normal = -normal
        planes.append((normal, a, reach * (abs(normal[0]) + abs(normal[1]))))
    for axis in (0, 1):
        normal = np.zeros(2)
        normal[axis] = 1.0
        hi, lo = np.zeros(2), np.zeros(2)
        hi[axis] = poly[:, axis].max()
        lo[axis] = poly[:, axis].min()
        planes.append((normal, hi, reach))
        planes.append((-normal, lo, reach))

    pad = reach + 1.0
    lo, hi = poly.min(axis=0) - pad, poly.max(axis=0) + pad
    out = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]], [hi[0], lo[1]]])
    for normal, point, offset in planes:
        out = _clip_halfplane(out, normal, point, offset)
        if out.shape[0] < 3:
            return out
    return out


def _fill_polygon(mask, poly):
    """Mark the grid cells whose centre lies inside the convex polygon ``poly``
    (grid units), by scanning the rows it spans."""
    n = mask.shape[0]
    rows = poly[:, 0]
    lo = max(int(np.floor(rows.min())), 0)
    hi = min(int(np.ceil(rows.max())), n)
    for row in range(lo, hi):
        centre = row + 0.5
        cols = []
        for k in range(poly.shape[0]):
            a, b = poly[k], poly[(k + 1) % poly.shape[0]]
            if (a[0] <= centre < b[0]) or (b[0] <= centre < a[0]):
                t = (centre - a[0]) / (b[0] - a[0])
                cols.append(a[1] + t * (b[1] - a[1]))
        if len(cols) < 2:
            continue
        c0 = max(int(np.floor(min(cols))), 0)
        c1 = min(int(np.ceil(max(cols))), n)
        if c1 > c0:
            mask[row, c0:c1] = True
    return mask


def _node_indices(pts, half, arc, forced):
    """Walk the dense centerline and keep the nodes the road really needs.

    A run ends where its chord no longer describes the centerline within
    ``SPINE_FLATTEN_TOL_M``, where the half-width changes by more than
    ``SPINE_WIDTH_TOL_M``, or after ``SPINE_MAX_SEG_M`` of route - and always at
    a route graph node, so a junction is never flattened into a straight line.
    A run that ends only because it got long is merged into the node before it
    when it is closer than ``SPINE_MIN_SEG_M``; a run that ends because the road
    genuinely bends or narrows there is kept however close it is, since dropping
    it would hide the bend.
    """
    n = pts.shape[0]
    keep = [0]
    start = 0
    while start < n - 1:
        limit = n - 1
        if forced is not None and len(forced):
            nxt = int(np.searchsorted(forced, arc[start], side="right"))
            if nxt < len(forced):
                limit = min(limit, int(forced[nxt]))
        if limit <= start:
            limit = start + 1
        end = start
        bends = False  # the run stopped at a place the road actually changes
        while end + 1 <= limit:
            cand = end + 1
            if arc[cand] - arc[start] >= SPINE_MAX_SEG_M:
                break
            if _chord_deviation(pts[start:cand + 1], pts[start], pts[cand]) \
                    > SPINE_FLATTEN_TOL_M:
                bends = True
                break
            widths = half[start:cand + 1]
            if float(widths.max() - widths.min()) > SPINE_WIDTH_TOL_M:
                bends = True
                break
            end = cand
        if end == start:
            end = start + 1
            bends = True
        if not bends and arc[end] - arc[keep[-1]] < SPINE_MIN_SEG_M:
            start = end
            continue
        keep.append(end)
        start = end
    return np.asarray(keep)


def build_spine(route, navigraph=None):
    """The route's road as a :class:`RoadSpine`, or None when there is no route.

    Built from the dense centerline and the half-widths ``Route.road_half_widths``
    carries - the same data ``Route.road_surface`` rasterizes - so the spine and
    the corridor the reward scores describe one road. The surface normal at each
    kept node comes from the navigraph (``road_normal_at``), falling back to the
    world up when the road has no normal there.
    """
    if route is None:
        return None
    pts = np.asarray(route.centerline, float)
    half = np.asarray(route.road_half_widths, float)
    if pts.shape[0] < 2 or half.shape[0] != pts.shape[0]:
        return None
    half = np.where(np.isfinite(half) & (half > 0.0), half, 3.0)
    seg = np.diff(pts, axis=0)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(seg, axis=1))))
    gates = None
    # The planned route's own polyline is the road's real shape: every vertex of
    # it is a graph node the game pathfound through, where the road bends or
    # changes identity. A recorded route carries no such polyline (its
    # centerline is already dense), so nothing is forced there and the bend and
    # width tests alone decide where the nodes go.
    poly = getattr(route, "_pts", None)
    cum = getattr(route, "_cum", None)
    if poly is not None and cum is not None and poly.shape[0] >= 2 \
            and poly.shape[0] < pts.shape[0]:
        gates = np.unique(np.round(np.asarray(cum, float)[1:], 3))
    idx = _node_indices(pts, half, arc, gates)
    up = None
    if navigraph is not None and hasattr(navigraph, "road_normal_at"):
        up = np.empty((idx.shape[0], 3), float)
        for i, j in enumerate(idx):
            n = navigraph.road_normal_at(pts[j])
            up[i] = _unit(n, _UP) if n is not None else _UP
    # the direction the road runs at each node, taken from the dense centerline
    # around it rather than from the spine's own chords, so a quad is square to
    # the road at its ends even where the road is already turning
    tan = np.empty((idx.shape[0], 3), float)
    last = pts.shape[0] - 1
    for i, j in enumerate(idx):
        tan[i] = pts[min(j + 1, last)] - pts[max(j - 1, 0)]
    return RoadSpine(pts[idx], half[idx], up, src=idx, tangent=tan)


def spine_fidelity(spine, centerline, half_widths):
    """How much each spine segment hides, in metres.

    For every spine segment: the largest sideways distance between the dense
    centerline it replaces and the segment's chord, and the largest error
    between the half-width a segment carries (tapered linearly between its two
    nodes) and the half-widths of the centreline metres it covers. Returns
    ``(deviations, width_errors)``, one value per segment - the numbers that show
    the adaptive spine still describes the road the raster does."""
    pts = np.asarray(centerline, float)
    half = np.asarray(half_widths, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    src = spine.src
    devs, width_errs = [], []
    for i in range(spine.num_nodes - 1):
        a, b = int(src[i]), int(src[i + 1])
        stretch = pts[a:b + 1]
        devs.append(_chord_deviation(stretch, spine.pts[i], spine.pts[i + 1]))
        # the quad's width tapers linearly between its two nodes, so the error is
        # measured against that taper, not against the width at the start alone
        span = max(float(spine.s[i + 1] - spine.s[i]), 1e-9)
        t = np.clip((arc[a:b + 1] - spine.s[i]) / span, 0.0, 1.0)
        taper = spine.half[i] + t * (spine.half[i + 1] - spine.half[i])
        width_errs.append(float(np.abs(half[a:b + 1] - taper).max()))
    return devs, width_errs


def fetch_ego_corners(bng, vid="ego"):
    """The ego's oriented bounding box, eight corners in world space (metres).

    The tcom request ``GetBBoxCorners`` returns ``veh:getSpawnWorldOOBB()``
    walked corner by corner, the same box the game uses for camera inside/outside
    tests. Returns an (8, 3) float array, or None when the read fails or the
    vehicle is gone."""
    from beamngpy.connection.comm_base import CommBase
    try:
        resp = CommBase._send_recv(bng.connection, "GetBBoxCorners", vid=vid)
    except Exception:
        return None
    points = resp.get("points") if isinstance(resp, dict) else None
    if not points or len(points) < 8:
        return None
    return np.asarray(points[:8], float)


def ego_local_corners(corners, pos, rot):
    """The box's corners in the car's own frame, columns [fwd, left, up].

    Measured once from the game at the spawn pose and stored in the car frame,
    so the box can be placed at any later pose with a single matmul instead of
    another round trip.
    """
    rot = np.asarray(rot, float)
    rel = np.asarray(corners, float) - np.asarray(pos, float)
    return rel @ rot


def box_world_corners(local, pos, rot):
    """Place a car-frame box (see :func:`ego_local_corners`) at ``pos``/``rot``."""
    return np.asarray(pos, float) + np.asarray(local, float) @ np.asarray(rot, float).T


def box_extents(local):
    """The box's (length, width, height) in metres from its car-frame corners."""
    local = np.asarray(local, float)
    return (float(local[:, 0].max() - local[:, 0].min()),
            float(local[:, 1].max() - local[:, 1].min()),
            float(local[:, 2].max() - local[:, 2].min()))


def ground_origin(local):
    """The middle of the bottom face of a car-frame box, as ``(forward, left,
    up)`` metres (see :func:`ego_local_corners`).

    The box the game reports is centred on the body's bounding box while
    ``State``'s position is the vehicle's reference point, so neither of them is
    the point the car actually stands on. That point is the origin the world
    model uses: every road and car point is measured from it, so the car's
    ground contact is ``(0, 0, 0)`` and the road surface under it sits at
    ``up = 0``.
    """
    return np.asarray(local, float)[list(BOX_BOTTOM)].mean(axis=0)


def ground_point(local, pos, rot):
    """The world position of the middle of the bottom face of a car-frame box
    (see :func:`ground_origin`) placed at ``pos``/``rot``."""
    return box_world_corners(ground_origin(local), pos, rot)


def ground_box(local):
    """A car-frame box re-referenced so the middle of its bottom face is the
    origin: the ego box as the world model carries it."""
    return np.asarray(local, float) - ground_origin(local)


def ground_base(local):
    """The four corners of the face the car stands on, as ``(4, 3)`` metres.

    The same box as :func:`ground_box`, cut down to its bottom face: the
    footprint the car's body is built from, with the middle of that face at the
    origin, which is the point every road and car point is measured from. The
    corners keep the game's order, so the outline is a ring rather than a crossed
    quadrilateral.
    """
    return np.asarray(local, float)[list(BOX_BOTTOM)] - ground_origin(local)


def to_car_frame(points, origin, axes):
    """World points -> car-frame ``(forward, left, up)`` metres about ``origin``.

    ``axes`` is the car's rotation matrix whose columns are its forward, left and
    up directions (``core.obs.car_rotation``), so the frame is the car's own, not
    the drift-corrected one the BEV grid uses (see :func:`to_bev_frame`). Any
    number of leading dimensions work: a single point, a list of points or a
    stack of quads all come back the same shape with the last axis replaced.
    """
    rel = np.asarray(points, float) - np.asarray(origin, float)
    return rel @ np.asarray(axes, float)


def to_bev_frame(points, pos, fwd, left, up=None):
    """World points -> ``(forward, left, up)` metres relative to ``pos``.

    ``fwd``/``left`` are the BEV grid axes (``car_grid_axes``); ``up`` defaults
    to their cross product, so the third coordinate is the height above the
    car's own plane."""
    fwd = np.asarray(fwd, float)
    left = np.asarray(left, float)
    up = (np.asarray(up, float) if up is not None
          else np.cross(fwd, left) / max(np.linalg.norm(np.cross(fwd, left)), 1e-9))
    rel = np.asarray(points, float) - np.asarray(pos, float)
    return np.stack([rel @ fwd, rel @ left, rel @ up], axis=1)


def world_record(spine, ego_local=None, ego_world=None, pose=None, route=None):
    """The standardized world record (``WORLD_SCHEMA``) as a plain dict.

    ``pose`` is ``(pos, fwd, left)` from ``VehicleRig.bev_pose``. Everything is
    in metres and JSON-serialisable, ready to be written to disk or handed to a
    renderer.
    """
    record = {"schema": WORLD_SCHEMA, "units": "m"}
    if spine is not None:
        record["spine"] = spine.to_dict()
        record["spine"]["segments"] = spine.num_nodes - 1
    if ego_local is not None:
        record["ego"] = {
            "order": list(BOX_ORDER),
            "corners_car_frame": np.asarray(ego_local, float).tolist(),
            "extents": dict(zip(("length", "width", "height"),
                                box_extents(ego_local))),
        }
    if ego_world is not None:
        record["ego_world_corners"] = np.asarray(ego_world, float).tolist()
    if pose is not None:
        pos, fwd, left = pose
        record["frame"] = {
            "origin": np.asarray(pos, float).tolist(),
            "forward": np.asarray(fwd, float).tolist(),
            "left": np.asarray(left, float).tolist(),
        }
    if route is not None:
        record["route"] = {"length": float(route.length)}
    record["obstacles"] = []
    return record


def write_obj(path, quads, boxes=()):
    """Write the road surface and any boxes as a Wavefront .obj (quad faces).

    ``quads`` is an (M, 4, 3) array of world-space trapezoids (see
    :meth:`RoadSpine.quads`); ``boxes`` a list of (8, 3) corner arrays. Returns
    the number of faces written."""
    lines = ["# %s" % WORLD_SCHEMA]
    offset = 0
    faces = 0
    for shape in list(quads) + [np.asarray(b, float) for b in boxes]:
        shape = np.asarray(shape, float)
        for v in shape:
            lines.append("v %.3f %.3f %.3f" % (v[0], v[1], v[2]))
        polys = [list(f) for f in BOX_FACES] if shape.shape[0] == 8 else [[0, 1, 2, 3]]
        for poly in polys:
            lines.append("f " + " ".join(str(offset + i + 1) for i in poly))
            faces += 1
        offset += shape.shape[0]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return faces


def spine_surface_iou(spine, route, pos, fwd, left, n=BEV_N,
                      range_m=LIDAR_MAX_DIST):
    """How well the spine's quads cover the road the route's raster says is road.

    Both masks come from the same rule: a cell counts when it reaches the road,
    the shape grown by half a cell and every cell whose centre lands inside it
    filled. Comparing the spine against ``RoadSurface.grid_mask`` directly would
    mix that rule with the raster's own approximation - the raster only fills a
    row where the ribbon crosses the row's centre line, so it misses the cells a
    bend merely clips at a corner - so the exact ribbon is rasterized here the
    same way the spine is, and the number says what the simplification lost.
    Returns 1.0 when neither covers a cell.
    """
    exact = RoadSpine(route.centerline, route.road_half_widths)
    # compare only the stretch of route the spine claims to represent, so the
    # number says what the simplification lost rather than how much of the route
    # lies outside the window
    first, last = int(spine.src[0]), int(spine.src[-1])
    exact = RoadSpine(exact.pts[first:last + 1], exact.half[first:last + 1])
    vector = spine.cell_mask(pos, fwd, left, n=n, range_m=range_m)
    ribbon = exact.cell_mask(pos, fwd, left, n=n, range_m=range_m)
    union = int((ribbon | vector).sum())
    return float(int((ribbon & vector).sum()) / union) if union else 1.0


def spine_stats(spine):
    """A one-line summary of a spine: nodes, quads, the width range and the
    longest and shortest segment."""
    if spine is None:
        return "no spine"
    seg = spine.seglen
    return ("%d nodes / %d quads, width %.1f-%.1f m, segments %.1f-%.1f m"
            % (spine.num_nodes, spine.num_nodes - 1,
               float(spine.half.min()), float(spine.half.max()),
               float(seg.min()), float(seg.max())))
