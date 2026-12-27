"""Live debug window: a fast, async cv2 view of the BEVs and telemetry.

Like ``data.curate video`` (the LiDAR BEV with the 20 ultrasonic beams
overlaid, plus the action and the telemetry), but live and async: the agent
loop never renders. The window shows the (road-corrected) LiDAR BEV with the
road surface edge outlines (the navigraph segments that fill the road cells)
and its beams, and the telemetry panel on the right. ``DebugWindow.update`` snapshots the small
frame payload (one 64x64 BEV plus a handful of scalars) into a single-slot
queue and returns without blocking; a daemon thread renders with plain
cv2/numpy (no matplotlib) and shows the window. If the thread falls behind,
frames are dropped, so the loop is paced by the game, not by the display.

Needs a display (DISPLAY/XAUTHORITY), like the game itself. If there is none
(or it goes away), the display thread stops and ``update`` stays a cheap
no-op, so the agent loop keeps running.

Usage:
    from beamng_tech_env.debug import DebugWindow, DebugWindowWrapper
    env = DebugWindowWrapper(env)            # one window per env
    # or standalone:
    win = DebugWindow()
    win.update(obs, action=action, reward=reward)
    win.close()
"""
import queue
import threading
from collections import deque
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from beamng_tech_env.core import render3d
from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    ALLOWED_GEARS,
    BEV_HALF,
    BEV_N,
    BEV_SIDE_CUT,
    LIDAR_MAX_DIST,
    MAX_GEAR,
    N_BEAMS,
    SPEED_TOLERANCE,
    SPINE_SCALE_M,
    STEERING_AXES,
    pedals_from_action,
)
from beamng_tech_env.core.world import box_extents, ground_base
from beamng_tech_env.wrappers import BEAM_ANGLES, bev_to_beams, road_to_beams

__all__ = ["DebugWindow", "DebugWindowWrapper", "make_layout"]

# rolling telemetry traces: ~10 s at 20 FPS
TRACE_LEN = 200
# beam ray angles (rad), precomputed once (0 = travel direction, + = left)
_TH = np.deg2rad(BEAM_ANGLES)
# fixed trace ranges (no per-frame rescaling): (label, lo, hi, BGR color)
_TRACE_SPECS = (
    ("drift angle (deg)", -180.0, 180.0, (0, 0, 255)),
    ("airspeed (kph)", 0.0, 120.0, (255, 160, 0)),
    ("force feedback", -1.0, 1.0, (0, 255, 0)),
)
# the telemetry panel must be at least this wide: the observation text list and
# the action bars + steering gauge sit side by side in it
PANEL_MIN_W = 260
# the road surface edge outlines on the BEV (cyan: distinct from the grayscale
# BEV and the red->green beam rays): bright for the road surface the car is
# closest to, dim for the other nearby surfaces
_ROAD_OUTLINE_COLOR = (255, 255, 0)
_ROAD_OUTLINE_DIM_COLOR = (120, 120, 0)
# the merged road centerline on the BEV (magenta: distinct from the cyan
# outlines, the grayscale BEV and the red->green beam rays)
_CENTERLINE_COLOR = (255, 0, 255)
# the route waypoints (gates) on the BEV, drawn as arrows pointing along the
# route toward the goal: yellow until crossed, green when passed toward the
# goal, red when passed the other way (distinct from the magenta centerline,
# the cyan outlines, the grayscale BEV and the red->green beam rays)
_WAYPOINT_COLOR = (0, 255, 255)
_GATE_PASSED_COLOR = (0, 255, 0)
_GATE_REVERSED_COLOR = (0, 0, 255)
# the road the route runs on, filled translucently on the BEV and stroked at its
# edges (steel blue: distinct from the yellow road outlines, magenta centerline,
# cyan gates and the grayscale BEV), so what the on-road test sees is visible
_ROUTE_SURFACE_COLOR = (210, 160, 60)
_ROUTE_SURFACE_EDGE_COLOR = (255, 200, 90)
_ROUTE_SURFACE_ALPHA = 0.35
# the cells a --half-bev or --quarter-bev observation drops are shaded red on the
# window's BEV: the window always shows the whole grid, so the shading is what
# tells the viewer which part of it the policy is not seeing
_CROP_COLOR = (0, 0, 220)
_CROP_EDGE_COLOR = (0, 0, 255)
_CROP_ALPHA = 0.4
# the vector road spine (core.world.RoadSpine) drawn on top of the BEV: the same
# road the surface fill shows, but as the chain of quads the world model is made
# of, so the shapes the model uses are visible rather than inferred. Violet is
# free of the other overlays (yellow outlines, magenta centerline, cyan gates,
# steel-blue surface, red->green beams)
_SPINE_COLOR = (200, 120, 255)
_SPINE_NODE_COLOR = (255, 255, 255)
_SPINE_ALPHA = 0.18
# the ego's oriented bounding box, measured from the game and drawn as a wire
# frame with its height folded into the panel's vertical axis
_EGO_BOX_COLOR = (80, 220, 255)
_EGO_BOX_TOP_COLOR = (255, 255, 255)


def _crop_regions(crop):
    """The grid rectangles a cut drops, as (row0, row1, col0, col1) in BEV grid
    units: the rows behind the car for a half, plus the columns out to the sides
    of the forward half for a quarter. Nothing for an uncut grid."""
    if crop not in ("half", "quarter"):
        return []
    regions = [(BEV_HALF, BEV_N, 0, BEV_N)]
    if crop == "quarter":
        regions.append((0, BEV_HALF, 0, BEV_SIDE_CUT))
        regions.append((0, BEV_HALF, BEV_N - BEV_SIDE_CUT, BEV_N))
    return regions


def make_layout(width=960):
    """Pixel layout for a 16:9 window: the square LiDAR BEV on the left (as
    large as it fits, at x=0), the telemetry panel on the right, and the beam
    ray unit vectors in pixels per metre. Grid convention (see
    wrappers.bev_to_beams): row 0 = forward, col 0 = left, and a cell is
    2 * LIDAR_MAX_DIST / BEV_N metres across."""
    height = width * 9 // 16
    bev_px = min(height, width - PANEL_MIN_W - 32)
    gap = 16
    k = bev_px / (2.0 * LIDAR_MAX_DIST)
    return SimpleNamespace(
        width=width,
        height=height,
        bev_px=bev_px,
        panel_x0=bev_px + gap,
        panel_x1=width - 16,
        beam_ux=-np.sin(_TH) * k,
        beam_uy=-np.cos(_TH) * k,
        center=(bev_px // 2, bev_px // 2),
        s=height / 480.0,  # panel scale factor (the layout is drawn at 480)
    )


def make_traces():
    """The rolling telemetry windows, one per trace (see _TRACE_SPECS)."""
    return {label: deque(maxlen=TRACE_LEN) for label, *_ in _TRACE_SPECS}


def enqueue_latest(q, payload):
    """Put payload into a maxsize=1 queue without blocking: if the slot is
    full (the display thread is behind), drop the older frame."""
    try:
        q.put_nowait(payload)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(payload)


def _full_bev(bev):
    """The BEV as the window draws it: always the full (BEV_N, BEV_N) grid.

    A policy handed only part of the BEV (--half-bev, --quarter-bev) still gets the
    whole bird's-eye view in the window - the env renders it and the rig keeps it
    (see DebugWindowWrapper._extras), and the cells the observation drops are
    shaded red (see _shade_crop). When neither is available (a dummy env, a
    dataset recorded on a cut image), the missing rows behind the car are padded
    empty: the road outlines, the route and the beams are all keyed on the full
    grid, so a short image would be stretched and every overlay would land in the
    wrong place.
    """
    if bev is None:
        return None
    grid = np.asarray(bev)
    missing = BEV_N - grid.shape[-2]
    if missing <= 0:
        return grid
    pad = [(0, 0)] * grid.ndim
    pad[-2] = (0, missing)
    return np.pad(grid, pad)


def _open_window(cv2, title):
    """Create the window without Qt's toolbar, statusbar or right-click menu.

    A window cv2 has never been given is made with the expanded GUI, which bolts
    a row of zoom/save/panel buttons and a statusbar onto the frame and a
    "Display properties window" menu onto right-clicks. The plain GUI flags ask
    for a window with none of that, so the frame is all there is.
    """
    try:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    except Exception:  # noqa: BLE001 - a cv2 without the GUI flags just gets the default
        pass


def _map_window(cv2, title):
    """Make the cv2 window visible so it actually shows.

    cv2/Qt creates the window from the display thread, but in some contexts
    (notably once the game has been launched) it is left in the X11 Withdrawn
    state - created but never mapped - so it never shows. Ask Qt to show it
    (WND_PROP_VISIBLE) and keep it on top (WND_PROP_TOPMOST, best-effort: some
    builds ignore it). Pure cv2, no external tools.
    """
    try:
        cv2.setWindowProperty(title, cv2.WND_PROP_VISIBLE, 1)
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    except Exception:  # noqa: BLE001 - the window is a best-effort extra
        pass


def _scalar(value):
    """One float from an observation channel ((1,) array) or 0.0."""
    if value is None:
        return 0.0
    return float(np.asarray(value).reshape(-1)[0])


def _shade_crop(cv2, img, crop, L, scale):
    """Shade the grid cells a --half-bev or --quarter-bev observation drops, in
    translucent red with a solid edge, so the window still shows the whole bird's
    eye view while marking the part the policy cannot see."""
    for row0, row1, col0, col1 in _crop_regions(crop):
        y0, y1 = int(row0 * scale), int(row1 * scale)
        x0, x1 = int(col0 * scale), int(col1 * scale)
        if x1 <= x0 or y1 <= y0:
            continue
        region = np.zeros((L.bev_px, L.bev_px), np.float32)
        region[y0:y1, x0:x1] = _CROP_ALPHA
        color = np.asarray(_CROP_COLOR, np.float32)
        img[:] = ((1.0 - region[..., None]) * img
                  + region[..., None] * color).astype(np.uint8)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), _CROP_EDGE_COLOR, 1)


def _draw_spine(cv2, img, spine, L):
    """The road spine on the BEV panel: a translucent fill over the cells the
    quads cover, every quad stroked, and a dot at each spine node, so the
    connected chain of shapes the world model is built from is visible.``spine``
    is the rig's overlay dict: ``{"quads": (K, 4, 2), "nodes": (K, 2),
    "cells": (BEV_N, BEV_N)}`` in grid (row, col) units."""
    if not spine:
        return
    scale = L.bev_px / BEV_N
    cells = spine.get("cells")
    if cells is not None:
        mask = cv2.resize(np.asarray(cells, np.uint8), (L.bev_px, L.bev_px),
                          interpolation=cv2.INTER_NEAREST)
        alpha = (mask > 0).astype(np.float32) * _SPINE_ALPHA
        color = np.asarray(_SPINE_COLOR, np.float32)
        img[:] = ((1.0 - alpha[..., None]) * img
                  + alpha[..., None] * color).astype(np.uint8)
    quads = spine.get("quads")
    for quad in [] if quads is None else quads:
        pts = np.asarray(quad, float)
        if pts.shape[0] < 3:
            continue
        xy = np.stack([pts[:, 1] * scale, pts[:, 0] * scale], axis=1)
        cv2.polylines(img, [xy.astype(np.int32).reshape(-1, 1, 2)], True,
                      _SPINE_COLOR, 1, cv2.LINE_AA)
    nodes = spine.get("nodes")
    for row, col in np.asarray([] if nodes is None else nodes, float):
        cv2.circle(img, (int(col * scale), int(row * scale)),
                   max(1, int(round(scale * 0.2))), _SPINE_NODE_COLOR, -1,
                   cv2.LINE_AA)


def _beam_dists(p, show_beams=True):
    """The beam readings the window draws, in metres, one per bearing.

    They are the rays the policy is handed when the observation carries them
    (``--beams``). A policy that carries the road as geometry has no beams of its
    own, so those are read off the road's footprint only when ``show_beams`` says
    the reading matters to the run - which is what a distillation from a beams
    teacher does; an ordinary 3D run leaves them off, since nothing there reads
    them. Failing both, they are the LiDAR BEV's own. A frame stack keeps its
    newest frame last, so what is drawn is the current reading. None when there is
    neither a beams channel, a road the run cares about, nor a grid to trace rays
    on.
    """
    beams = p.get("beams")
    if beams is not None:
        return np.asarray(beams, float).reshape(-1, N_BEAMS)[-1] * LIDAR_MAX_DIST
    if not show_beams:
        return None
    road = p.get("road_front")
    if road is not None:
        road = np.asarray(road, float)
        behind = p.get("road_back")
        back = np.zeros((0, 2, 3), float) if behind is None else np.asarray(behind, float)
        # the margin points are in the car's frame while the bearings start at the
        # direction the car is travelling, so the view's travel direction is what
        # turns one into the other
        return road_to_beams(road[..., -3:], back[..., -3:],
                             (p.get("view3d") or {}).get("travel")) * LIDAR_MAX_DIST
    bev = p.get("bev")
    if bev is not None and bev.shape[-2:] == (BEV_N, BEV_N):
        return bev_to_beams(bev) * LIDAR_MAX_DIST
    return None


def _beam_rays(dists, travel=None):
    """Each reading as a ``(start, end)`` pair in car-frame metres: the bearing the
    beam points along, measured from ``travel`` (the direction the car is going),
    out to the distance it reports."""
    ang = np.deg2rad(BEAM_ANGLES)
    t = np.asarray(travel, float)[:2] if travel is not None else np.array([1.0, 0.0])
    norm = np.linalg.norm(t)
    if norm < 1e-9:
        t = np.array([1.0, 0.0])
    else:
        t = t / norm
    ux = np.cos(ang) * t[0] - np.sin(ang) * t[1]
    uy = np.cos(ang) * t[1] + np.sin(ang) * t[0]
    ends = np.stack([ux * dists, uy * dists, np.zeros(len(dists))], axis=1)
    return np.stack([np.zeros_like(ends), ends], axis=1)


def _view_from_observation(obs, rig):
    """The 3D panel's view when the rig cannot give one.

    The road channels the observation carries are the same margin points the rig's
    view holds, scaled by ``SPINE_SCALE_M``, so an episode whose env has no rig of
    its own (the client of a hosted env, the road coming from the game's host) still
    draws its road. Where there is no road either - an episode that never got a
    route - the channels are the neutral zeros and the panel shows the car's box on
    empty sky, or nothing at all: the window keeps showing the world the model is
    handed instead of slipping back to a bird's-eye view it is not.
    """
    front = np.asarray(obs.get("road_front"), float)
    back = np.asarray(obs.get("road_back"), float)
    # a frame stack keeps its newest frame last, so that is the one drawn
    if front.ndim == 4:
        front = front[..., -3:]
    if back.ndim == 4:
        back = back[..., -3:]
    if front.ndim != 3 or front.shape[1:] != (2, 3):
        front = np.zeros((0, 2, 3), float)
    if back.ndim != 3 or back.shape[1:] != (2, 3):
        back = np.zeros((0, 2, 3), float)
    ego = None
    car_height = None
    travel = None
    # the steering channel is the normalised wheel position the model is handed,
    # newest frame last; the panel turns the front tyres by it
    steering = 0.0
    channel = obs.get("steering")
    if channel is not None:
        values = np.asarray(channel, float).reshape(-1)
        if values.size and np.isfinite(values[-1]):
            steering = float(values[-1])
    if rig is not None:
        try:
            local = rig.ego_local_box()
            if local is not None:
                ego = ground_base(local)
                car_height = float(box_extents(local)[2])
            theta = np.deg2rad(rig._bev_rotation_angle())
            travel = np.array([np.cos(theta), np.sin(theta), 0.0], float)
        except Exception:
            pass   # no pose to place the car on: the panel is just empty sky
    # a waypoint with nothing in it is its two margin points left at zero, so the
    # number of filled ones is how much road there is to draw
    filled = int((front != 0).any(axis=(1, 2)).sum()
                 + (back != 0).any(axis=(1, 2)).sum())
    return {"edges": front * SPINE_SCALE_M, "edges_back": back * SPINE_SCALE_M,
            "ego": ego, "car_height": car_height, "travel": travel,
            "steering": steering, "segments": max(filled - 1, 0)}


def _draw_view3d(cv2, frame, view, L, beams=None):
    """The 3D road view in the panel the BEV would occupy.

    ``view`` is the rig's road_spine_view dict: the road in front of the car and the
    road behind it as the margin points of their waypoints, plus the four corners of
    the face the car stands on and the metres from it to the roof, all in the car's own
    frame with the middle of that face at the origin, level with the road surface at the
    car. They are rasterized from a camera behind and above the car aimed along the
    direction it is travelling, so the panel shows the road as the model sees it: a
    ribbon of connected quads tilting with the bank, with the baked low-poly hull of
    a car standing on it - body, greenhouse and four tyres, the front pair turned by
    the steering - and turned by its drift angle. Where the rig gives it, the
    ribbon is drawn from the denser chain (``draw_edges``) rather than the channel's
    ladder lines, so a tight bend follows the road instead of the chord across its
    corner. Waypoints carrying no road - the empty slots of the fixed-size channels -
    are left out, so the ribbon stops where the road does instead of running back
    through the car. ``beams`` is the ``(N, 2, 3)`` start and end point of every beam
    ray, drawn over the road so the readings the model is handed are visible, not just
    the surface they run along. Every margin point the channels carry is then marked in
    translucent green over the whole scene, and the car frame those coordinates are
    measured in - its origin under the middle of the car with a stub of each axis - is
    drawn on top of it all, so the panel says plainly which samples the policy is handed
    instead of leaving the viewer to assume it sees a solid world.
    """
    # the rig's denser chain when it has one: the model is handed the ladder lines,
    # and drawing them joined by chords cuts the corner off a tight bend, painting
    # road over ground the road never covers
    front = view.get("draw_edges", view.get("edges", view.get("points")))
    back = view.get("draw_edges_back", view.get("edges_back", view.get("back")))
    if front is not None and back is not None:
        road = render3d.road_quads(front, back)
    else:
        road = front if front is not None else view.get("quads")
    # the green markers go on the points the channels themselves carry, not on the
    # denser chain: the model is handed the ladder of samples, and the ribbon is
    # only how the panel joins them up
    samples = (view.get("edges"), view.get("edges_back"))
    if samples[0] is None and samples[1] is None:
        samples = (front, back)
    frame[:L.bev_px, :L.bev_px] = render3d.render_view(
        cv2, road, view.get("ego"), L.bev_px, L.bev_px, view.get("travel"), beams,
        view.get("car_height"), view.get("steering"), obs_points=samples)


def _draw_ego_box(cv2, img, box, L):
    """The ego's bounding box as a wire frame on the BEV panel.

    ``box`` is the eight corners in the car's BEV frame as (forward, left, up)
    metres (see VehicleRig.ego_box_overlay). The grid collapses height, so the
    up coordinate is folded into the panel's vertical axis at the same metres per
    pixel as the planar axes: the box reads as a 3-D box standing on the road."""
    if box is None:
        return
    box = np.asarray(box, float)
    if box.shape[0] != 8:
        return
    px_per_m = L.bev_px / (2.0 * LIDAR_MAX_DIST)

    def px(corner):
        fwd, left, up = corner
        return (int((LIDAR_MAX_DIST - left) * px_per_m),
                int((LIDAR_MAX_DIST - fwd - up) * px_per_m))

    pts = [px(c) for c in box]
    bottom = [pts[i] for i in (0, 3, 7, 4)]
    top = [pts[i] for i in (1, 2, 6, 5)]
    cv2.polylines(img, [np.array(bottom, np.int32).reshape(-1, 1, 2)], True,
                  _EGO_BOX_COLOR, 1, cv2.LINE_AA)
    cv2.polylines(img, [np.array(top, np.int32).reshape(-1, 1, 2)], True,
                  _EGO_BOX_TOP_COLOR, 1, cv2.LINE_AA)
    for i, j in ((0, 1), (3, 2), (7, 6), (4, 5)):
        cv2.line(img, pts[i], pts[j], _EGO_BOX_TOP_COLOR, 1, cv2.LINE_AA)


def _draw_bev(cv2, frame, grid, dists, L, x0, outlines=None, centerline=None,
              waypoints=None, surface=None, crop=None, spine=None, ego_box=None):
    """One BEV panel at column offset ``x0``: the grid resized to the panel
    (uint8 as-is, float scaled 0..1 -> 0..255) with the route's road surface
    painted translucently over it (``surface``: an (BEV_N, BEV_N) occupancy
    mask of the road the route runs on, from the rig's route_surface_cells),
    the road surface edge outlines (``outlines``: (outline, active) tuples,
    outline a (row, col) polyline in grid units from the rig, active = the road
    surface the car is closest to - drawn bright, the other surfaces dim), the
    merged road centerline (``centerline``: (row, col) points in grid units),
    the route waypoints (``waypoints``: a dict with "points" (row, col) gate
    positions and "state" (0 = not crossed, 1 = passed toward the goal, -1 =
    passed the other way), drawn as arrows pointing in the car's pointing
    direction), the vector road spine (``spine``, see _draw_spine) and the ego's
    bounding box (``ego_box``, see _draw_ego_box), and the beam rays (``dists``
    in metres, one per beam) drawn from the panel center, red (near) to green
    (far). ``crop`` ("half" or "quarter") shades the grid cells the observation
    drops, so the whole bird's eye view is still on the panel and the part the
    policy cannot see is marked."""
    if grid.ndim == 3:
        grid = grid[0]
    if grid.dtype != np.uint8:
        grid = (np.clip(grid, 0.0, 1.0) * 255.0).astype(np.uint8)
    # the overlays are stroked onto the panel image rather than the window
    # frame: a route or road that runs past the LiDAR range has grid points
    # outside the panel, and drawing them straight onto the frame would paint
    # over the telemetry panel next to it
    img = cv2.cvtColor(cv2.resize(grid, (L.bev_px, L.bev_px),
                                  interpolation=cv2.INTER_NEAREST),
                       cv2.COLOR_GRAY2BGR)
    scale = L.bev_px / BEV_N
    if crop:
        _shade_crop(cv2, img, crop, L, scale)
    if surface is not None:
        # the route's road goes under everything else on the panel: the fill
        # is translucent so the BEV still reads through it, and the stroke
        # marks the edge the on-road test stops at
        mask = cv2.resize(np.asarray(surface, np.uint8),
                          (L.bev_px, L.bev_px),
                          interpolation=cv2.INTER_NEAREST)
        alpha = (mask > 0).astype(np.float32) * _ROUTE_SURFACE_ALPHA
        color = np.asarray(_ROUTE_SURFACE_COLOR, np.float32)
        img = ((1.0 - alpha[..., None]) * img
               + alpha[..., None] * color).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for poly in contours:
            cv2.polylines(img, [poly], True, _ROUTE_SURFACE_EDGE_COLOR, 1,
                          cv2.LINE_AA)
    if outlines:
        # grid (row, col) units -> panel pixels (row 0 = top = forward,
        # col 0 = left = the panel's left edge)
        for item in outlines:
            poly, active = (item if isinstance(item, (tuple, list))
                            else (item, True))
            color = _ROAD_OUTLINE_COLOR if active else _ROAD_OUTLINE_DIM_COLOR
            pts = np.asarray(poly, float)
            if pts.shape[0] < 2:
                continue
            xy = np.stack([pts[:, 1] * scale, pts[:, 0] * scale], axis=1)
            cv2.polylines(img, [xy.astype(np.int32).reshape(-1, 1, 2)], False,
                          color, 1, cv2.LINE_AA)
    if centerline is not None:
        pts = np.asarray(centerline, float)
        if pts.shape[0] >= 2:
            xy = np.stack([pts[:, 1] * scale, pts[:, 0] * scale], axis=1)
            cv2.polylines(img, [xy.astype(np.int32).reshape(-1, 1, 2)], False,
                          _CENTERLINE_COLOR, 2, cv2.LINE_AA)
    if waypoints is not None:
        pts = np.asarray(waypoints["points"], float)
        if pts.shape[0]:
            state = np.asarray(waypoints["state"], int)
            xy = np.stack([pts[:, 1] * scale, pts[:, 0] * scale], axis=1)
            for (x, y), st in zip(xy, state):
                color = (_GATE_PASSED_COLOR if st > 0
                         else _GATE_REVERSED_COLOR if st < 0
                         else _WAYPOINT_COLOR)
                # the arrow points in the car's pointing direction (up in
                # the BEV: row 0 = forward = the car's -y local axis)
                cv2.arrowedLine(img, (int(x), int(y)),
                                (int(x), int(y - 10.0)),
                                color, 1, cv2.LINE_AA, tipLength=0.6)
    _draw_spine(cv2, img, spine, L)
    _draw_ego_box(cv2, img, ego_box, L)
    cx, cy = L.center[0], L.center[1]
    for ux, uy, dist in zip(L.beam_ux, L.beam_uy, dists):
        ex, ey = int(cx + ux * dist), int(cy + uy * dist)
        t = min(1.0, max(0.0, dist / LIDAR_MAX_DIST))
        color = (0, int(255 * t), int(255 * (1.0 - t)))
        cv2.line(img, (cx, cy), (ex, ey), color, 1)
        cv2.circle(img, (ex, ey), 2, color, -1)
    frame[:L.bev_px, x0:x0 + L.bev_px] = img


def _label(cv2, frame, text, x0, L):
    cv2.putText(frame, text, (x0 + 4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * L.s, (255, 255, 255), max(1, int(round(L.s))),
                cv2.LINE_AA)


def _draw_steering(cv2, frame, steering, cx, cy, r, s):
    """A semi-circle steering gauge (the upper half of a circle) with an
    indicator needle sweeping -90 (left) .. +90 (right), 0 = straight ahead.
    ``steering`` is the normalised wheel position in [-1, 1] (the observed
    steering channel, not the commanded action)."""
    lw = max(1, int(round(s)))
    # the gauge arc: cv2 angles 0 (right) .. 180 (left) = the upper half
    cv2.ellipse(frame, (cx, cy), (r, r), 0, 0, 180, (120, 120, 120), lw)
    # tick marks at -90, -45, 0, 45, 90
    for tick in (-90, -45, 0, 45, 90):
        th = np.deg2rad(90.0 - tick)
        cv2.line(frame,
                 (int(cx + (r - 8 * s) * np.cos(th)),
                  int(cy - (r - 8 * s) * np.sin(th))),
                 (int(cx + r * np.cos(th)), int(cy - r * np.sin(th))),
                 (120, 120, 120), lw)
    # the needle: steering 0 = up, +1 = right, -1 = left
    th = np.deg2rad(90.0 - steering * 90.0)
    ex, ey = int(cx + r * np.cos(th)), int(cy - r * np.sin(th))
    cv2.line(frame, (cx, cy), (ex, ey), (0, 200, 255),
             max(2, int(round(2 * s))), cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), max(2, int(round(3 * s))), (0, 200, 255), -1)
    cv2.putText(frame, f"steer {steering:+.2f}",
                (cx - int(35 * s), cy + int(16 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4 * s, (255, 255, 255), lw,
                cv2.LINE_AA)


def _draw_panel(cv2, frame, p, traces, L):
    x0, x1 = L.panel_x0, L.panel_x1
    s = L.s

    def px(v):
        return max(1, int(round(v * s)))

    gear = int(round(p["gear"] * (MAX_GEAR + 1) - 1.0))
    shift = "yes" if p["shifting"] > 0.5 else "no"
    # the gear line is green in a forward gear, red in reverse, white in neutral
    gear_color = ((0, 255, 0) if gear >= 1 else
                  (0, 0, 255) if gear < 0 else (255, 255, 255))
    cl_dist = p.get("centerline_dist")
    cl_text = f"{cl_dist:5.2f} m" if cl_dist is not None else "   ---"
    onroad = p.get("on_road")
    or_text = ("yes" if onroad else "no") if onroad is not None else "---"
    or_color = ((0, 255, 0) if onroad else (0, 0, 255)) \
        if onroad is not None else (255, 255, 255)
    atk = p.get("attack_angle")
    atk_text = f"{atk:+6.1f} deg" if atk is not None else "   ---"
    # the attack angle is green when aligned (near 0), red when facing back
    # (near ±180)
    atk_color = ((0, 255, 0) if atk is not None and abs(atk) < 45.0
                 else (0, 0, 255) if atk is not None and abs(atk) > 135.0
                 else (255, 255, 255))
    turn = p.get("turn_ahead")
    # how sharply the road bends over the stretch of route just ahead of the
    # car (see rig.route_turn_ahead); --- when there is no route
    turn_text = f"{turn:+6.1f} deg" if turn is not None else "   ---"
    target = p.get("ideal_speed")
    if target is None:
        tg_text, tg_color = "   ---", (255, 255, 255)
    else:
        # the speed the route asks for: green when the car is inside the reward's
        # tolerance of it, amber when it is over or under
        tg_text = f"{target:6.1f} kph"
        tg_color = ((0, 255, 0)
                    if abs(p["speed"] - target) <= target * SPEED_TOLERANCE
                    else (255, 200, 0))
    lines = (
        (f"SPEED   {p['speed']:6.1f} kph", (255, 255, 255)),
        (f"TARGET  {tg_text:>9s}", tg_color),
        (f"ANGLE   {p['angle']:6.1f} deg", (255, 255, 255)),
        (f"RPM     {p['rpm']:6.2f}", (255, 255, 255)),
        (f"GEAR    {gear:6d}", gear_color),
        (f"FFB     {p['ffb']:6.2f}", (255, 255, 255)),
        (f"REWARD  {p['reward']:6.3f}",
         (0, 255, 0) if p["reward"] >= 0 else (0, 0, 255)),
        (f"SHIFT   {shift:>6s}", (0, 200, 255) if shift == "yes" else (255, 255, 255)),
        (f"CENTER  {cl_text:>7s}", _CENTERLINE_COLOR),
        (f"ONROAD  {or_text:>4s}", or_color),
        (f"ATTACK  {atk_text:>8s}", atk_color),
        (f"TURN    {turn_text:>9s}", (255, 255, 255)),
    )
    y = px(24)
    for text, color in lines:
        cv2.putText(frame, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s,
                    color, max(1, int(round(s))), cv2.LINE_AA)
        y += px(24)

    # actions: vertical bars (throttle / brake / parking brake, 0..1) and a
    # semi-circle steering gauge showing the wheel position the car actually
    # has, on the right of the text list (the traces fill the space below)
    a = p["action"]
    pedals = p.get("pedals")
    if a is not None or pedals is not None:
        if pedals is not None:
            # the pedals the car was actually commanded with this tick: read off
            # the electrics sensor for a person or the built-in AI, and taken
            # from the airspeed mask and the shift rules for an agent, so the
            # bars never show a throttle the gearbox was not in
            throttle, brake, parkingbrake = (
                float(np.clip(v, 0.0, 1.0)) for v in pedals[:3])
        elif a is not None:
            a = np.asarray(a, dtype=np.float64)
            if a.size >= STEERING_AXES + 2 + len(ALLOWED_GEARS):
                # the gear channel is the throttle, so the bars show the pedals
                # that survive the exclusive-pedal rule, not the raw values
                throttle, brake, parkingbrake = pedals_from_action(a)
            else:
                # an older recording: [steering, throttle/brake, parkingbrake]
                pedal = (float(a[STEERING_AXES]) if a.size > STEERING_AXES
                         else 0.0)
                throttle, brake = max(0.0, pedal), max(0.0, -pedal)
                parkingbrake = (max(0.0, float(a[STEERING_AXES + 1]))
                                if a.size > STEERING_AXES + 1 else 0.0)
        ax0 = x0 + px(132)  # right of the text list
        bar_top = px(24)
        bar_h = px(80)
        bar_w = px(24)
        bar_gap = px(8)
        bars = (
            ("thr", throttle, (0, 165, 255)),
            ("brake", brake, (0, 0, 255)),
            ("pb", parkingbrake, (160, 32, 240)),
        )
        bx = ax0
        for label, value, color in bars:
            by0, by1 = bar_top, bar_top + bar_h
            cv2.rectangle(frame, (bx, by0), (bx + bar_w, by1), (60, 60, 60), 1)
            fill = int(bar_h * value)
            if fill > 0:
                cv2.rectangle(frame, (bx, by1 - fill), (bx + bar_w, by1), color, -1)
            cv2.putText(frame, label, (bx, by1 + px(14)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * s, (255, 255, 255), max(1, int(round(s))), cv2.LINE_AA)
            bx += bar_w + bar_gap
        # steering gauge to the right of the bars
        r = px(45)
        cx = bx + px(12) + r
        cy = bar_top + bar_h
        _draw_steering(cv2, frame, float(p["steering"]), cx, cy, r, s)

    # telemetry traces: fill the remaining space below the text list / actions
    # (the text list's last line, TURN, has its baseline at px(312), so the
    # traces start below it to avoid overlapping the text)
    trace_top = px(328)
    trace_bottom = L.height - px(16)
    n_traces = len(_TRACE_SPECS)
    trace_gap = px(8)
    trace_h = max(1,
                  (trace_bottom - trace_top - (n_traces - 1) * trace_gap) // n_traces)
    ty = trace_top
    for (label, lo, hi, color), value in zip(
            _TRACE_SPECS, (p["angle"], p["speed"], p["ffb"])):
        trace = traces[label]
        trace.append(value)
        ty0, ty1 = ty, ty + trace_h
        cv2.rectangle(frame, (x0, ty0), (x1, ty1), (60, 60, 60), 1)
        cv2.putText(frame, label, (x0 + 4, ty0 + px(14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * s, (180, 180, 180), max(1, int(round(s))), cv2.LINE_AA)
        if lo < 0.0 < hi:
            zy = int(ty1 - (0.0 - lo) / (hi - lo) * (ty1 - ty0))
            cv2.line(frame, (x0, zy), (x1, zy), (90, 90, 90), 1)
        m = len(trace)
        if m > 1:
            # fixed scale (one full window of TRACE_LEN samples spans the
            # panel): the newest sample sits at the right edge and the older
            # ones slide out the left, instead of the trace being rescaled to
            # fit the panel (which compressed it while it was shorter than a
            # full window)
            step = (x1 - x0) / (TRACE_LEN - 1)
            xs = x1 - (m - 1 - np.arange(m)) * step
            ys = ty1 - (np.asarray(trace) - lo) / (hi - lo) * (ty1 - ty0)
            pts = np.stack([xs, ys], axis=-1).astype(np.int32)
            pts = np.clip(pts, 0, (L.width, L.height)).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], False, color, 1, cv2.LINE_AA)
        ty = ty1 + trace_gap


def _render_frame(cv2, p, traces, L, show_beams=True):
    """Draw one frame (the 3D road view or the (road-corrected) LiDAR BEV with its
    road surface outlines and beams on the left, telemetry on the right) and
    return it as a uint8 BGR array."""
    frame = np.zeros((L.height, L.width, 3), np.uint8)
    dists = _beam_dists(p, show_beams)
    view = p.get("view3d")
    if view is not None:
        # in 3D mode the road model itself is the panel: the same quads the
        # observation carries, seen from a camera fixed above the car, instead
        # of the top-down BEV they would be read as, with the beam rays drawn
        # over them so the readings the model is handed are visible on the road
        # they were taken from
        rays = (_beam_rays(dists, view.get("travel")) if dists is not None else None)
        _draw_view3d(cv2, frame, view, L, rays)
        # an episode with no road to carry (no route, a road the spine could not
        # be built from) says so on the panel instead of showing the BEV
        if not view.get("segments"):
            _label(cv2, frame, "3D ROAD VIEW (no road this episode)", 0, L)
        else:
            _label(cv2, frame, "3D ROAD VIEW + BEAMS" if rays is not None
                   else "3D ROAD VIEW", 0, L)
    elif p["bev"] is not None:
        # beam overlay: one ray per beam, from the beams the policy is handed
        # (--beams), from the road it carries as geometry, or from the LiDAR BEV;
        # the grid's own axes are the travel direction, so the bearings need no
        # rotation here
        _draw_bev(cv2, frame, p["bev"], dists if dists is not None else [], L, 0,
                  p.get("road_outlines"), p.get("centerline"), p.get("waypoints"),
                  p.get("road_surface"), p.get("bev_crop"), p.get("spine"),
                  p.get("ego_box"))
        _label(cv2, frame, "LiDAR BEV", 0, L)
    _draw_panel(cv2, frame, p, traces, L)
    return frame


def _payload_from(obs, action, reward, bev, outlines=None, centerline=None,
                  centerline_dist=None, on_road=None, waypoints=None,
                  attack_angle=None, turn_ahead=None, beams=None, pedals=None,
                  ideal_speed=None, surface=None, crop=None, spine=None,
                  ego_box=None, view3d=None):
    """The frame payload dict for one update (the display thread renders it).
    ``outlines``: the road surface edge outlines in BEV grid (row, col) units,
    as (outline, active) tuples (active = the road surface the car is closest
    to); a bare outline array is treated as active (None when the env has no
    rig / navigraph). ``centerline``: the merged road centerline in BEV grid
    (row, col) units (None when there is no road); ``centerline_dist``: the
    distance from the car to it, in metres. ``on_road``: whether the car is on
    the road the route runs on (a bool, see rig.on_road; None when unknown).
    ``surface``: the (BEV_N, BEV_N) occupancy mask of the road the route runs on
    (see rig.route_surface_cells), painted translucently on the BEV panel. ``waypoints``: the
    route waypoints (gates) in BEV grid (row, col) units, as a dict with
    "points" / "state" (see route_waypoints; None when there is no
    route). ``attack_angle``: the attack angle on the route centerline in
    degrees (see rig.route_attack_angle; None when there is no
    route). ``turn_ahead``: how sharply the route bends over the stretch of
    centerline just ahead of the car, in signed degrees (see
    rig.route_turn_ahead; shown in the telemetry panel; None when the env has
    no rig). ``beams``: the 20 beam
    distances the observation already carries (see BeamsWrapper), so the window
    draws the rays the policy actually sees. ``pedals``: the (throttle, brake,
    parking brake) the car really received this tick, read straight off the
    electrics sensor (see BeamNGBaseEnv._read_pedals); when present the pedal
    bars use it, because the action's gear channel only expresses throttle over
    its engaged band and the pedal rule can shut it."""
    if bev is None:
        bev = obs.get("bev")
    return {
        "bev": _full_bev(bev).copy() if bev is not None else None,
        "road_outlines": (
            [((np.asarray(o[0], float), bool(o[1])) if isinstance(o, (tuple, list))
              else (np.asarray(o, float), True)) for o in outlines]
            if outlines else None),
        "centerline": (np.asarray(centerline, float)
                       if centerline is not None and len(centerline) else None),
        "centerline_dist": (float(centerline_dist)
                            if centerline_dist is not None
                            and np.isfinite(centerline_dist) else None),
        "on_road": (bool(on_road) if on_road is not None else None),
        "road_surface": (np.asarray(surface, np.uint8)
                         if surface is not None else None),
        "spine": (None if spine is None else
                  {"quads": np.asarray(spine["quads"], float),
                   "nodes": np.asarray(spine["nodes"], float),
                   "cells": np.asarray(spine["cells"], np.uint8),
                   "segments": int(spine["segments"])}),
        "ego_box": (np.asarray(ego_box, float)
                    if ego_box is not None and len(ego_box) == 8 else None),
        "view3d": (None if view3d is None else
                   {"points": np.asarray(view3d.get("edges",
                                               view3d.get("points")), float),
                    "back": (np.asarray(view3d["edges_back"], float)
                             if view3d.get("edges_back") is not None
                             and len(view3d["edges_back"]) else None),
                    "ego": (np.asarray(view3d["ego"], float)
                            if view3d.get("ego") is not None else None),
                    "car_height": (float(view3d["car_height"])
                                   if view3d.get("car_height") else None),
                    "travel": np.asarray(view3d.get("travel"), float)
                    if view3d.get("travel") is not None else None,
                    "steering": (float(view3d["steering"])
                                 if view3d.get("steering") is not None else 0.0),
                    "segments": int(view3d.get("segments", 0))}),
        "road_front": (np.asarray(obs["road_front"], float)
                       if obs.get("road_front") is not None else None),
        "road_back": (np.asarray(obs["road_back"], float)
                      if obs.get("road_back") is not None else None),
        "bev_crop": crop if crop in ("half", "quarter") else None,
        "waypoints": (
            {"points": np.asarray(waypoints["points"], float),
             "state": np.asarray(waypoints["state"], np.int8)}
            if waypoints is not None and len(waypoints["points"]) else None),
        "attack_angle": (float(attack_angle)
                         if attack_angle is not None
                         and np.isfinite(attack_angle) else None),
        "turn_ahead": (float(turn_ahead)
                       if turn_ahead is not None and np.isfinite(turn_ahead)
                       else None),
        "beams": (np.asarray(beams, float)
                  if beams is not None else None),
        "speed": _scalar(obs.get("airspeed")) * AIRSPEED_MAX_KPH,
        "angle": _scalar(obs.get("drift_angle")) * 180.0,
        "rpm": _scalar(obs.get("rpm")),
        "gear": _scalar(obs.get("gear")),
        "shifting": _scalar(obs.get("is_shifting")),
        "ffb": _scalar(obs.get("ffb")),
        "steering": _scalar(obs.get("steering")),
        "reward": float(reward),
        "ideal_speed": (float(ideal_speed)
                        if ideal_speed is not None and np.isfinite(ideal_speed)
                        else None),
        "action": (np.asarray(action, dtype=np.float32).copy()
                   if action is not None else None),
        "pedals": ([float(v) for v in pedals] if pedals is not None else None),
    }


class DebugWindow:
    """A live cv2 window fed by a background thread (see the module docstring).

    ``update`` is the agent-loop side: it snapshots the frame payload and
    enqueues it without blocking (drop-oldest), so a step pays only for the
    snapshot and the put. ``close`` stops the thread and destroys the window.
    """

    def __init__(self, title="drift debug", width=960, show_beams=True):
        import cv2  # lazy: the window is optional, so don't import it otherwise
        self._cv2 = cv2
        self._title = title
        self._show_beams = bool(show_beams)
        self._layout = make_layout(width)
        self._traces = make_traces()
        self._queue = queue.Queue(maxsize=1)
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def update(self, obs, action=None, reward=0.0, bev=None, outlines=None,
               centerline=None, centerline_dist=None, on_road=None,
               waypoints=None, attack_angle=None, turn_ahead=None,
               beams=None, pedals=None, ideal_speed=None, surface=None,
               crop=None, spine=None, ego_box=None, view3d=None):
        """Queue one frame for the display thread (non-blocking, drop-oldest).

        obs: the env's Dict observation (missing channels show as 0).
        action: the action vector [the two steering axes (left, right), brake,
        parking brake, one value per allowed gear - the gear value is also the
        throttle] (optional; shown as vertical throttle/brake/park-brake bars,
        while the steering gauge shows the wheel position from the observation).
        bev: the (road-corrected) LiDAR BEV image when the observation
        carries none (e.g. the obs went through BeamsWrapper).
        outlines: the road surface edge outlines that alter the BEV, as
        (outline, active) tuples in BEV grid (row, col) units (active = the
        road surface the car is closest to, drawn bright; the others dim).
        centerline: the merged road centerline in BEV grid (row, col) units
        (drawn on the BEV panel); centerline_dist: the distance from the car
        to it, in metres (shown in the telemetry panel).
        on_road: whether the car is on the road the route runs on (a bool, see
        rig.on_road; shown in the telemetry panel; None when unknown).
        surface: the (BEV_N, BEV_N) occupancy mask of the road the route runs on
        (see rig.route_surface_cells), painted translucently on the BEV panel.
        waypoints: the route waypoints (gates) in BEV grid (row, col) units,
        as a dict with "points" / "state" (see route_waypoints; drawn as
        arrows pointing in the car's pointing direction on the BEV panel,
        green when passed toward the goal, red when passed the other way;
        None when there is no route).
        attack_angle: the attack angle on the route centerline in degrees
        (see rig.route_attack_angle; shown in the telemetry panel, green when
        aligned, red when facing back; None when there is no route).
        turn_ahead: how sharply the route bends over the stretch of centerline
        just ahead of the car, in signed degrees (see rig.route_turn_ahead;
        shown in the telemetry panel; --- when the env has no rig or no route).
        view3d: the road the world model carries in the car's own frame, as the
        rig's road_spine_view dict; when given it replaces the BEV panel.
        beams: the 20 beam distances the observation already carries, in [0, 1];
        the window draws those rays instead of deriving LiDAR ones from the BEV.
        pedals: the (throttle, brake, parking brake) the car really received, read
        off the electrics sensor; when given the bars use it rather than decoding
        the action, whose gear channel only carries throttle over its engaged
        band.
        ideal_speed: the speed the route asks for at the car's pose, in kph (see
        core.roads.Route.ideal_speed; shown in the telemetry panel as TARGET, the
        speed the reward's speed term is paying for; None when there is no route).
        crop: how the observation's BEV is cut ("half" or "quarter"); the window
        still draws the whole grid and shades the cells the policy does not get.
        spine: the vector road model of the stretch of route the world carries,
        as the rig's road_spine_overlay dict (see core.world.RoadSpine); its quads
        are filled and stroked on the BEV panel and its nodes dotted.
        ego_box: the ego's bounding box as (8, 3) ``(forward, left, up)`` metres
        in the car's BEV frame (see rig.ego_box_overlay); drawn as a wire frame
        with its height folded into the panel's vertical axis.
        view3d: the road the world model carries, in the car's own frame, as the
        rig's road_spine_view dict (see core.world.RoadSpine and
        core.render3d); when given it takes the place of the BEV panel, and the
        window shows the road as a 3D ribbon with the car's box on it.
        """
        if self._closed.is_set():
            return
        enqueue_latest(self._queue,
                       _payload_from(obs, action, reward, bev, outlines,
                                     centerline, centerline_dist, on_road,
                                     waypoints, attack_angle, turn_ahead,
                                     beams, pedals, ideal_speed, surface, crop,
                                     spine=spine, ego_box=ego_box,
                                     view3d=view3d))

    def close(self):
        """Stop the display thread and destroy the window (idempotent)."""
        if self._closed.is_set():
            return
        self._closed.set()
        enqueue_latest(self._queue, None)
        self._thread.join(timeout=2.0)

    def reopen(self):
        """Restart the display thread if it has stopped.

        The thread stops when the window is closed (e.g. the user presses Esc)
        or when the env is closed. A hosted env (host_game.py) is reused across
        training runs, so the window must come back on the next reset rather
        than staying dead for the rest of the host's life.
        """
        if self._thread.is_alive():
            return
        self._closed.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        cv2 = self._cv2
        shown = False
        mapped = False
        while True:
            payload = self._queue.get()
            if payload is None:
                break
            try:
                frame = _render_frame(cv2, payload, self._traces,
                                      self._layout, self._show_beams)
                if not shown:
                    _open_window(cv2, self._title)
                cv2.imshow(self._title, frame)
                shown = True
                if cv2.waitKey(1) & 0xFF == 27:  # Esc closes the window
                    break
                if not mapped:
                    # cv2/Qt can leave the window in the X11 Withdrawn state
                    # (created but never mapped), so it never shows; make it
                    # visible (a no-op when it is already mapped)
                    _map_window(cv2, self._title)
                    mapped = True
            except Exception as err:
                print(f"[debug] display thread stopped: {err!r}")
                break
        if shown:
            cv2.destroyAllWindows()


def _env_bev_crop(env):
    """How a wrapped env chain cuts the BEV ("full", "half" or "quarter").

    The cut wrapper can sit anywhere below the debug window, so the chain is
    walked down to find it; an env that never cuts the BEV gives "full".
    """
    node = env
    while node is not None:
        crop = getattr(node, "crop", None)
        if crop in ("half", "quarter"):
            return crop
        node = getattr(node, "env", None)
    return "full"


def _env_wants_3d(env):
    """Whether a wrapper below the window asks for the 3D road view (the
    Road3DWrapper sets ``view_3d``), so the window draws the road as the model
    carries it instead of the top-down BEV.

    The 3D wrapper can sit anywhere below the debug window, so the chain is
    walked down to find it.
    """
    node = env
    while node is not None:
        if getattr(node, "view_3d", False):
            return True
        node = getattr(node, "env", None)
    return False


class DebugWindowWrapper(gym.Wrapper):
    """Show the env in a live debug window (see DebugWindow).

    Wrap the env anywhere in the chain; the BEV and the road surface
    outlines are found either way (the observation, or the raw env's rig when
    the obs went through BeamsWrapper). A BEV cut applied anywhere below the
    window (--half-bev, --quarter-bev) is marked on the panel in red: the
    window still draws the whole grid, so the shading shows what the policy is
    not seeing. A 3D road wrapper anywhere below it (--road-3d) swaps the BEV
    panel for the 3D view of the road the model carries: in that mode none of the
    top-down rasters are computed, and the 3D panel is drawn even for an episode
    with no road at all, so the window never falls back to a grid the policy is
    not handed.

    Beam rays are drawn whenever the policy is handed beams. In 3D mode they are
    left off otherwise - a policy carried on road geometry is not reading beams -
    unless the caller passes ``show_beams=True``, as a distillation run does when
    its teacher reads beams.

        env = DebugWindowWrapper(env)
    """

    def __init__(self, env, show_beams=None, **window_kwargs):
        super().__init__(env)
        self.crop = _env_bev_crop(env)
        self.view_3d = _env_wants_3d(env)
        if show_beams is None:
            # a policy handed the road as geometry has no beams of its own, so the
            # rays drawn over it are derived rather than read: they are only worth
            # showing when something in the run uses them, which the caller says
            # with show_beams. A top-down run always shows its beams.
            spaces = getattr(env.observation_space, "spaces", {})
            show_beams = not self.view_3d or "beams" in spaces
        self.show_beams = bool(show_beams)
        self.window = DebugWindow(show_beams=self.show_beams, **window_kwargs)

    def _beams(self, obs):
        """The beams the observation already carries, so the window draws the
        rays the policy sees instead of recomputing the LiDAR ones."""
        return obs.get("beams")

    def _extras(self, obs):
        """The BEV, road surface outlines, merged road centerline, route
        waypoints, attack angle, on-road flag, the road surface the route runs
        on, the turn of the stretch of route ahead of the car, the vector road
        spine and the ego's bounding box for the window: from the observation
        when it carries the BEV, else from the raw env's rig (the obs went through
        BeamsWrapper; the rig keeps the last BEV it rendered and derives the
        outlines/centerline/waypoints/attack angle/on-road flag/turn/spine/box
        from its cached navigraph, route and vehicle state). All extras are None
        when the env has no rig (e.g. a replay-free dummy env).

        In 3D mode (--road-3d) none of the top-down rasters are computed at all:
        the panel is the road as the model carries it, so the BEV grid, its
        corridor, the surface outlines, the waypoints, the spine overlay and the
        box on the grid would be built and then thrown away. Only the scalars the
        telemetry panel shows are still read, and the 3D view is always built -
        an episode with no road to show draws an empty one rather than falling
        back to a bird's-eye view the policy is not handed."""
        rig = getattr(self.env.unwrapped, "rig", None)
        attack_angle = on_road = turn_ahead = None
        if rig is not None:
            fn = getattr(rig, "route_attack_angle", None)
            if fn is not None:
                attack_angle = fn()
            fn = getattr(rig, "on_road", None)
            if fn is not None:
                on_road = fn()
            fn = getattr(rig, "route_turn_ahead", None)
            if fn is not None:
                # the raw degrees: the panel shows them unsigned-normalized
                turn_ahead = fn()
        if self.view_3d:
            bev = outlines = centerline = waypoints = None
            surface = spine = ego_box = None
            fn = (getattr(rig, "road_centerline_dist", None)
                  if rig is not None else None)
            # only the distance to the centerline, which the panel prints: the
            # polyline is drawn on the grid that is not on screen here
            centerline_dist = fn() if fn is not None else None
            fn = (getattr(rig, "road_spine_view", None)
                  if rig is not None else None)
            view3d = fn() if fn is not None else None
            if view3d is None:
                view3d = _view_from_observation(obs, rig)
        else:
            bev, outlines, centerline, centerline_dist, waypoints, surface, \
                spine, ego_box = self._bev_extras(obs, rig)
            view3d = None
        return (bev, outlines, centerline, centerline_dist, on_road,
                waypoints, attack_angle, turn_ahead, surface, spine, ego_box,
                view3d)

    def _bev_extras(self, obs, rig):
        """The overlays the top-down panel draws: the BEV grid, the road surface
        outlines, the merged centerline (its polyline and the car's distance to
        it), the route waypoints, the road the route runs on, the vector spine and
        the ego box. All None when the env has no rig (see _extras)."""
        if rig is None:
            return obs.get("bev"), None, None, None, None, None, None, None
        # the window shows the whole bird's-eye view even when the policy is
        # looking at only part of it (--half-bev, --quarter-bev), so the car
        # keeps its place in the middle of the grid it was drawn for
        bev = obs.get("bev")
        if bev is None or bev.shape[-2:] != (BEV_N, BEV_N):
            bev = getattr(rig, "_last_bev", bev)
        outlines = centerline = centerline_dist = None
        waypoints = surface = spine = ego_box = None
        fn = getattr(rig, "road_surface_outlines", None)
        if fn is not None:
            outlines = fn() or None
        fn = getattr(rig, "road_centerline", None)
        if fn is not None:
            centerline, centerline_dist = fn()
        fn = getattr(rig, "route_waypoints", None)
        if fn is not None:
            wps = fn()
            waypoints = wps if wps is not None else None
        fn = getattr(rig, "route_surface_cells", None)
        if fn is not None:
            surface = fn()
        fn = getattr(rig, "road_spine_overlay", None)
        if fn is not None:
            spine = fn()
        fn = getattr(rig, "ego_box_overlay", None)
        if fn is not None:
            ego_box = fn()
        return (bev, outlines, centerline, centerline_dist, waypoints, surface,
                spine, ego_box)

    def reset(self, seed=None, options=None):
        # bring the window back if it was closed (e.g. Esc) - a hosted env is
        # reused across runs, so the window must not stay dead
        self.window.reopen()
        obs, info = super().reset(seed=seed, options=options)
        bev, outlines, centerline, centerline_dist, on_road, waypoints, \
            attack_angle, turn_ahead, surface, spine, ego_box, view3d = \
            self._extras(obs)
        self.window.update(obs, bev=bev, outlines=outlines,
                           centerline=centerline, centerline_dist=centerline_dist,
                           on_road=on_road, waypoints=waypoints,
                           attack_angle=attack_angle, turn_ahead=turn_ahead,
                           beams=self._beams(obs), surface=surface,
                           spine=spine, ego_box=ego_box, crop=self.crop,
                           view3d=view3d)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        bev, outlines, centerline, centerline_dist, on_road, waypoints, \
            attack_angle, turn_ahead, surface, spine, ego_box, view3d = \
            self._extras(obs)
        # in human and AI mode the env sends no control at all: the action
        # handed to step() is a placeholder, and what the car actually received
        # is read back off the electrics sensor, so the pedal bars show that
        applied = info.get("applied_action")
        self.window.update(obs, action=(applied if applied is not None
                                        else action), reward=reward,
                           bev=bev, outlines=outlines,
                           centerline=centerline, centerline_dist=centerline_dist,
                           on_road=on_road, waypoints=waypoints,
                           attack_angle=attack_angle, turn_ahead=turn_ahead,
                           beams=self._beams(obs),
                           pedals=info.get("applied_pedals"),
                           ideal_speed=(info.get("reward_components") or {}).get(
                               "ideal_speed_kph"),
                           surface=surface, crop=self.crop,
                           spine=spine, ego_box=ego_box, view3d=view3d)
        return obs, reward, terminated, truncated, info

    def close(self):
        self.window.close()
        super().close()
