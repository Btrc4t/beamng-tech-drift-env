"""Fast tests for the live debug window (no game, no display required).

The render path is exercised directly (frame shape + content), and the
agent-loop contract is checked: ``enqueue_latest`` never blocks and drops the
oldest frame, ``update`` stays cheap even when the display thread is gone,
and ``close`` always joins the thread.
"""
import queue
import threading
import time

import gymnasium as gym
import numpy as np
import pytest

from beamng_tech_env.core.constants import (
    ALLOWED_GEARS,
    BEV_HALF,
    BEV_N,
    LIDAR_MAX_DIST,
    STEERING_AXES,
    gear_to_action,
)
from beamng_tech_env.debug import (
    _CENTERLINE_COLOR,
    _ROUTE_SURFACE_ALPHA,
    _ROUTE_SURFACE_COLOR,
    _SPINE_ALPHA,
    _SPINE_COLOR,
    _TRACE_SPECS,
    PANEL_MIN_W,
    TRACE_LEN,
    DebugWindow,
    DebugWindowWrapper,
    _crop_regions,
    _env_bev_crop,
    _env_wants_3d,
    _full_bev,
    _payload_from,
    _render_frame,
    _shade_crop,
    enqueue_latest,
    make_layout,
    make_traces,
)

cv2 = pytest.importorskip("cv2")


def _steering_axes(left, right):
    """The two steering axes (left, right) of an action."""
    return np.array([left, right], dtype=np.float32)


def _payload(bev=None, **overrides):
    p = {
        "bev": bev,
        "speed": 30.0,
        "angle": 20.0,
        "rpm": 0.4,
        "gear": 2.0 / 7.0,
        "shifting": 0.0,
        "ffb": 0.1,
        "steering": 0.3,
        "reward": 0.5,
        "on_road": None,
        "action": np.concatenate([_steering_axes(0.7, 0.0), [0.0, 0.0],
                                  gear_to_action(1, 0.5)]).astype(np.float32),
    }
    p.update(overrides)
    return p


def _obs(bev=None):
    return {
        "rpm": np.array([0.4], np.float32),
        "imu_acc": np.zeros(3, np.float32),
        "imu_angvel": np.zeros(3, np.float32),
        "drift_angle": np.array([20.0 / 180.0], np.float32),
        "airspeed": np.array([30.0 / 300.0], np.float32),
        "is_shifting": np.array([0.0], np.float32),
        "gear": np.array([2.0 / 7.0], np.float32),
        "ffb": np.array([0.1], np.float32),
        "steering": np.array([0.3], np.float32),
        "bev": bev,
    }


def test_enqueue_latest_drop_oldest():
    q = queue.Queue(maxsize=1)
    q.put_nowait("old")
    enqueue_latest(q, "new")
    assert q.get_nowait() == "new"
    with pytest.raises(queue.Empty):
        q.get_nowait()


def test_render_frame_shape():
    L = make_layout(960)
    rng = np.random.default_rng(0)
    bev = rng.integers(0, 255, (1, BEV_N, BEV_N), dtype=np.uint8)
    frame = _render_frame(cv2, _payload(bev=bev), make_traces(), L)
    assert frame.shape == (L.height, L.width, 3)
    assert frame.dtype == np.uint8


def test_render_frame_smaller_width():
    L = make_layout(640)
    bev = np.full((BEV_N, BEV_N), 128, np.uint8)
    frame = _render_frame(cv2, _payload(bev=bev), make_traces(), L)
    assert frame.shape == (L.height, L.width, 3)


def test_make_layout_panels_do_not_overlap():
    for width in (640, 960, 1440):
        L = make_layout(width)
        assert L.height == width * 9 // 16  # 16:9
        assert 0 < L.bev_px <= L.height     # square BEV, at most full height
        assert L.panel_x0 >= L.bev_px
        assert L.panel_x1 > L.panel_x0
        assert L.panel_x1 <= L.width
        # the panel is wide enough for the text list + the action widgets
        assert L.panel_x1 - L.panel_x0 >= PANEL_MIN_W


def test_render_frame_without_bev():
    L = make_layout(960)
    frame = _render_frame(cv2, _payload(bev=None), make_traces(), L)
    assert frame.shape == (L.height, L.width, 3)


def test_render_frame_no_action():
    L = make_layout(960)
    bev = np.full((BEV_N, BEV_N), 128, np.uint8)
    frame = _render_frame(cv2, _payload(bev=bev, action=None), make_traces(), L)
    assert frame.shape == (L.height, L.width, 3)


def test_render_frame_on_road():
    # the on-road flag renders in the telemetry panel (yes / no / ---)
    L = make_layout(960)
    bev = np.full((BEV_N, BEV_N), 128, np.uint8)
    for on_road in (True, False, None):
        frame = _render_frame(cv2, _payload(bev=bev, on_road=on_road),
                              make_traces(), L)
        assert frame.shape == (L.height, L.width, 3)


def _trace_band(L, index):
    """The (y0, y1) of the index-th trace panel (mirrors _draw_panel)."""
    s = L.s

    def px(v):
        return max(1, int(round(v * s)))

    trace_top, trace_bottom = px(328), L.height - px(16)
    gap = px(8)
    trace_h = (trace_bottom - trace_top - 2 * gap) // 3
    y0 = trace_top + index * (trace_h + gap)
    return y0, y0 + trace_h


def _trace_xspan(frame, L, index, color, tol=60):
    """The (xmin, xmax) of the trace (its color) in one trace panel."""
    y0, y1 = _trace_band(L, index)
    seg = frame[y0:y1, L.panel_x0:L.panel_x1].astype(int)
    mask = (np.abs(seg - np.array(color)).max(axis=2) <= tol)
    xs = np.flatnonzero(mask.any(axis=0))
    assert len(xs), "trace not found in the panel"
    return L.panel_x0 + xs.min(), L.panel_x0 + xs.max()


def test_trace_slides_at_fixed_scale():
    """The trace scrolls at a fixed scale (the newest sample at the right
    edge, the older ones sliding out the left), not rescaled to fit the
    panel: shorter than a full window it occupies only the right part of
    the panel, and at a full window it spans the panel exactly once."""
    L = make_layout(960)
    x0, x1 = L.panel_x0, L.panel_x1
    step = (x1 - x0) / (TRACE_LEN - 1)
    traces = make_traces()
    # 50 samples + the one the render appends = 51: the trace must end at
    # the right edge and start 50 fixed steps left of it, NOT at x0
    for label, *_ in _TRACE_SPECS:
        traces[label].extend([0.5] * 50)
    frame = _render_frame(cv2, _payload(bev=None), traces, L)
    xmin, xmax = _trace_xspan(frame, L, 0, (0, 0, 255))
    assert xmax >= x1 - 3
    assert xmin >= x1 - 50 * step - 3
    assert xmin > x0 + (x1 - x0) // 2  # not stretched across the panel
    # a full window (200 samples + the render's) spans the panel exactly
    for label, *_ in _TRACE_SPECS:
        traces[label].extend([0.5] * (TRACE_LEN - 50))
    frame = _render_frame(cv2, _payload(bev=None), traces, L)
    xmin, xmax = _trace_xspan(frame, L, 0, (0, 0, 255))
    assert xmax >= x1 - 3
    assert xmin <= x0 + 3


def test_payload_from_on_road():
    # the on-road flag passes through the payload as a plain bool (or None)
    p = _payload_from(_obs(bev=None), None, 0.0, None, on_road=True)
    assert p["on_road"] is True
    p = _payload_from(_obs(bev=None), None, 0.0, None, on_road=False)
    assert p["on_road"] is False
    p = _payload_from(_obs(bev=None), None, 0.0, None)
    assert p["on_road"] is None


def test_payload_from_route_extras():
    # the attack angle and the turn of the stretch of route ahead of the car
    # pass through the payload as floats (or None)
    p = _payload_from(_obs(bev=None), None, 0.0, None,
                      attack_angle=12.5, turn_ahead=28.6)
    assert p["attack_angle"] == 12.5
    assert p["turn_ahead"] == 28.6
    p = _payload_from(_obs(bev=None), None, 0.0, None,
                      attack_angle=float("nan"), turn_ahead=float("nan"))
    assert p["attack_angle"] is None
    assert p["turn_ahead"] is None
    p = _payload_from(_obs(bev=None), None, 0.0, None)
    assert p["attack_angle"] is None
    assert p["turn_ahead"] is None


def test_render_frame_route_extras():
    # the attack angle and the turn ahead render in the telemetry panel (values
    # and --- placeholders)
    L = make_layout(960)
    bev = np.full((BEV_N, BEV_N), 128, np.uint8)
    for attack, turn in ((12.5, 28.6), (float("nan"), float("nan")),
                         (None, None)):
        frame = _render_frame(cv2,
                              _payload(bev=bev, attack_angle=attack,
                                       turn_ahead=turn),
                              make_traces(), L)
        assert frame.shape == (L.height, L.width, 3)


def test_full_bev_pads_a_half_image():
    # a policy that reads only the BEV's forward half (--half-bev) still gets the
    # whole bird's-eye view in the window: the rows behind the car are padded
    # empty rather than the image being stretched
    half = np.full((1, BEV_N // 2, BEV_N), 128, np.uint8)
    full = _full_bev(half)
    assert full.shape == (1, BEV_N, BEV_N)
    assert np.all(full[0, :BEV_N // 2] == 128)
    assert np.all(full[0, BEV_N // 2:] == 0)
    assert _full_bev(None) is None
    assert _full_bev(np.zeros((BEV_N, BEV_N), np.uint8)).shape == (BEV_N, BEV_N)
    assert _full_bev(np.zeros((4, 1, BEV_N // 2, BEV_N))).shape == (4, 1, BEV_N, BEV_N)


def test_render_frame_survives_a_half_bev():
    """The display thread used to die on a half-BEV observation: the beam rays are
    derived from a BEV_N grid, so a (1, BEV_N // 2, BEV_N) image raised and the
    window closed. The payload image is padded out, and a grid the rays cannot be
    derived from draws the image without the overlay instead of failing the frame.
    """
    L = make_layout(960)
    half = np.full((1, BEV_N // 2, BEV_N), 128, np.uint8)
    payload = _payload_from(_obs(bev=half), None, 0.0, None)
    assert payload["bev"].shape == (1, BEV_N, BEV_N)
    assert payload["bev"][0, BEV_N // 2:].sum() == 0
    frame = _render_frame(cv2, payload, make_traces(), L)
    assert frame.shape == (L.height, L.width, 3)
    # a payload built without the padding still renders: the rays are the only
    # part that needs the full grid, so they are dropped rather than raising
    frame = _render_frame(cv2, _payload(bev=half), make_traces(), L)
    assert frame.shape == (L.height, L.width, 3)


def test_crop_regions_name_the_cells_a_cut_drops():
    assert _crop_regions(None) == []
    assert _crop_regions("full") == []
    assert _crop_regions("half") == [(BEV_HALF, BEV_N, 0, BEV_N)]
    assert _crop_regions("quarter") == [(BEV_HALF, BEV_N, 0, BEV_N),
                                        (0, BEV_HALF, 0, BEV_N // 4),
                                        (0, BEV_HALF, BEV_N - BEV_N // 4, BEV_N)]


def test_shading_a_cut_bev_washes_the_dropped_cells_red():
    L = make_layout(960)
    scale = L.bev_px / BEV_N
    img = np.zeros((L.bev_px, L.bev_px, 3), np.uint8)
    _shade_crop(cv2, img, "quarter", L, scale)

    def pixel(row, col):
        return tuple(img[int((row + 0.5) * scale), int((col + 0.5) * scale)])

    # the top-centre quarter the policy keeps is left alone
    assert pixel(4, 32) == (0, 0, 0)
    # the rows behind the car and the columns to the sides are washed red (BGR)
    for row, col in ((56, 32), (16, 4), (16, 60)):
        red = pixel(row, col)
        assert red[2] > 0 and red[2] > red[0], (row, col, red)
    # an uncut grid is left as it is
    plain = np.zeros((L.bev_px, L.bev_px, 3), np.uint8)
    _shade_crop(cv2, plain, "full", L, scale)
    assert np.all(plain == 0)


def test_render_frame_marks_a_cut_bev_without_cropping_the_panel():
    """--half-bev and --quarter-bev shrink what the policy reads, not what the
    window draws: the dropped cells are shaded on top of the whole grid, so the
    part of the bird's eye view the policy is blind to stays visible.
    """
    L = make_layout(960)
    scale = L.bev_px / BEV_N
    grid = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    plain = _render_frame(cv2, _payload_from(_obs(bev=grid), None, 0.0, None),
                          make_traces(), L)
    marked = _render_frame(cv2,
                           _payload_from(_obs(bev=grid), None, 0.0, None, crop="quarter"),
                           make_traces(), L)
    half = _render_frame(cv2,
                         _payload_from(_obs(bev=grid), None, 0.0, None, crop="half"),
                         make_traces(), L)

    # the window keeps drawing the whole grid, never a shrunk copy of it
    assert marked.shape == plain.shape == half.shape

    def px(frame, row, col):
        return tuple(frame[int((row + 0.5) * scale), int((col + 0.5) * scale)])

    # the quarter in front of the car is the part the policy keeps, so it is drawn
    # exactly as an uncut run draws it
    for row, col in ((4, 32), (28, 20), (8, 44)):
        assert px(marked, row, col) == px(plain, row, col), (row, col)
    # the cells a quarter cut drops are shaded, and a half cut drops only the back
    for row, col in ((56, 32), (16, 4), (16, 60)):
        assert px(marked, row, col) != px(plain, row, col), (row, col)
    assert px(half, 16, 4) == px(plain, 16, 4)
    assert px(half, 56, 32) != px(plain, 56, 32)


def test_the_debug_window_reads_the_cut_off_the_env_chain():
    from beamng_tech_env.wrappers import HalfBEVWrapper, QuarterBEVWrapper

    class _Plain(gym.Env):
        observation_space = gym.spaces.Dict({
            "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8)})
        action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        def reset(self, seed=None, options=None):
            return {"bev": np.zeros((1, BEV_N, BEV_N), np.uint8)}, {}

        def step(self, action):
            return self.reset()

    assert _env_bev_crop(_Plain()) == "full"
    assert _env_bev_crop(HalfBEVWrapper(_Plain())) == "half"
    assert _env_bev_crop(QuarterBEVWrapper(_Plain())) == "quarter"
    # the cut is found however deep it sits in the chain
    assert _env_bev_crop(HalfBEVWrapper(QuarterBEVWrapper(_Plain()))) == "half"


def test_update_never_blocks():
    win = DebugWindow()
    try:
        obs = _obs(bev=np.full((1, BEV_N, BEV_N), 128, np.uint8))
        action = np.zeros(STEERING_AXES + 2 + len(ALLOWED_GEARS), np.float32)
        t0 = time.perf_counter()
        for _ in range(200):
            win.update(obs, action=action, reward=0.1)
        dt = time.perf_counter() - t0
        # 200 snapshots + non-blocking puts: well under a second (typically ms)
        assert dt < 1.0
    finally:
        win.close()


def test_close_joins_thread():
    win = DebugWindow()
    win.close()
    assert win._thread.is_alive() is False
    win.close()  # idempotent


def test_render_frame_in_new_thread():
    """The render runs on the display thread, a thread of its own."""
    L = make_layout(960)
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    out = []

    def work():
        try:
            out.append(_render_frame(cv2, _payload(bev=bev),
                                     make_traces(), L).shape)
        except Exception as err:
            out.append(err)

    t = threading.Thread(target=work)
    t.start()
    t.join(timeout=30)
    assert isinstance(out[0], tuple)


class _FakeEnv(gym.Env):
    """A minimal env with the env's Dict observation (no game)."""

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.n = 0
        self.observation_space = gym.spaces.Dict({
            "rpm": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "imu_acc": gym.spaces.Box(-1.0, 1.0, (3,), np.float32),
            "imu_angvel": gym.spaces.Box(-1.0, 1.0, (3,), np.float32),
            "drift_angle": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
            "airspeed": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "is_shifting": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "gear": gym.spaces.Box(0.0, 1.0, (1,), np.float32),
            "ffb": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
            "steering": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
            "bev": gym.spaces.Box(0, 255, (1, BEV_N, BEV_N), np.uint8),
        })
        self.action_space = gym.spaces.Box(
            0.0, 1.0, (STEERING_AXES + 2 + len(ALLOWED_GEARS),), np.float32)

    def _obs(self):
        return _obs(bev=np.full((1, BEV_N, BEV_N), 128, np.uint8))

    def reset(self, seed=None, options=None):
        self.n = 0
        return self._obs(), {}

    def step(self, action):
        self.n += 1
        return self._obs(), 0.1, False, False, {}

    def close(self):
        pass


def test_wrapper_step_and_close():
    env = DebugWindowWrapper(_FakeEnv())
    try:
        obs, info = env.reset()
        obs, r, term, trunc, info = env.step(
            np.zeros(env.action_space.shape, np.float32))
        assert obs["bev"].shape == (1, BEV_N, BEV_N)
        assert r == 0.1
    finally:
        env.close()


def test_render_frame_paints_the_route_surface():
    """The road the route runs on is filled translucently on the BEV panel, so
    the surface the on-road test uses is visible while debugging."""
    L = make_layout(960)
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    surface = np.zeros((BEV_N, BEV_N), np.uint8)
    surface[20:40, 20:40] = 1
    frame = _render_frame(cv2, _payload(bev=bev, road_surface=surface),
                          make_traces(), L)
    scale = L.bev_px / BEV_N
    inside = frame[int(30 * scale), int(30 * scale)].astype(int)
    outside = frame[int(5 * scale), int(5 * scale)].astype(int)
    color = np.array(_ROUTE_SURFACE_COLOR, int)
    blended = (1.0 - _ROUTE_SURFACE_ALPHA) * 128 + _ROUTE_SURFACE_ALPHA * color
    assert np.abs(inside - blended).max() <= 2
    np.testing.assert_array_equal(outside, np.full(3, 128))
    # with no surface the panel is the plain BEV
    plain = _render_frame(cv2, _payload(bev=bev), make_traces(), L)
    np.testing.assert_array_equal(plain[int(30 * scale), int(30 * scale)],
                                  np.full(3, 128))


def test_render_frame_paints_the_spine_and_the_egobox():
    """The vector road and the car's bounding box are drawn on the BEV panel: the
    spine as a translucent fill plus its quad outlines, the car as a wire frame
    whose top face is folded into the vertical axis."""
    L = make_layout(960)
    scale = L.bev_px / BEV_N
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    spine = {"quads": np.array([[[10.0, 20.0], [10.0, 26.0], [30.0, 26.0],
                                 [30.0, 20.0]]]),
             "nodes": np.array([[10.0, 20.0], [30.0, 20.0]]),
             "cells": np.zeros((BEV_N, BEV_N), np.uint8),
             "segments": 1}
    spine["cells"][10:30, 20:26] = 1
    box = np.array([[2.0, 1.0, 0.0], [2.0, 1.0, 2.0], [2.0, -1.0, 2.0],
                    [2.0, -1.0, 0.0], [-2.0, 1.0, 0.0], [-2.0, 1.0, 2.0],
                    [-2.0, -1.0, 2.0], [-2.0, -1.0, 0.0]])
    frame = _render_frame(cv2, _payload(bev=bev, spine=spine, ego_box=box),
                          make_traces(), L)
    color = np.array(_SPINE_COLOR, int)
    inside = frame[int(20 * scale), int(23 * scale)].astype(int)
    blended = (1.0 - _SPINE_ALPHA) * 128 + _SPINE_ALPHA * color
    assert np.abs(inside - blended).max() <= 2
    # the car sits at the grid centre; the box's top face reaches up the panel
    px_per_m = L.bev_px / (2.0 * LIDAR_MAX_DIST)
    top_y = int((LIDAR_MAX_DIST - 2.0) * px_per_m)
    row = frame[top_y, int((LIDAR_MAX_DIST - 1.0) * px_per_m)].astype(int)
    assert not np.array_equal(row, np.full(3, 128))
    # without them the panel is the plain BEV
    plain = _render_frame(cv2, _payload(bev=bev), make_traces(), L)
    np.testing.assert_array_equal(plain[int(20 * scale), int(23 * scale)],
                                  np.full(3, 128))


def test_render_frame_road_outlines():
    L = make_layout(960)
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    # a horizontal outline at grid row 20, spanning cols 10..50
    row, c0, c1 = 20.0, 10.0, 50.0
    poly = np.stack([np.full(5, row), np.linspace(c0, c1, 5)], axis=1)
    # an active outline (the surface the car is closest to) and a dim one
    # (another surface), the dim one at row 30
    dim_poly = np.stack([np.full(5, 30.0), np.linspace(c0, c1, 5)], axis=1)
    outlines = [(poly, True), (dim_poly, False)]
    frame = _render_frame(cv2, _payload(bev=bev, road_outlines=outlines),
                          make_traces(), L)
    scale = L.bev_px / BEV_N
    y = int(row * scale)
    x0, x1 = int(c0 * scale), int(c1 * scale)
    target = np.array((255, 255, 0))
    # the active outline is drawn bright (a +/-2 px band, antialiasing tol)
    band = frame[max(0, y - 2):y + 3, x0:x1 + 1]
    close = np.abs(band.astype(int) - target).max(axis=2) <= 60
    assert close.sum() > (x1 - x0) // 2
    # the other surface's outline is drawn in the dim color
    yd = int(30.0 * scale)
    dim_target = np.array((120, 120, 0))
    dim_band = frame[max(0, yd - 2):yd + 3, x0:x1 + 1]
    dim_close = np.abs(dim_band.astype(int) - dim_target).max(axis=2) <= 60
    assert dim_close.sum() > (x1 - x0) // 2
    # and nothing is drawn outside the BEV panel
    assert not (np.abs(frame[:, L.panel_x0:].astype(int) - target)
                .max(axis=2) <= 60).any()


def test_centerline_stays_inside_the_bev_panel():
    """A road whose centerline runs past the LiDAR range is clipped to the BEV
    panel: it must not be stroked across the telemetry panel next to it."""
    L = make_layout(960)
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    # a horizontal line at grid row 32 that runs far off the right of the grid
    poly = np.array([[32.0, 8.0], [32.0, 400.0]])
    frame = _render_frame(cv2, _payload(bev=bev, centerline=poly),
                          make_traces(), L)
    target = np.array(_CENTERLINE_COLOR)
    # the strip between the two panels is empty background: an unclipped
    # centerline would be stroked straight through it into the telemetry panel
    gap = frame[:, L.bev_px:L.panel_x0]
    assert not (np.abs(gap.astype(int) - target).max(axis=2) <= 60).any()
    # inside the panel the line is still there
    scale = L.bev_px / BEV_N
    band = frame[int(32 * scale) - 2:int(32 * scale) + 3,
                 int(8 * scale):L.bev_px]
    assert (np.abs(band.astype(int) - target).max(axis=2) <= 60).sum() > 20


def test_wrapper_shows_the_applied_action():
    """In AI/human mode the env sends no control, so the action handed to
    step() is a placeholder: the window's pedal bars show what the car actually
    received, read back from the game."""
    applied = np.concatenate([_steering_axes(0.0, 0.25), [0.4, 0.0],
                              gear_to_action(2, 0.05)]).astype(np.float32)
    pedals = np.array([0.05, 0.4, 0.0], np.float32)

    class _AiEnv(_FakeEnv):
        def step(self, action):
            return self._obs(), 0.1, False, False, {
                "applied_action": applied,
                "applied_pedals": pedals,
            }

    env = DebugWindowWrapper(_AiEnv())
    seen = []
    try:
        env.window.update = lambda *args, **kwargs: seen.append(kwargs)
        env.reset()
        env.step(np.zeros(env.action_space.shape, np.float32))
        assert seen[-1]["action"] is applied
        assert seen[-1]["pedals"] is pedals
    finally:
        env.close()


def test_wrapper_falls_back_to_the_commanded_action():
    """An env that reports no read-back (a policy driving the car) keeps the
    action it was sent."""
    env = DebugWindowWrapper(_FakeEnv())
    seen = []
    try:
        env.window.update = lambda *args, **kwargs: seen.append(kwargs)
        env.reset()
        action = np.ones(env.action_space.shape, np.float32)
        env.step(action)
        assert seen[-1]["action"] is action
        assert seen[-1]["pedals"] is None
    finally:
        env.close()


def test_pedal_bars_use_the_read_back_pedals():
    """The throttle bar fills with the throttle the car really got, including one
    below GEAR_ENGAGE, which the action's gear channel reads as none."""
    L = make_layout(960)
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    idle = np.zeros(STEERING_AXES + 2 + len(ALLOWED_GEARS), np.float32)
    idle[STEERING_AXES + 2] = 0.05
    thr_color = np.array((0, 165, 255))

    def throttle_bar(frame):
        return int((frame == thr_color).all(axis=2).sum())

    decoded = _render_frame(cv2, _payload(bev=bev, action=idle),
                            make_traces(), L)
    with_pedals = _payload(bev=bev, action=idle, pedals=[0.05, 0.0, 0.0])
    read_back = _render_frame(cv2, with_pedals, make_traces(), L)
    assert throttle_bar(decoded) == 0
    assert throttle_bar(read_back) > 20


def test_payload_from_outlines():
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    # (outline, active) tuples; a bare outline array is treated as active
    outlines = [(np.array([[10.0, 20.0], [30.0, 40.0]]), True),
                (np.array([[0.0, 0.0], [1.0, 1.0]]), False)]
    p = _payload_from(_obs(bev=bev), None, 0.5, bev, outlines)
    assert len(p["road_outlines"]) == 2
    np.testing.assert_allclose(p["road_outlines"][0][0], outlines[0][0])
    assert p["road_outlines"][0][1] is True
    assert p["road_outlines"][1][1] is False
    p2 = _payload_from(_obs(bev=bev), None, 0.5, bev,
                       [np.array([[10.0, 20.0], [30.0, 40.0]])])
    assert p2["road_outlines"][0][1] is True
    # no outlines -> None
    assert _payload_from(_obs(bev=bev), None, 0.5, bev)["road_outlines"] is None
    # the road the route runs on rides in the payload as an occupancy mask
    surface = np.zeros((BEV_N, BEV_N), np.uint8)
    surface[10:20, 10:20] = 1
    p3 = _payload_from(_obs(bev=bev), None, 0.5, bev, surface=surface)
    assert p3["road_surface"].shape == (BEV_N, BEV_N)
    assert p3["road_surface"].sum() == 100
    assert _payload_from(_obs(bev=bev), None, 0.5, bev)["road_surface"] is None


def test_wrapper_extras_use_rig():
    class _Rig:
        _last_bev = np.full((1, BEV_N, BEV_N), 100, np.uint8)

        def road_surface_outlines(self):
            return [(np.array([[10.0, 20.0], [30.0, 40.0]]), True)]

        def road_centerline(self):
            return np.array([[10.0, 20.0], [30.0, 40.0]]), 1.5

        def route_waypoints(self):
            return {"points": np.array([[10.0, 20.0], [30.0, 40.0]]),
                    "state": np.array([0, 1], np.int8)}

        def route_attack_angle(self):
            return 12.5

        def on_road(self):
            return True

        def route_surface_cells(self):
            mask = np.zeros((BEV_N, BEV_N), np.uint8)
            mask[10:30, 10:30] = 1
            return mask

        def route_turn_ahead(self, span=None, s=None):
            return 28.6

        def road_spine_overlay(self):
            return {"quads": np.array([[[10.0, 20.0], [10.0, 26.0],
                                        [30.0, 26.0], [30.0, 20.0]]]),
                    "nodes": np.array([[10.0, 20.0], [30.0, 20.0]]),
                    "cells": np.zeros((BEV_N, BEV_N), np.uint8),
                    "segments": 1}

        def ego_box_overlay(self):
            return np.array([[3.0, 1.0, 0.0], [3.0, 1.0, 1.5], [3.0, -1.0, 1.5],
                            [3.0, -1.0, 0.0], [-3.0, 1.0, 0.0],
                            [-3.0, 1.0, 1.5], [-3.0, -1.0, 1.5],
                            [-3.0, -1.0, 0.0]])

        def road_spine_view(self):
            return {"edges": np.array([[[0.0, 4.0, 0.0], [0.0, -4.0, 0.0]],
                                        [[20.0, 4.0, 0.0], [20.0, -4.0, 0.0]]]),
                    "edges_back": np.array([[[-10.0, 4.0, 0.0], [-10.0, -4.0, 0.0]]]),
                    "ego": np.array([[2.3, 0.95, 0.0], [2.3, 0.95, 1.38],
                                     [2.3, -0.95, 1.38], [2.3, -0.95, 0.0],
                                     [-2.3, 0.95, 0.0], [-2.3, 0.95, 1.38],
                                     [-2.3, -0.95, 1.38], [-2.3, -0.95, 0.0]]),
                    "segments": 2}

    env = _FakeEnv()
    env.rig = _Rig()
    wrapped = DebugWindowWrapper(env)
    try:
        # an obs without a BEV: the BEV, outlines, centerline and on-road
        # flag come from the rig
        obs = {k: v for k, v in env._obs().items() if k != "bev"}
        bev, outlines, centerline, cl_dist, on_road, waypoints, atk, \
            turn_ahead, surface, spine, ego_box, view3d = wrapped._extras(obs)
        assert bev is env.rig._last_bev
        assert outlines is not None and len(outlines) == 1
        assert outlines[0][1] is True
        assert centerline is not None and centerline.shape == (2, 2)
        assert cl_dist == 1.5
        assert on_road is True
        assert waypoints is not None
        assert waypoints["points"].shape == (2, 2)
        assert waypoints["state"].shape == (2,)
        assert atk == 12.5
        assert turn_ahead == 28.6
        assert surface is not None and surface.sum() == 400
        assert spine is not None and spine["quads"].shape == (1, 4, 2)
        assert ego_box is not None and ego_box.shape == (8, 3)
        # the window is not in 3D mode, so the road view is not asked for
        assert view3d is None
        # an obs that carries the BEV: the BEV from the obs, the rest from the rig
        bev2, outlines2, centerline2, cl_dist2, on_road2, waypoints2, atk2, \
            turn_ahead2, surface2, spine2, ego_box2, _ = wrapped._extras(env._obs())
        assert bev2 is not None
        assert len(outlines2) == len(outlines)
        np.testing.assert_allclose(outlines2[0][0], outlines[0][0])
        assert outlines2[0][1] == outlines[0][1]
        np.testing.assert_allclose(centerline2, centerline)
        assert cl_dist2 == cl_dist
        assert on_road2 is True
        np.testing.assert_allclose(waypoints2["points"],
                                   waypoints["points"])
        np.testing.assert_array_equal(waypoints2["state"],
                                      waypoints["state"])
        assert atk2 == atk
        assert turn_ahead2 == turn_ahead
        assert spine2 is not None and spine2["segments"] == spine["segments"]
        np.testing.assert_allclose(spine2["quads"], spine["quads"])
        np.testing.assert_array_equal(spine2["cells"], spine["cells"])
        assert ego_box2 is not None and ego_box2.shape == (8, 3)
        np.testing.assert_allclose(ego_box2, ego_box)
    finally:
        wrapped.close()


def test_render_frame_paints_the_3d_road_view_where_the_bev_was():
    """With a 3D road payload, the left panel is the perspective view of the
    ribbon and the car's box, not the top-down grid."""
    from beamng_tech_env.core.render3d import _SKY
    L = make_layout(960)
    edges = np.array([[[x, 4.0, 0.0], [x, -4.0, 0.0]]
                      for x in range(-20, 30, 10)])
    view = {"edges": edges,
            "ego": np.array([[2.3, 0.95, 0.0], [2.3, 0.95, 1.38],
                             [2.3, -0.95, 1.38], [2.3, -0.95, 0.0],
                             [-2.3, 0.95, 0.0], [-2.3, 0.95, 1.38],
                             [-2.3, -0.95, 1.38], [-2.3, -0.95, 0.0]]),
            "segments": len(edges) - 1}
    bev = np.full((1, BEV_N, BEV_N), 128, np.uint8)
    frame = _render_frame(cv2, _payload(bev=bev, view3d=view), make_traces(), L)
    sky = np.array(_SKY, np.uint8)
    # the road is painted low in the panel, the sky above the horizon is empty
    assert not np.array_equal(frame[L.bev_px - 10, L.bev_px // 2], sky)
    assert np.array_equal(frame[8, L.bev_px // 2], sky)
    # the grid the BEV would have drawn is gone from that panel
    assert (frame[:L.bev_px, :L.bev_px] != sky).sum(axis=2).max() > 0
    # and the payload keeps the shapes the renderer needs
    payload = _payload_from(_obs(bev=bev), None, 0.0, bev, view3d=view)
    assert payload["view3d"]["points"].shape == (len(edges), 2, 3)
    assert payload["view3d"]["ego"].shape == (8, 3)
    assert payload["view3d"]["segments"] == len(edges) - 1
    assert _payload_from(_obs(bev=bev), None, 0.0, bev)["view3d"] is None


def test_the_3d_view_draws_the_beam_reads():
    """In 3D mode the rays the model is handed are drawn over the road, with their
    bearings starting at the direction the car is travelling rather than its nose."""
    from beamng_tech_env.core.constants import BEAM_ANGLES, N_BEAMS
    from beamng_tech_env.core.world import RoadSpine, road_sides
    from beamng_tech_env.debug import _beam_dists, _beam_rays
    from beamng_tech_env.wrappers import road_channels

    L = make_layout(960)
    spine = RoadSpine([[x, 0.0, 0.0] for x in range(-15, 61, 5)], [4.0] * 16)
    front, back = road_sides(spine, 15.0, np.zeros(3), np.eye(3))
    channels = road_channels({"edges": front, "edges_back": back})
    ego = np.array([[2.3, 0.95, 0.0], [2.3, 0.95, 1.38], [2.3, -0.95, 1.38],
                    [2.3, -0.95, 0.0], [-2.3, 0.95, 0.0], [-2.3, 0.95, 1.38],
                    [-2.3, -0.95, 1.38], [-2.3, -0.95, 0.0]])
    travel = np.array([0.0, 1.0, 0.0])  # the car is sliding sideways
    view = {"edges": front, "edges_back": back, "ego": ego, "travel": travel,
            "segments": front.shape[0] - 1 + back.shape[0]}
    payload = _payload_from(channels, None, 0.0, None, view3d=view)
    assert payload["road_front"].shape == channels["road_front"].shape
    assert payload["road_back"].shape == channels["road_back"].shape
    dists = _beam_dists(payload, show_beams=True)
    assert dists.shape == (N_BEAMS,)
    # the beam down the travel direction leaves the road at its 4 m margin
    ahead = int(np.argmin(np.abs(BEAM_ANGLES)))
    assert dists[ahead] == pytest.approx(4.0)
    rays = _beam_rays(dists, travel)
    assert rays.shape == (N_BEAMS, 2, 3)
    assert np.all(rays[:, 0] == 0.0)
    assert np.allclose(np.linalg.norm(rays[:, 1], axis=1), dists)
    # the rays change the picture; with no road channels there is nothing to draw
    plain = dict(payload, road_front=None, road_back=None)
    assert _beam_dists(plain) is None
    assert not np.array_equal(_render_frame(cv2, payload, make_traces(), L),
                             _render_frame(cv2, plain, make_traces(), L))
    # a run that is not reading beams draws the road alone
    assert _beam_dists(payload, show_beams=False) is None
    assert not np.array_equal(_render_frame(cv2, payload, make_traces(), L, False),
                             _render_frame(cv2, payload, make_traces(), L, True))


def test_a_3d_panel_shows_beams_only_when_something_reads_them():
    """Road geometry is not a beams reading, so the rays stay off unless asked for."""
    from beamng_tech_env.wrappers import BeamsWrapper, Road3DWrapper

    assert DebugWindowWrapper(_FakeEnv()).show_beams is True  # the BEV panel keeps its rays
    assert DebugWindowWrapper(Road3DWrapper(_FakeEnv())).show_beams is False
    assert DebugWindowWrapper(Road3DWrapper(_FakeEnv()), show_beams=True).show_beams is True
    # a student that is handed beams shows them, teacher or not
    assert DebugWindowWrapper(Road3DWrapper(BeamsWrapper(_FakeEnv()))).show_beams is True


def test_the_window_reads_3d_mode_off_the_env_chain():
    from beamng_tech_env.wrappers import Road3DWrapper
    env = _FakeEnv()
    assert _env_wants_3d(env) is False
    assert _env_wants_3d(Road3DWrapper(env)) is True
    assert _env_wants_3d(Road3DWrapper(_FakeEnv())) is True


def test_a_road_geometry_panel_never_falls_back_to_the_bev():
    """An episode with no route still draws the 3D panel.

    The panel is decided by what the env is in, not by whether a road happened to
    be available this frame: a policy that carries the road as geometry is never
    handed a bird's-eye grid, so the window shows the empty 3D view - the car's box
    on open sky - instead of slipping back to the BEV a few timesteps in. It also
    computes none of the top-down rasters, which in this mode would be built and
    thrown away."""
    from beamng_tech_env.core.render3d import _SKY
    from beamng_tech_env.wrappers import Road3DWrapper

    class _NoRoadRig:
        def road_spine_view(self):
            return None

        def road_centerline_dist(self):
            return 2.5

        def route_attack_angle(self):
            return None

        def on_road(self):
            return False

        def route_turn_ahead(self, span=None, s=None):
            return None

        def ego_local_box(self):
            return np.array([[2.3, 0.95, 0.2], [2.3, 0.95, 1.6],
                            [2.3, -0.95, 1.6], [2.3, -0.95, 0.2],
                            [-2.3, 0.95, 0.2], [-2.3, 0.95, 1.6],
                            [-2.3, -0.95, 1.6], [-2.3, -0.95, 0.2]])

        def _bev_rotation_angle(self):
            return 0.0

        def road_centerline(self):
            raise AssertionError("the centerline raster was rasterized in 3D mode")

        def road_surface_outlines(self):
            raise AssertionError("the road outlines were rasterized in 3D mode")

        def route_waypoints(self):
            raise AssertionError("the waypoints were rasterized in 3D mode")

        def route_surface_cells(self):
            raise AssertionError("the road surface was rasterized in 3D mode")

        def road_spine_overlay(self):
            raise AssertionError("the spine overlay was rasterized in 3D mode")

        def ego_box_overlay(self):
            raise AssertionError("the ego box was rasterized in 3D mode")

    env = _FakeEnv()
    env.rig = _NoRoadRig()
    wrapped = DebugWindowWrapper(Road3DWrapper(env))
    try:
        obs, _ = wrapped.reset()
        (bev, outlines, centerline, cl_dist, on_road, waypoints, attack,
         turn, surface, spine, ego_box, view3d) = wrapped._extras(obs)
        assert bev is None
        assert view3d is not None and view3d["segments"] == 0
        assert view3d["ego"] is not None
        assert (outlines, centerline, waypoints, surface, spine, ego_box) == \
            (None, None, None, None, None, None)
        assert cl_dist == 2.5
        assert on_road is False
        L = make_layout(960)
        frame = _render_frame(cv2, _payload_from(obs, None, 0.0, bev,
                                                view3d=view3d),
                             make_traces(), L)
        sky = np.array(_SKY, np.uint8)
        # the panel is the 3D view of an empty world, not the BEV grid
        assert np.array_equal(frame[60, 20], sky)
        # the car's box is still drawn, below the panel's label
        assert (frame[40:L.bev_px, :L.bev_px] != sky).sum() > 0
        # the same frame with a BEV in place of the road view would have been the
        # top-down grid
        grid = np.full((1, BEV_N, BEV_N), 128, np.uint8)
        flat = _render_frame(cv2, _payload_from(obs, None, 0.0, grid),
                            make_traces(), L)
        assert (frame[:L.bev_px, :L.bev_px] != flat[:L.bev_px, :L.bev_px]).sum() > 0
    finally:
        wrapped.close()


def test_the_3d_view_is_rebuilt_from_the_channels_when_there_is_no_rig():
    """The client of a hosted env has no rig of its own: the road the host computed
    rides in the observation, scaled by SPINE_SCALE_M, and the panel is built from
    it rather than showing nothing."""
    from beamng_tech_env.debug import _view_from_observation
    from beamng_tech_env.wrappers import road_channels

    front = np.array([[[0.0, 4.0, 0.0], [0.0, -4.0, 0.0]],
                      [[10.0, 4.0, 0.0], [10.0, -4.0, 0.0]]])
    obs = road_channels({"edges": front, "edges_back": None, "ego": None,
                         "travel": None, "segments": 1})
    view = _view_from_observation(obs, None)
    assert view["edges"].shape == obs["road_front"].shape
    np.testing.assert_allclose(view["edges"][:2], front, atol=1e-6)
    assert not view["edges"][2:].any()
    assert view["edges_back"].shape == obs["road_back"].shape
    assert not view["edges_back"].any()
    assert view["ego"] is None
    assert view["travel"] is None
    # the two filled waypoints are one stretch of road, the empty rows nothing
    assert view["segments"] == 1
    empty = _view_from_observation(road_channels(None), None)
    assert empty["segments"] == 0
