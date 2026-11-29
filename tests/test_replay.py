"""Replay pacing tests: the step pacing keeps the tick grid without rewinding.

``core_replay.jumpTime`` on a running replay stream makes the engine re-sync its
frame buffer, so the reported position snaps past the requested one and back
again. Stepping with it every tick makes the replay flicker back and forth (the
car and camera vibrate). The pacing instead scales the stream's playback speed,
so a step always consumes one dataset tick of replay time. These tests pin that:
no jump is ever issued, and the position never moves backwards.
"""
import time

import pytest

from beamng_tech_env.core.constants import TICK_DT
from beamng_tech_env.core.replay import ReplayController


class StubConnection:
    """A stand-in tcom connection with a speed-scaled playback.

    Only the chunks ``ReplayController`` sends are handled; everything else is
    recorded so the tests can check what the pacing asks the game to do.
    """

    def __init__(self, start=0.0, speed=1.0, state="playback"):
        self._t0 = time.perf_counter()
        self._start = start
        self.speed = speed
        self.state = state
        self.chunks = []

    @property
    def position(self):
        return self._start + self.speed * (time.perf_counter() - self._t0)

    def queue_lua_command(self, chunk, response=True):
        self.chunks.append(chunk)
        if "setSpeed" in chunk:
            self.speed = float(chunk.split("(")[1].rstrip(")"))
            return ""
        if "getState()" in chunk:
            return f"{self.position}|{self.state}|false"
        return ""


def paced_steps(stub, n, processing):
    """Run the pacing n times, spending `processing` seconds per step."""
    replay = ReplayController(stub)
    anchor, advances = 0.0, []
    for _ in range(n):
        playing, pos = replay.pace_to(anchor + TICK_DT)
        assert playing
        advances.append(pos - anchor)
        anchor = pos
        time.sleep(processing)
    return advances, replay


def test_slow_machine_is_paced_by_slowing_the_stream():
    # a step that takes 70 ms of wall time would consume 1.4 ticks at 1x, so
    # the controller has to slow the stream rather than rewind it
    stub = StubConnection()
    advances, replay = paced_steps(stub, 10, processing=0.07)

    assert replay.speed() < 1.0
    settled = advances[2:]
    assert all(abs(a - TICK_DT) < 0.01 for a in settled)
    assert not any("jumpTime" in chunk for chunk in stub.chunks)
    assert all(a >= 0 for a in advances)


def test_fast_machine_keeps_the_replay_grid_by_running_faster():
    # a step that finishes inside a tick needs the stream to run faster than
    # real time; it still never rewinds
    stub = StubConnection()
    advances, replay = paced_steps(stub, 10, processing=0.02)

    assert replay.speed() > 1.0
    settled = advances[2:]
    assert all(abs(a - TICK_DT) < 0.01 for a in settled)
    assert not any("jumpTime" in chunk for chunk in stub.chunks)
    assert all(a >= 0 for a in advances)


def test_pacing_reports_end_of_playback():
    stub = StubConnection(start=3.0, speed=0.0, state="inactive")
    replay = ReplayController(stub)

    playing, pos = replay.pace_to(3.05)

    assert not playing
    assert pos == pytest.approx(3.0)


def test_wait_to_catches_a_short_step_without_rewinding():
    stub = StubConnection(start=0.02, speed=1.0)
    replay = ReplayController(stub)

    playing, pos = replay.wait_to(0.05)

    assert playing
    assert pos >= 0.05
    assert pos < 0.07
    assert not any("jumpTime" in chunk for chunk in stub.chunks)


def test_reset_pacing_restores_real_time():
    stub = StubConnection()
    replay = ReplayController(stub)
    replay.set_speed(0.6)
    assert replay.speed() == 0.6

    replay.reset_pacing()

    assert replay.speed() == 1.0
    assert replay._last_step_start is None
    assert replay._pace_pos is None
