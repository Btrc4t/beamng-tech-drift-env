"""Drive the game's native replay playback (``core_replay``) over tcom.

``ReplayController`` is the reusable "play a .rpl and know when it ends"
building block. A BeamNG replay (``.rpl``) is the recorded simulation state,
so playing it back re-creates and animates the recorded vehicle in the scene -
which is what the replay environment attaches its sensor rig to.

The controller only needs an object exposing ``queue_lua_command`` (a
``beamngpy`` connection), so it can be tested against a stub.
"""
import time

from beamng_tech_env.core.constants import TICK_DT


class ReplayController:
    """Play back ``.rpl`` files and expose the playback state.

    Parameters
    ----------
    beamng:
        A ``beamngpy`` connection (anything with ``queue_lua_command``).
    """

    def __init__(self, beamng):
        self._beamng = beamng
        # the stream playback speed the pacing has settled on (1 = real time)
        self._speed = 1.0
        # the wall-clock start of the previous paced step, used to scale the
        # stream so a step consumes one dataset tick
        self._last_step_start = None
        self._pace_pos = None

    def _lua(self, chunk):
        return self._beamng.queue_lua_command(chunk, response=True)

    def play(self, filename, autoplay=True, timeout=10.0):
        """Play back a recorded replay and confirm it started.

        ``filename`` is the game-relative path of a ``.rpl`` file (e.g.
        ``replays/drift_....rpl``). The game's native replay module
        (``core_replay.loadFile``) takes over the view and runs the replay.
        Returns True once the engine reports it is in playback.
        """
        autoplay_lua = "true" if autoplay else "false"
        self._lua(f'core_replay.loadFile("{filename}", {autoplay_lua})')
        # loadFile is synchronous, but confirm with a short poll in case the
        # engine needs a frame to enter playback
        state = "inactive"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.state()
            if state == "playback":
                return True
            time.sleep(0.2)
        print(f"[replay] play failed for {filename!r}: state={state!r}", flush=True)
        return False

    def stop(self):
        """Stop the current playback (the stream is released, state -> inactive)."""
        self._lua("core_replay.stop()")

    def state(self):
        """The replay state string: 'inactive', 'playback', ...

        ``core_replay.getState()`` reports 'playback' while a replay is running
        and returns to 'inactive' when it finishes (or is stopped), which is
        the signal the replay environment uses to truncate the episode.
        """
        return self._lua("return core_replay.getState()")

    def is_playing(self):
        """True while a replay is in playback."""
        return self.state() == "playback"

    def is_paused(self):
        """True while the playback is paused (the sim time is frozen).

        A paused playback still reports state 'playback', so the environment
        uses this (together with a stalled sim time) to tell a mid-replay pause
        apart from the replay having finished.
        """
        return self._lua("return core_replay.isPaused()")

    def status(self):
        """Return ``(position_seconds, state, paused)`` in one round trip.

        Used by the replay environment's step-tick wait. Reading the three
        values separately costs three tcom round trips (~25 ms each), during
        which the 1x playback position keeps advancing, so the wait overshoots
        the one-tick target. Reading them together costs a single round trip,
        keeping the wait precise. The values are concatenated into one string
        (the tcom response is the ``tostring`` of the chunk's return value, so
        a Lua table would come back as ``"table: 0x..."``) and split here.
        """
        res = self._lua(
            "return core_replay.getPositionSeconds() .. '|' .. "
            "core_replay.getState() .. '|' .. tostring(core_replay.isPaused())"
        )
        pos_s, state, paused_s = res.split("|")
        return float(pos_s), state, paused_s == "true"

    def position_seconds(self):
        """The playback position in seconds."""
        return float(self._lua("return core_replay.getPositionSeconds()"))

    def total_seconds(self):
        """The total length of the current replay in seconds."""
        return float(self._lua("return core_replay.getTotalSeconds()"))

    def pause(self, paused=True):
        """Pause or resume the playback."""
        self._lua(f"core_replay.pause({str(bool(paused)).lower()})")

    def set_speed(self, speed):
        """Set the replay playback speed (1 = real time, < 1 = slow motion)."""
        self._speed = float(speed)
        self._lua(f"core_replay.setSpeed({self._speed})")
        return self._speed

    def speed(self):
        """The playback speed the pacing is currently using."""
        return self._speed

    def reset_pacing(self):
        """Forget the learned rate: call before a new replay starts."""
        self._last_step_start = None
        self._speed = 1.0
        self._pace_pos = None

    def pace_to(self, target, tick=TICK_DT):
        """Start one step without rewinding the playback.

        Returns ``(playing, position_seconds)``: whether the replay is still in
        playback and the position the engine reports at the start of this step.

        The rate is corrected with the stream's *speed*, never with a jump:
        ``core_replay.jumpTime`` on a running stream makes the engine re-sync
        its frame buffer, so the position snaps past the requested one and back
        again on every call. Stepping with it every tick makes the replay
        flicker a few hundred milliseconds back and forth - the car and camera
        vibrate, as if the replay were playing twice a split second apart.

        The speed is set from the wall time of the previous step so the current
        one consumes roughly ``tick`` of replay time. Small undershoots are
        picked up by the next feedback step rather than rewinding the stream.
        """
        now = time.monotonic()
        if self._last_step_start is not None:
            elapsed = now - self._last_step_start
            if elapsed > 1e-4:
                wanted = min(max(tick / elapsed, 0.01), 8.0)
                if abs(wanted - self._speed) > 0.01:
                    self.set_speed(wanted)
        self._last_step_start = now

        pos, state, paused = self.status()
        if state != "playback":
            return False, pos
        if paused:
            self.pause(False)
            pos, state, paused = self.status()
            if state != "playback":
                return False, pos

        self._pace_pos = pos
        return True, pos

    def wait_to(self, target):
        """Wait for a running stream to reach ``target`` without rewinding.

        Returns ``(playing, position_seconds)``. This is the closing half of
        the step pacing: after the step's processing has advanced the stream,
        it tops the position up to the tick target if the speed estimate
        undershot.
        """
        pos, state, paused = self.status()
        if state != "playback":
            return False, pos
        if paused:
            self.pause(False)
            pos, state, paused = self.status()
            if state != "playback":
                return False, pos

        while pos < target:
            time.sleep(min(target - pos, 0.02))
            pos, state, paused = self.status()
            if state != "playback":
                return False, pos

        self._pace_pos = pos
        return True, pos
