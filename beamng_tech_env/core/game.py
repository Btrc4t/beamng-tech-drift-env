"""Owns the BeamNG.tech process/connection and the loaded scenario.

``GameDriver`` is the reusable "talk to the game" building block: it launches
(or connects to) the game, loads a map scenario, applies the global settings a
drift environment needs, and recovers when the game wedges. It knows nothing
about gymnasium, vehicles or sensors - those live in the environment and in
:class:`~beamng_tech_env.core.rig.VehicleRig`.
"""
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

from beamngpy import BeamNGpy, Scenario
from beamngpy.logging import BNGDisconnectedError, BNGError, BNGValueError

from beamng_tech_env.core.constants import (
    CAR_LIVERY,
    CAR_PAINTS,
    FINAL_RECOVERY_WAIT,
    MAX_HANG_RECOVERIES,
    REALTIME_FPS_LIMIT,
    RENDER_FPS,
    TCOM_PORT,
)

_T0 = time.perf_counter()
def _dbg(msg):
    print(f"[{time.perf_counter() - _T0:8.2f}s] {msg}", flush=True)


class BeamNGHomeError(RuntimeError):
    """The game cannot be launched: no BeamNG install folder is configured.

    Distinct from the tcom errors so a missing path fails immediately with a
    usable message instead of burning the hang-recovery retries.
    """


def _tools_files():
    """Candidate locations of the repo's ``env-drift-tools`` file.

    Walking up from this package reaches the repo root (where the file lives);
    the working directory covers someone running from elsewhere.
    """
    here = Path(__file__).resolve()
    return [parent / "env-drift-tools" for parent in (*here.parents, Path.cwd())]


def load_drift_tools():
    """The ``export KEY=VALUE`` pairs from the repo's ``env-drift-tools`` file.

    Machine-specific paths (``BNG_HOME``) live in that file; reading it lets a
    shell that never sourced it still find the game.
    """
    for tools_file in _tools_files():
        try:
            text = tools_file.read_text(errors="replace")
        except OSError:
            continue
        tools = {}
        for line in text.splitlines():
            m = re.match(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(\S+)", line)
            if m:
                tools[m.group(1)] = os.path.expandvars(
                    os.path.expanduser(m.group(2)))
        return tools
    return {}


def beamng_home():
    """The BeamNG install folder: ``BNG_HOME`` if set, else env-drift-tools."""
    return os.environ.get("BNG_HOME") or load_drift_tools().get("BNG_HOME")


class GameDriver:
    """Connect/launch the game, load a scenario, and keep it alive.

    Parameters
    ----------
    host:
        The host of the tcom server to connect to (or launch the game on).
    tcom_port:
        The tcom port to connect to (or launch the game on).
    launch:
        Whether ``connect`` may launch a local game when nothing is listening
        on ``host:tcom_port``. Set to False for a hosted instance that is
        launched out-of-band (e.g. by ``host_game.py``): the env then only
        connects and fails fast if the game is not up.
    """

    def __init__(self, host="localhost", tcom_port=TCOM_PORT, launch=True):
        self.host = host
        self.tcom_port = tcom_port
        self.launch = launch
        self.beamng = None
        self.scenario = None
        self.waypoints = {}
        self.window = None
        self._hang_count = 0
        self._fd_pid = None

    # -- connection / launch ------------------------------------------------
    def _tcom_is_up(self):
        """True if something is answering on the tcom port right now."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            return probe.connect_ex((self.host, self.tcom_port)) == 0

    def connect(self):
        """Create the BeamNGpy handle and open (launching the game if needed)."""
        _dbg(f"setup: connecting to game at {self.host}:{self.tcom_port}")
        home = beamng_home()
        if home is None and self.launch and not self._tcom_is_up():
            raise BeamNGHomeError(
                "no game is running on "
                f"{self.host}:{self.tcom_port} and no BeamNG install folder is "
                "configured: set BNG_HOME (source env-drift-tools, see the "
                "README) or start the game yourself and connect with launch=False"
            )
        self.beamng = BeamNGpy(self.host, self.tcom_port, home=home)
        # a launched game inherits stderr; a game relaunched by recovery
        # outlives the training process (reparented to init) and would keep
        # the write end of the output pipe open, so the job that launched
        # the training never sees EOF. Launch with stderr on /dev/null.
        saved_stderr = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        try:
            self.beamng.open(launch=self.launch)
        finally:
            os.dup2(saved_stderr, 2)
            os.close(saved_stderr)
        _dbg("setup: connected, loading scenario")

    # -- scenario -----------------------------------------------------------
    def load_scenario(self, level, name):
        """Make a scenario for ``level``, load it, and cache its waypoints.

        The waypoints are the level's own spawn spots: episodes no longer start
        from them (they are dropped on pins of the road network), so the cache
        stays only as the fallback for when the road network cannot be fetched.
        """
        self.scenario = Scenario(level, name)
        self.scenario.make(self.beamng)
        self.beamng.scenario.load(self.scenario)
        _dbg("setup: scenario loaded")
        self.waypoints = {w.name: w for w in self.scenario.find_waypoints()}
        _dbg(f"setup: {len(self.waypoints)} waypoints")

    def reuse_scenario(self, level, name):
        """Adopt the scenario the game has already loaded, if it matches
        ``level``/``name``.

        Caches its waypoints and, if there are leftover vehicles (e.g. an ego
        from a previous env), restarts the scenario to a clean, running state
        so the env can spawn a fresh ego without reloading the map. If there
        are no leftover vehicles, the scenario is left as-is (it is already in
        a clean state, e.g. just restarted by another env sharing the game).

        Returns True if the scenario was reused, False if the game has no
        matching scenario loaded (the caller should load one).
        """
        try:
            current = self.beamng.scenario.get_current(connect=True)
        except (BNGError, BNGValueError, BNGDisconnectedError, OSError):
            # no scenario loaded (BNGValueError) or the game is not
            # answering: fall back to loading the scenario fresh
            return False
        current_level = (current.level.name
                         if hasattr(current.level, "name") else str(current.level))
        if current_level != level or current.name != name:
            return False
        self.scenario = current
        self.beamng._scenario = current
        self.waypoints = {w.name: w for w in current.find_waypoints()}
        _dbg(f"setup: reusing already-loaded scenario '{name}' on {current_level} "
             f"({len(self.waypoints)} waypoints)")
        # clear any leftover vehicles (e.g. an ego from a previous env) and
        # reset the scenario to a clean, running state. Skip the restart when
        # there are no leftover vehicles: the scenario is already clean (e.g.
        # just restarted by another env sharing the game), and restarting
        # while another env is mid-operation can wedge the game.
        if current.vehicles:
            _dbg(f"setup: clearing {len(current.vehicles)} leftover vehicle(s)")
            self.beamng.scenario.restart()
        return True

    def start_scenario(self):
        """Start the simulation with the (already added) vehicles."""
        self.beamng.scenario.start()
        _dbg("setup: scenario started")

    # -- global settings ----------------------------------------------------
    def disable_driving_assists(self):
        """Turn off the driving assists and enable the manual-gear assists."""
        self.beamng.queue_lua_command('''
            settings.setValue("steeringAutocenterEnabled", false)
            settings.setValue("steeringSlowdownEnabled", false)
            settings.setValue("steeringStabilizationEnabled", false)
            settings.setValue("steeringUndersteerReductionEnabled", false)
            settings.setValue("steeringLimitEnabled", false)
            settings.setValue("autoClutch", true)
            settings.setValue("autoThrottle", true)
            settings.setValue("absBehavior", "off")
        ''')

    def set_window(self, window):
        """Fixed windowed resolution for the game."""
        self.window = list(window)
        self.beamng.settings.change("GraphicDisplayMode", "Windowed")
        self.beamng.settings.change("GraphicDisplayResolutions", " ".join(map(str, self.window)))
        self.beamng.settings.apply_graphics()

    def set_deterministic(self):
        self.beamng.queue_lua_command('be:setPhysicsDeterministic(true)')

    def set_render_fps(self, fps=RENDER_FPS):
        """Run the render loop faster than the physics tick so the game's main
        loop wakes up more often to process socket requests (each blocking
        round trip otherwise waits up to a full frame period). The physics
        stays on its fixed 20 Hz tick - step(1) still advances exactly 50 ms of
        sim time - but decoupling the render loop from the tick means the
        simulation can run FASTER than real time when the game is resumed. That
        is fine for the stepped (drive) env: it steps explicitly and measures
        wall-clock FPS, not sim speed."""
        self.beamng.queue_lua_command(f"settings.setValue('fpsLimit', {fps})")
        self.beamng.queue_lua_command('settings.setValue("fpsLimitEnabled", true)')
        self.beamng.queue_lua_command('be:setPhysicsSpeedFactor(1)')

    def set_realtime(self, fps=REALTIME_FPS_LIMIT):
        """Run the physics at real time (1x), independent of the render speed.

        Speed factor 0 advances the physics by the wall-clock delta since the
        last graphics frame, so the sim runs at exactly 1x real time no matter
        how fast the render runs. The older factor -1 (1/fpslimit seconds of
        physics per rendered frame) is only real time while the render
        constantly reaches the fps cap; the render routinely exceeds the cap
        (unfocused window, cap not enforced), which made the sim - and any
        replay playback - run several times faster than real time and truncate
        episodes early. The fps cap is kept (harmless to the sim speed, and it
        limits the render's CPU use when the window is focused).
        """
        self.beamng.queue_lua_command(
            f"settings.setValue('fpsLimit', {fps})\n"
            "settings.setValue('fpsLimitEnabled', true)\n"
            "be:setPhysicsSpeedFactor(0)")

    def pause(self):
        self.beamng.control.pause()

    def resume(self):
        self.beamng.control.resume()

    # -- timeout / recovery -------------------------------------------------
    def call_with_timeout(self, func, timeout, *args, **kwargs):
        """Run a blocking tcom call in a worker thread.

        tcom has no protocol-level timeout, so a wedged game blocks the call
        forever. If the call takes longer than `timeout` seconds, raise
        TimeoutError. The abandoned worker unblocks itself once recovery
        kills the game (the socket then gets a RST).
        """
        box = {}
        def worker():
            try:
                box["result"] = func(*args, **kwargs)
            except BaseException as exc:
                box["error"] = exc
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError(f"tcom call timed out after {timeout:.0f}s")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def kill_game(self, force=False):
        """End the game process.

        ``force`` skips the polite SIGTERM and goes straight to SIGKILL: a
        game hard-locked in its driver tends to ignore SIGTERM, so the last
        recovery attempt uses it. If the process is still running afterwards
        (a wedged game can outlive SIGKILL long enough for ``wait`` to time
        out), the whole command line is killed too.
        """
        self._fd_pid = None
        proc = self.beamng.process if self.beamng is not None else None
        if proc is not None:
            if proc.poll() is None:
                if force:
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                else:
                    try:
                        proc.terminate()
                        proc.wait(timeout=5)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                if proc.poll() is None:
                    # still alive: the main process and all of its helper
                    # children carry the same binary name
                    _dbg("kill: the game survived the kill; "
                         "killing the whole command line")
                    subprocess.run(["pkill", "-9", "-f", "BeamNG.tech.x64"],
                                   check=False)
            return
        # no process handle: the game was launched outside of us (we only
        # connect to it), so kill it by command line; the main process and
        # all of its helper children carry the same binary name
        _dbg("kill: no process handle, killing game by command line")
        subprocess.run(["pkill", "-f", "BeamNG.tech.x64"], check=False)
        time.sleep(2)
        subprocess.run(["pkill", "-9", "-f", "BeamNG.tech.x64"], check=False)

    def wait_for_port_free(self, port=None, timeout=30.0):
        """Wait until nothing accepts connections on the tcom port.

        A dying game (e.g. wedged in the GPU driver) keeps its tcom socket
        open for a while after we kill it; if open() connects to that corpse
        it assumes an instance already exists and never launches a new one.
        """
        if port is None:
            port = self.tcom_port
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.2)
                if probe.connect_ex((self.host, port)) != 0:
                    _dbg("recover: tcom port free")
                    return
            time.sleep(0.2)
        _dbg(f"recover: tcom port still occupied after {timeout:.0f}s; "
             f"open() may connect to a dying game")

    def game_fd_count(self):
        """The game process's open-fd count, or None if the pid is unknown.

        The game leaks 2 shared-memory fds per LiDAR lifecycle (its C++
        removeSensor never closes them); when the count approaches the 1024
        limit of select()'s fd_set, the tcom server's checkMessages() dies
        with "descriptor too large for set size" and the vehicle hangs.
        """
        if self.beamng is not None and self.beamng.process is not None:
            pid = self.beamng.process.pid
        elif self._fd_pid is not None:
            pid = self._fd_pid
        else:
            # no process handle: the game was launched outside of us, find it
            # by command line (the same match kill_game uses); cache the pid
            # so the pgrep subprocess runs once, not on every call
            out = subprocess.run(["pgrep", "-f", "BeamNG.tech.x64"],
                                 capture_output=True, text=True)
            pids = out.stdout.split()
            if not pids:
                return None
            pid = int(pids[0])
            self._fd_pid = pid
        try:
            return len(os.listdir(f"/proc/{pid}/fd"))
        except OSError:
            # the pid is gone (game restarted out-of-band); drop the cache so
            # the next call re-resolves it
            self._fd_pid = None
            return None

    def recover_from_hang(self, err):
        """The game stopped answering tcom.

        BeamNG's tcom server skips all request handling while it waits for an
        internal blocking condition (scenario restart, vehicle spawn, vehicle
        connection). If that condition is never met, every client hangs
        forever. For a game we launched (we own the process) the only reliable
        fix is to kill it and relaunch it. For a game we only connected to
        (launched out-of-band) we own no process handle and must not kill it
        (``kill_game`` would fall back to a global pkill that also hits any
        other instance), so we just disconnect and let the caller retry the
        connection.

        Retrying the connection only helps while the game is still alive: a
        hard-locked game accepts the tcom connection and then answers nothing,
        so every attempt blocks until the setup timeout and the retries burn
        out on the same wedged process. The last attempt before giving up
        therefore kills the game even with no process handle, and waits for the
        wedged game to let go of the tcom port before reconnecting.
        """
        self._hang_count += 1
        if self.hang_count > MAX_HANG_RECOVERIES:
            raise RuntimeError(
                f"BeamNG unresponsive {self.hang_count} times in a row, giving up"
            ) from err
        last_attempt = self.hang_count == MAX_HANG_RECOVERIES
        if self.owns_process or last_attempt:
            _dbg(f"recover: game unresponsive ({type(err).__name__}: {err}); "
                 f"killing and relaunching (hang #{self.hang_count}"
                 f"{', last attempt' if last_attempt else ''})")
            self.kill_game(force=last_attempt)
            self.wait_for_port_free()
            if last_attempt:
                _dbg(f"recover: waiting {FINAL_RECOVERY_WAIT:.0f}s "
                     f"before reconnecting")
                time.sleep(FINAL_RECOVERY_WAIT)
        else:
            _dbg(f"recover: connected game unresponsive ({type(err).__name__}: {err}); "
                 f"retrying connection (hang #{self.hang_count})")
        if self.beamng is not None:
            try:
                self.beamng.disconnect()
            except Exception:
                pass
        self.beamng = None
        self.scenario = None
        self.waypoints = {}
        self.window = None

    @property
    def owns_process(self):
        """True if this driver launched the game (owns the process handle).

        A game we only connected to (launched out-of-band) has no process
        handle; we must not kill or quit it, only drop the connection.
        """
        return self.beamng is not None and self.beamng.process is not None

    @property
    def hang_count(self):
        return self._hang_count

    def reset_hang_count(self):
        self._hang_count = 0

    # -- teardown -----------------------------------------------------------
    def close(self, timeout=30.0):
        if self.window is not None:
            if self.owns_process:
                # game we launched: close() quits it (kill on failure)
                try:
                    self.call_with_timeout(self.beamng.close, timeout)
                except (OSError, BNGError, BNGDisconnectedError, TimeoutError):
                    self.kill_game()
            else:
                # game we only connected to (launched out-of-band): just drop
                # the connection; close() would send a quit command and kill it
                try:
                    self.beamng.disconnect()
                except Exception:
                    pass
            self.window = None


def paint_car(bng, paints=CAR_PAINTS, livery=CAR_LIVERY):
    """Repaint the player car in the running game.

    ``paints``: the game's three palettes (body, trim, details) as
    ``(red, green, blue, metallic)`` quadruples in 0..1. ``livery``: the paint
    design to equip, given as the skin name the model's "Paint Design" slot
    takes (the game resolves it to ``<model>_skin_<livery>``); "" takes the
    livery graphics off, and a model with no such slot is left as it came. A
    single ``QueueLuaCommandGE`` round trip, best-effort: a failure only means
    the car keeps the paint it spawned with.
    """
    from beamngpy.connection.comm_base import CommBase

    chunk = ["if not core_vehicle_colors then",
             "  extensions.load('core_vehicle_colors')",
             "end",
             "if not core_vehicle_partmgmt then",
             "  extensions.load('core_vehicle_partmgmt')",
             "end",
             "local veh = be:getPlayerVehicle(0)",
             "if not veh then return end"]
    for i, paint in enumerate(paints):
        r, g, b, metallic = (float(c) for c in paint)
        chunk.append(f"core_vehicle_colors.setVehicleColor({i}, "
                     f"'{r} {g} {b} {metallic} 0 0 0 0', veh:getID())")
    if livery:
        # setSkin needs the config's part tree, and quietly returns for a
        # model that has no livery part under that name
        chunk.append("local cfg = core_vehicle_partmgmt.getConfig()")
        chunk.append("if cfg and cfg.partsTree then")
        chunk.append(f"  core_vehicle_partmgmt.setSkin('{livery}')")
        chunk.append("end")
    chunk.append("return true")
    CommBase._send_recv(
        bng.connection, "QueueLuaCommandGE", chunk="\n".join(chunk) + "\n",
        resp=True)
