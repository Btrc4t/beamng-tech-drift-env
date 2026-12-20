"""The replay environment: play back a recorded .rpl and regenerate data.

A BeamNG replay (``.rpl``) is the recorded simulation state, so playing it
re-creates and animates the recorded vehicle in the scene. This environment
loads the map the replay was recorded on, plays the replay, attaches its sensor
rig to the (single) driving vehicle the replay spawns, and steps in lock-step
with the playback - regenerating the same observation/reward structure as the
drive environment, but driven by the human's recorded driving.

Differences from the drive env (all the shared logic lives in
:class:`~beamng_tech_env.envs.base.BeamNGBaseEnv`):

- No ego spawn: it attaches to the vehicle the replay creates.
- Real-time pacing (``GameDriver.set_realtime``) so the physics is not faster
  than real time, and the replay stream's playback speed is tuned from the wall
  time of each step so a step advances the replay by one physics tick.
- The applied action is read back from the electrics sensor (the recorded
  driving), like human mode.
- The route is generated from the replay itself: the game plans legs between the
  replay's poses until every one of them matches the driving (see _set_route), so
  the route channels and the route part of the reward are real ones.
- The episode truncates when the replay ends (``core_replay`` leaves playback,
  which is also when the game pauses), or as soon as the recorded poses leave
  the planned route (no perpendicular through the pose meets it, see
  ``Route.progress_on_route`): the rest of the replay is not driving that route.
"""
import time

from beamngpy.logging import BNGDisconnectedError, BNGError, BNGValueError
from beamngpy.sensors import Electrics

from beamng_tech_env.core.constants import (
    DEFAULT_LEVEL,
    RESET_TIMEOUT,
    ROUTE_DIVERGENCE_MAX,
    STEP_TIMEOUT,
    TICK_DT,
)
from beamng_tech_env.core.game import _dbg
from beamng_tech_env.core.obs import reset_is_eval
from beamng_tech_env.core.replay import ReplayController
from beamng_tech_env.core.roads import (
    RECORDING_DIR_MULT,
    get_navigraph,
    plan_route_game,
    recording_route,
)
from beamng_tech_env.core.rpl import RplTrajectory, game_save_dir
from beamng_tech_env.envs.base import BeamNGBaseEnv


class BeamNGReplayEnv(BeamNGBaseEnv):
    """Gymnasium env that plays a .rpl and regenerates data from its vehicle."""

    def __init__(self, render_mode=None, replay_path=None, level=DEFAULT_LEVEL,
                 distance_cap_kmh=None, off_road_mult=None):
        super().__init__(render_mode=render_mode, human_mode=False,
                        distance_cap_kmh=distance_cap_kmh,
                        off_road_mult=off_road_mult)
        # the car here is driven by the recorded .rpl, not by a policy, so the
        # episode is not held to the centerline corridor (see agent_driven)
        self.is_replay = True
        # game-relative path of the .rpl to play by default (e.g.
        # "replays/drift_....rpl"); reset() can override it per-episode with
        # options={"replay": path}
        self.replay_path = replay_path
        self.level = level
        # the .rpl this reset will play (set in reset)
        self._active_replay = None
        # the parsed .rpl trajectory for the active replay (set in reset)
        self._rpl = None
        # the active replay's total length in seconds (set in reset)
        self._replay_total = None
        # the playback position (s) the previous step was taken at; step()
        # waits for the position to advance one dataset tick past this (set
        # in reset)
        self._last_replay_pos = 0.0
        # created in _first_time_setup once the connection exists
        self.replay = None

    # -- reset --------------------------------------------------------------
    def _first_time_setup(self):
        self.driver.connect()
        self.driver.load_scenario(self.level, "Replay")
        # no ego spawn: the replay re-creates the recorded vehicle
        self.driver.start_scenario()

        self.driver.set_window([1280, 720])
        self.driver.disable_driving_assists()
        self.driver.set_deterministic()
        # real-time pacing: the replay drives the sim, and we want it to run at
        # wall-clock speed, not several times faster. set_realtime uses the
        # wall-clock speed factor (0), so the sim - and the replay playback -
        # is 1x regardless of the render speed (see GameDriver.set_realtime).
        self.driver.set_realtime()

        # settle
        time.sleep(1)
        self.replay = ReplayController(self.beamng)
        _dbg("setup: done (real time, no ego)")

    def _find_driving_vehicle(self, tries=25):
        """Find the single driving vehicle the replay spawned.

        The replay re-creates the recorded vehicle in the scene; we attach our
        rig to it. It may take a couple of frames for the vehicle to appear
        after playback starts, so retry. If several vehicles are present (e.g.
        a stale one from an interrupted replay), prefer the player's, else the
        first.
        """
        vehicles = {}
        for _ in range(tries):
            vehicles = self.beamng.vehicles.get_current(include_config=False)
            if vehicles:
                break
            time.sleep(0.2)
        if not vehicles:
            raise BNGError("no vehicles found in the scene after replay start")
        # log everything in the scene so a wrong-vehicle attach is diagnosable
        for vid, veh in vehicles.items():
            _dbg(f"reset: vehicle in scene: vid={vid!r}")
        if len(vehicles) == 1:
            return next(iter(vehicles.values()))
        try:
            player_vid = self.beamng.vehicles.get_player_vehicle_id()["vid"]
            if player_vid in vehicles:
                return vehicles[player_vid]
        except (BNGError, KeyError, TypeError):
            pass
        return next(iter(vehicles.values()))

    def _reset_running_game(self, options):
        # the game pauses when a replay ends, so resume before (re)playing
        self.driver.resume()
        # remove the old LiDAR while the old vehicle still exists (after the
        # replay stops the vehicle is gone and CloseLidar would be a no-op,
        # leaking a simulated LiDAR in the game)
        self.rig.remove_lidar()
        # clear any stale playback / vehicle from a previous (interrupted) run
        if self.replay is not None:
            self.replay.stop()
        # let the game finish tearing down the old playback (and its vehicle)
        # before spawning the new one, so we don't attach to a stale vehicle
        time.sleep(1.0)

        # The State sensor (pos/dir/up/vel) and the electrics are stale during
        # playback, so source them from the .rpl (the recorded ground truth),
        # indexed by the playback time. The LiDAR (BEV) and the FFB are read
        # live from the game, which is why the replay is played at all.
        self._rpl = RplTrajectory(game_save_dir() / self._active_replay)
        self._replay_total = float(self._rpl.t[-1])
        _dbg(f"reset: loaded .rpl trajectory ({len(self._rpl)} frames)")

        if not self.replay.play(self._active_replay, autoplay=True):
            raise BNGError(f"replay failed to start: {self._active_replay!r}")
        # Hold the stream while setup runs. Otherwise the seconds spent finding
        # the replayed vehicle, building the route, and attaching the rig eat
        # replay time before the first step, shortening the episode.
        self.replay.pause(True)
        _dbg(f"reset: replay loaded ({self._active_replay})")

        self.ego = self._find_driving_vehicle()
        _dbg(f"reset: attached to vehicle {self.ego.vid!r}")
        self.rig.attach(self.ego, self.beamng, human_mode=False)
        # the steering axes and the steering channel are relative to the
        # replayed car's wheel lock, which the rig read when it attached
        self._steering_wheel_lock = self.rig.steering_wheel_lock
        # the route the replay was driven on, planned by the game (see
        # _set_route)
        self._set_route()
        _dbg("reset: sensors set up")

        self.rig.poll_sensors()
        # let the replayed car settle before releasing the stream back to the
        # step pacing
        time.sleep(0.5)
        self.replay.pause(False)
        self.replay.reset_pacing()
        self._last_replay_pos = self.replay.position_seconds()
        # Warm the first step's sensor/observation path once at a slow rate.
        # Its one-off cost is large enough to eat a tenth of the replay if left
        # at 1x; doing it before the first recorded step keeps the episode on
        # the replay grid.
        self.replay.set_speed(0.1)
        playing, start_pos = self.replay.pace_to(self._last_replay_pos + TICK_DT)
        if playing:
            self.rig.poll_sensors()
            self._apply_rpl_state(start_pos)
            self.rig.get_obs()
            self._last_replay_pos = self.replay.position_seconds()
        self._apply_rpl_state(self._last_replay_pos)
        self.key = self._active_replay

    def _set_route(self):
        """Give the replay the route its driving followed.

        A ``.rpl`` stores the pose and the electrics only, so the route is not
        in it. It is built the way the game builds one: a leg planned from the
        replay's first pose to its last, joined with further legs wherever the
        leg and the driving part company by more than ROUTE_DIVERGENCE_MAX m -
        in either direction (see core.roads.recording_route). The pathfinding is
        the game's graph search, without the navigation's one-way direction
        penalty, so a recording that drove against a road's graph direction still
        gets the road it took. If no chain of planned legs stays that close to
        the driving, the replay has no route: the route channels
        (next/attack/turns) and the route-based part of the reward then read
        neutral, rather than describing a route the car did not follow.
        """
        route = None
        if self._rpl is not None and len(self._rpl) > 1:
            try:
                nav = get_navigraph(self.beamng, key=self.level)
                route = recording_route(
                    lambda a, b: plan_route_game(self.beamng, nav, a, b,
                                               dir_mult=RECORDING_DIR_MULT),
                    self._rpl.pos)
                if route is None:
                    _dbg("reset: no planned route matches the replay within "
                         f"{ROUTE_DIVERGENCE_MAX:.0f} m; playing it route-less")
                else:
                    _dbg(f"reset: replay route built ({route.length:.0f} m)")
            except Exception as exc:
                _dbg(f"reset: replay route planning failed: {exc}")
        self.rig.set_route(route)

    def _apply_rpl_state(self, secs):
        """Override the (stale) State sensor and electrics with the .rpl's
        recorded values at playback time ``secs``, so the observation (drift,
        IMU, BEV, rpm, gear, ...) is built from the true pose/telemetry.

        The recorded time goes in too: the replayed vehicle's own State time
        stays frozen at the moment playback attached, and the rig's per-step
        caches (the BEV's travel-direction rotation, the on-road determination,
        the nearby road segments - see rig.VehicleRig._step_key) are keyed on it.
        Without it every one of them keeps the spawn step's value for the whole
        episode, so the BEV grid never follows the drift."""
        st = self.ego.sensors["state"]
        rpl = self._rpl.state_at(secs)
        st["pos"] = rpl["pos"]
        st["vel"] = rpl["vel"]
        st["dir"] = rpl["dir"]
        st["up"] = rpl["up"]
        st["time"] = rpl["time"]
        e = self._rpl.electrics_at(secs)
        if e:
            cur = self.ego.sensors["electrics"]
            e = cur._reassign_values(Electrics._rename_values(dict(e)))
            cur.clear()
            cur.update(e)

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        eval = reset_is_eval()
        if options is None:
            options = dict(eval=eval)
        # which replay to play: a per-reset override, else the constructor default
        self._active_replay = options.get("replay", self.replay_path)
        if not self._active_replay:
            raise ValueError(
                "no replay to play: pass replay_path= to BeamNGReplayEnv or "
                "options={'replay': path} to reset()")
        _dbg(f"reset requested{" [eval]" if eval else ""}; replay: {self._active_replay}")

        while True:
            try:
                # start BeamNG.drive on the first reset (works with reset-first ordering)
                if self.window is None:
                    self._call_with_timeout(self._first_time_setup,
                                           self._setup_timeout())
                    _dbg("reset: first_time_setup done")
                if self._check_game_fd_budget():
                    continue
                self._call_with_timeout(self._reset_running_game, RESET_TIMEOUT, options)
                self.driver.reset_hang_count()
                return self._finish_reset()
            except (OSError, BNGError, BNGDisconnectedError, BNGValueError,
                    TimeoutError) as err:
                self._recover_from_hang(err)

    # -- step ---------------------------------------------------------------
    def _step_tick(self):
        """Start one replay tick and check if it still plays.
        Returns ``(playing, secs)``: True and the playback position at the start
        of the step if the replay is still in playback, False and that position
        if it has ended.

        ``replay.pace_to`` keeps the episode on the tick grid by scaling the
        stream's playback speed from the wall time of the previous step: a slow
        machine runs the replay slightly slower, a fast one runs it closer to
        real time. The step's own processing is what consumes the tick, so the
        pose and the live LiDAR read in the same step stay aligned.

        Rewinding with ``core_replay.jumpTime`` would hit the grid exactly, but
        on a running stream a jump makes the engine re-sync its frame buffer and
        the position snaps past the target and back - the replay flickering back
        and forth a few hundred milliseconds is the vibration that pacing used
        to cause.
        """
        target = self._last_replay_pos + TICK_DT
        playing, pos = self.replay.pace_to(target)
        # the pose time indexes the .rpl, so it must never step backwards
        return playing, max(pos, self._last_replay_pos)

    def step(self, action):
        # The action is ignored: the replay drives the car. The recorded action
        # is read back from the electrics sensor below so the regenerated data
        # has the same structure as the drive env.
        try:
            playing, secs = self._call_with_timeout(self._step_tick, STEP_TIMEOUT)
        except (OSError, BNGError, BNGDisconnectedError) as err:
            return self._recover_and_end_episode(err)

        # The State sensor / electrics are stale during playback: replace them
        # with the .rpl's recorded pose + telemetry at the current playback
        # time so every downstream computation (reward, IMU, drift, BEV, obs)
        # uses the true values. The LiDAR and FFB are read live in get_obs.
        # Poll the sensors once here; the ~25 ms of playback the poll itself
        # takes is picked up by the pacing, which scales the stream speed so a
        # step consumes one tick however long the processing takes.
        self._last_replay_pos = secs
        self.rig.poll_sensors()
        self._apply_rpl_state(secs)

        self._update_reward_state()
        self._derive_imu(self.ego.state)
        terminated, failure_reason = self._check_failure()
        reward, comps = self._compute_reward()
        observation = self.rig.get_obs()
        self._last_step_time = self.ego.state["time"]

        # the replay ended (core_replay left playback, or the playback position
        # reached the end while the state still reports 'playback'): either way
        # the episode is over. (The clone's State-sensor time never advances,
        # so it can't be used as the episode clock.)
        replay_ended = (not playing or secs >= self._replay_total - 0.1)
        # the recorded poses left the planned route: the rest of the replay is
        # not driving the route the episode was generated for
        off_route = self._off_route()
        truncated = replay_ended or off_route
        info = self._get_info()
        info["reward_components"] = comps
        info["replay_ended"] = replay_ended
        if off_route:
            info["off_route"] = True
        if terminated:
            info["failure_reason"] = failure_reason
        # read the recorded action back from the electrics sensor (fresh after
        # the tick), matching the drive env's human-mode applied_action
        info["applied_action"] = self._read_human_action()
        info["applied_pedals"] = self._read_pedals()
        self._last_info = info
        self.driver.reset_hang_count()

        return observation, reward, terminated, truncated, info

    def render(self):
        # the game takes care of this without any work.
        pass
