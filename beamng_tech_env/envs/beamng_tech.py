"""The drive environment: spawn a car and let an agent (or a human) drive it.

This is the gymnasium layer on top of the reusable core blocks. It composes a
:class:`~beamng_tech_env.core.game.GameDriver` (game + scenario) and a
:class:`~beamng_tech_env.core.rig.VehicleRig` (sensors + observation) and adds
the drive-specific behaviour: spawning a fresh ego vehicle each reset, sending
a tcom ``Control`` + explicit step each tick, the reward/failure rules, and
optional human mode (a person drives) or AI mode (the game's built-in AI
drives, for synthetic data collection).

The pure observation math lives in :mod:`beamng_tech_env.core.obs` and the
shared constants in :mod:`beamng_tech_env.core.constants`; both are re-exported
here so existing imports (``from ...beamng_tech import FPS``) keep working.
"""
import random
import time

import numpy as np
from beamngpy import Vehicle
from beamngpy.logging import BNGDisconnectedError, BNGError, BNGValueError

from beamng_tech_env.core.constants import (
    AI_SPAWN_EXCLUDE,
    DEFAULT_STEERING_WHEEL_LOCK,
    ENGINE_STALL_RPM,
    FIXED_CAR,
    FPS,
    GEAR_RESEND_DT,
    MIN_STEPS_ENGAGED,
    PROGRESS_MIN_DISTANCE,
    RENDER_FPS,
    RESET_TIMEOUT,
    ROUTE_MIN_LENGTH,
    ROUTE_PLAN_ATTEMPTS,
    ROUTE_SKIP_WAYPOINTS,
    SETUP_TIMEOUT,
    STEP_TIMEOUT,
    TCOM_PORT,
    EPISODE_TIMEOUT,
    action_to_gear,
    gear_mask,
)
from beamng_tech_env.core.game import _dbg
from beamng_tech_env.core.obs import reset_is_eval
from beamng_tech_env.core.roads import (
    GAME_DIR_MULT, display_route_game, get_navigraph, plan_route_game,
)
from beamng_tech_env.core.rpl import (
    _quat_from_dir_up,
    _scene_to_add_vehicle,
)
from beamng_tech_env.envs.base import BeamNGBaseEnv


class _RoutePlanningFailed(Exception):
    """Route planning failed after all retries: the reset re-runs once (the
    worst case) before proceeding without a route (no centerline, NaN
    distance - never a fallback centerline)."""


class BeamNGTechEnv(BeamNGBaseEnv):
    """Gymnasium env that spawns a car and steps it with tcom Control + Step.

    Parameters
    ----------
    host:
        The tcom host to connect to (or launch the game on).
    tcom_port:
        The tcom port to connect to (or launch the game on).
    launch:
        Whether the env may launch a local game when nothing is listening.
        Set to False for a hosted instance (launched by ``host_game.py``).
    """

    def __init__(self, render_mode=None, human_mode=False, ai_mode=False,
                 ai_speed=None, ai_aggression=0.3, host="localhost",
                 tcom_port=TCOM_PORT, launch=True):
        super().__init__(render_mode=render_mode, human_mode=human_mode,
                         ai_mode=ai_mode, host=host, tcom_port=tcom_port,
                         launch=launch)
        # AI mode settings (beamngpy's Vehicle.ai): True means the "span"
        # mode (drive the whole road network); a string selects a specific
        # mode ("route" - drive the env's planned route, "random", "traffic",
        # "span")
        self._ai_mode_name = "span" if ai_mode is True else ai_mode
        self._ai_speed = ai_speed
        self._ai_aggression = ai_aggression
        # guard for the re-reset on route-planning failure (see reset):
        # True while a re-run of the reset is in flight, so a second planning
        # failure in the same reset() proceeds without a route instead of
        # re-resetting again
        self._route_rereset_pending = False
        # the route's goal position (set by _plan_route); used to show the
        # route in-game after the spawn (display_route_game)
        self._route_goal = None
        # True while a re-reset (route-planning failure) should force a fresh
        # navigraph fetch on its first _plan_route attempt (consumed there)
        self._nav_refresh_pending = False

    # -- reset --------------------------------------------------------------
    def _first_time_setup(self):
        self.driver.connect()
        # Reuse the scenario if the game already has it loaded (saves the
        # ~35 s map load); otherwise load it fresh.
        if not self.driver.reuse_scenario("west_coast_usa", "Gymnasium"):
            self.driver.load_scenario("west_coast_usa", "Gymnasium")

        # done in reset (the actual spawn); pick a waypoint and a vehicle.
        # The waypoint's .rot is in the scene convention, so convert it to the
        # add_vehicle convention (see _scene_to_add_vehicle).
        car = FIXED_CAR
        self.key = random.choice(list(self.driver.waypoints.keys()))
        self.ego = Vehicle("ego", license="DRIFT", color="Red", **car)
        self.driver.scenario.add_vehicle(
            self.ego,
            pos=self.driver.waypoints[self.key].pos,
            rot_quat=_scene_to_add_vehicle(
                self.driver.waypoints[self.key].rot),
        )
        self.driver.start_scenario()

        self.driver.set_window([1280, 720] if self.human_mode else [640, 480])
        self.driver.disable_driving_assists()
        self.driver.set_deterministic()
        self.driver.set_render_fps(RENDER_FPS)

        # settle
        time.sleep(1)
        # pause physics / time
        self.driver.pause()
        _dbg("setup: done (paused)")

    def _reset_running_game(self, options):
        options = options or {}
        # park the old ego before removing it; a re-reset after a failed
        # route planning (planning runs before the spawn) may find it
        # already removed, so a dead ego is not an error here
        try:
            r_control = self.ego._send(dict(
                type="Control",
                steering=0.0,
                throttle=0.0,
                brake=0.0,
                parkingbrake=1.0
            ))
            r_control.recv("Controlled")
        except Exception:
            pass
        # unpause physics / time
        self.driver.resume()
        time.sleep(0.5)
        _dbg("reset: resumed")
        # vehicle switch: remove the old LiDAR first, while its vehicle still
        # exists (after removal CloseLidar is a no-op and the LiDAR leaks in
        # the game, slowing the main loop on every subsequent reset)
        self.rig.remove_lidar()
        self.driver.scenario.remove_vehicle(self.ego)
        self.driver.beamng.scenario.restart()
        _dbg("reset: scenario restarted")
        car = FIXED_CAR
        waypoint_keys = list(self.driver.waypoints.keys())
        if self.ai_mode:
            # the built-in AI routes on the road network and does not drive
            # dirt tracks, so keep only road waypoints for its spawns
            waypoint_keys = [k for k in waypoint_keys
                             if not k.startswith(AI_SPAWN_EXCLUDE)]
        self.key = waypoint_keys[self.np_random.integers(len(waypoint_keys))]
        if "car" in options:
            car = options["car"]
        if "eval" in options and options["eval"] is True:
            self.key = waypoint_keys[self.np_random.integers(len(waypoint_keys))]
        # respawn at the last undamaged checkpoint if we have one, otherwise
        # fall back to the fixed spawn waypoint
        # on eval switch the spawn point
        # human mode resumes from the saved end pose (crash/termination); AI
        # mode and a human with no saved pose spawn at a random waypoint
        # a waypoint's .rot is in the scene convention (object:getRotation),
        # so convert it to the add_vehicle convention; the checkpoint/resume
        # quats come from the State sensor's rotation, which _quat_from_dir_up
        # already builds in the add_vehicle convention
        if self.free_driving:
            if self.human_mode and self._resume_pose is not None:
                spawn_pos, spawn_quat = self._resume_pose
                spawn_desc = "resume"
                self.key = "resume"
            else:
                spawn_pos = self.driver.waypoints[self.key].pos
                spawn_quat = _scene_to_add_vehicle(
                    self.driver.waypoints[self.key].rot)
                spawn_desc = f"waypoint {self.key}"
        elif ("eval" not in options or options["eval"] is False) and self._checkpoint is not None:
            spawn_pos, spawn_quat = self._checkpoint
            spawn_desc = "checkpoint"
        else:
            spawn_pos = self.driver.waypoints[self.key].pos
            spawn_quat = _scene_to_add_vehicle(
                self.driver.waypoints[self.key].rot)
            spawn_desc = f"waypoint {self.key}"
        # plan the route before spawning, skip its leading segment (the
        # game's pathfinding can start backwards from the spawn, see
        # _apply_route_skip), then re-orient the spawn to face the second
        # route waypoint (see _orient_to_route): the car sits on the first
        # route waypoint (the route starts at the spawn) and faces the
        # second one, whatever the checkpoint/waypoint's own orientation
        # was. A missing route keeps the (already add_vehicle-convention)
        # pose.
        self._plan_route(spawn_pos)
        spawn_pos, route_skipped = self._apply_route_skip(spawn_pos)
        if route_skipped:
            spawn_desc += f" +route{ROUTE_SKIP_WAYPOINTS}"
        spawn_quat = self._orient_to_route(spawn_pos, spawn_quat)
        # remember where this episode spawned from, for the TB callback
        self._reset_spawn = spawn_desc
        self.ego = Vehicle("ego", license="DRIFT", color="Red", **car)
        self.driver.scenario.add_vehicle(
            self.ego, pos=spawn_pos, rot_quat=spawn_quat
        )
        _dbg(f"setup: vehicle added {car} at {spawn_desc} {tuple(round(c, 1) for c in spawn_pos)}")

        self._show_route_in_game()

        self.rig.attach(self.ego, self.beamng, self.human_mode)
        _dbg("reset: sensors set up")

        # Human and AI mode let the game run freely (not paused): the FFB
        # force is computed in lua either way, but it only reaches the wheel
        # hardware while the game is running, so a paused/stepped car has no
        # force feedback. The parked car (parking brake engaged) won't move on
        # its own, and step() paces to real time by waiting for the physics
        # tick.
        if self.free_driving:
            _dbg(f"reset: running free ({'human' if self.human_mode else 'AI'} mode), polling sensors")
        else:
            self.driver.pause()
            _dbg("reset: paused, polling sensors")

        self.rig.poll_sensors()

        if self.human_mode:
            self._setup_human_mode()
        elif self.ai_mode:
            self._setup_ai_mode()
        else:
            # tcom vehicles spawn in neutral; release the parking brake and
            # hand the car over in neutral (the policy shifts for itself)
            r = self.ego._send(dict(type="Control", steering=0.0, throttle=0.0,
                                    brake=0.0, parkingbrake=0.0, gear=0))
            r.recv("Controlled")
        time.sleep(1)
        if not self.free_driving:
            self.driver.pause()

    def _orient_to_route(self, spawn_pos, spawn_quat):
        """A spawn quaternion (add_vehicle convention) facing the second route
        waypoint: the car is placed on the first route waypoint (the route
        starts at the spawn position) and oriented toward the second one. The
        quaternion is built from the waypoint direction (_quat_from_dir_up)
        instead of read from the checkpoint/waypoint quaternion, so the
        orientation is correct whatever the spawn's own orientation was. The
        pose is kept as-is (already add_vehicle convention) when there is no
        route (nothing to face), fewer than two waypoints, or a degenerate
        direction."""
        route = self.rig.route
        if route is None:
            return spawn_quat
        wps = route.waypoints
        if len(wps) < 2:
            return spawn_quat
        to_gate = np.asarray(wps[1], float) - np.asarray(wps[0], float)
        if float(np.linalg.norm(to_gate)) < 1e-6:
            return spawn_quat
        return _quat_from_dir_up(to_gate, (0.0, 0.0, 1.0))

    def _ranked_goals(self, spawn_pos, keys):
        """The candidate goals (every waypoint except the spawn) sorted by
        road distance from the spawn, farthest first: a single Dijkstra on
        the cached navigraph (core.roads.Navigraph.road_distances, the same
        graph and one-way costs the game's pathfinding uses) gives the
        shortest road distance to every node, and each candidate is scored by
        the distance to its nearest node. Always planning toward a far
        waypoint keeps the route long (a short route is unlikely) and removes
        the "retry with a fresh random goal" churn. None when the navigraph
        is unavailable (the caller falls back to random goals)."""
        try:
            nav = get_navigraph(self.beamng)
        except Exception as exc:
            _dbg(f"reset: goal ranking failed (no navigraph): {exc}")
            return None
        if nav is None or nav._route_coords.shape[0] == 0:
            return None
        dist = nav.road_distances(spawn_pos, GAME_DIR_MULT)
        scored = []
        for k in keys:
            pos = self.driver.waypoints[k].pos
            d = float(dist[nav._nearest_node(pos)])
            if d < float("inf"):
                scored.append((-d, pos))
        if not scored:
            return None
        scored.sort(key=lambda t: t[0])
        return [pos for _, pos in scored]

    def _plan_route(self, spawn_pos):
        """Plan a route from the spawn point to a far other scenario waypoint,
        deferring the pathfinding to the game (core.roads.plan_route_game
        runs the game's own map.getPointToPointPath, the same function the
        in-game route planner and navigation use, with the game's parameters)
        and hand the result to the rig, which serves the live centerline /
        waypoint / distance queries from it. Deferring to the game keeps the
        route identical to the in-game navigation (our own Dijkstra used a
        simpler cost model and node snapping, which could combine road
        sections with different headings). The goal is the farthest candidate
        waypoint by road distance (see _ranked_goals), so the route is long
        and the "too short" retries are rare; a failed or too-short goal is
        retried with the next farthest (a random goal when the navigraph is
        unavailable). The route must also be long enough that a full episode
        (EPISODE_TIMEOUT at the car's top speed) cannot traverse it: the car
        drives the tail after the start skip (see _apply_route_skip), so the
        length check applies to the tail; past ROUTE_PLAN_ATTEMPTS the
        longest route found is kept (a short route still works, the episode
        just ends at the goal). The navigraph is fetched once and cached
        (core.roads.get_navigraph) for the route's geometry. If every attempt
        fails, raise _RoutePlanningFailed so the reset re-runs once (the
        worst case) before giving up - the rig then has no route (no
        centerline, NaN distance), never a fallback centerline."""
        keys = [k for k in self.driver.waypoints.keys() if k != self.key]
        goals = self._ranked_goals(spawn_pos, keys)
        best = None
        failed = False
        for attempt in range(ROUTE_PLAN_ATTEMPTS):
            if attempt and failed:
                time.sleep(1.0)
            failed = False
            try:
                # a re-reset (route-planning failure) forces a fresh navigraph
                # fetch on its first attempt (see reset's _RoutePlanningFailed
                # handler); the flag is consumed here
                refresh = attempt > 0 or self._nav_refresh_pending
                self._nav_refresh_pending = False
                nav = get_navigraph(self.beamng, refresh=refresh)
                if goals is not None:
                    goal = goals[attempt % len(goals)]
                else:
                    goal = self.driver.waypoints[
                        keys[self.np_random.integers(len(keys))]].pos
                route = plan_route_game(self.beamng, nav, spawn_pos, goal)
            except Exception as exc:
                _dbg(f"reset: route planning attempt {attempt + 1} "
                     f"failed: {exc}")
                failed = True
                continue
            if route is None:
                _dbg(f"reset: route planning attempt {attempt + 1} "
                     f"found no path (goal {goal})")
                failed = True
                continue
            if best is None or route.length > best[0].length:
                best = (route, goal)
            # the car drives the tail after the start skip (see
            # _apply_route_skip): a full episode must not fit in it
            tail = route.tail(ROUTE_SKIP_WAYPOINTS)
            drive_len = tail.length if tail is not None else route.length
            if drive_len >= ROUTE_MIN_LENGTH:
                break
            _dbg(f"reset: route planning attempt {attempt + 1} too short "
                 f"({drive_len:.0f} m < {ROUTE_MIN_LENGTH:.0f} m)")
        if best is None:
            self.rig.set_route(None)
            self._route_goal = None
            raise _RoutePlanningFailed("route planning failed after retries")
        route, goal = best
        self.rig.set_route(route)
        self._route_goal = goal
        _dbg(f"reset: route planned ({route.length:.0f} m, goal {goal})")

    @staticmethod
    def _differential_angle(wps, i):
        """The rotation angle (degrees) at waypoint ``i``: the angle between
        the incoming segment (wp[i-1] -> wp[i]) and the outgoing segment
        (wp[i] -> wp[i+1]). 0 for a straight route, 180 for a U-turn. Used by
        _apply_route_skip to find the end of the route's initial "align with
        the road" segment (the first sharp turn). 0.0 for a degenerate
        (zero-length) segment."""
        a = np.asarray(wps[i], float) - np.asarray(wps[i - 1], float)
        b = np.asarray(wps[i + 1], float) - np.asarray(wps[i], float)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
        return float(np.degrees(np.arccos(cos)))

    def _apply_route_skip(self, spawn_pos):
        """Skip the route's leading segment: the game's pathfinding can start
        with a short "align with the road" segment that runs backwards from
        the spawn (its start snap lands behind the car), so the car would
        drive backwards through the first waypoints before heading to the
        goal. The route is walked forward from the start and the waypoints
        are treated as already passed up to the first sharp turn (the
        differential angle between consecutive segments over 90 deg - the end
        of that backwards segment), capped at ROUTE_SKIP_WAYPOINTS waypoints
        (a straight route with no sharp turn skips the cap). The rig's route
        is replaced by the tail (Route.tail - its progress, centerline and
        gates restart at the cut) and the spawn moves to the cut waypoint; the
        caller then re-orients the spawn to face the next one (see
        _orient_to_route). A missing route, or a route with fewer than three
        waypoints (too short to skip), is kept whole. Returns
        (spawn_pos, skipped)."""
        route = self.rig.route
        if route is None:
            return spawn_pos, False
        wps = route.waypoints
        m = wps.shape[0]
        if m < 3:
            return spawn_pos, False
        cap = min(ROUTE_SKIP_WAYPOINTS, m - 2)
        cut = cap
        for i in range(1, cap + 1):
            if self._differential_angle(wps, i) > 90.0:
                cut = i
                break
        tail = route.tail(cut)
        if tail is None:
            return spawn_pos, False
        self.rig.set_route(tail)
        _dbg(f"reset: route skip: {cut} waypoints "
             f"treated as passed (route {tail.length:.0f} m)")
        return tuple(tail.waypoints[0]), True

    def _show_route_in_game(self):
        """Show the planned route in-game with the game's own navigation
        (core.roads.display_route_game -> core_groundMarkers.setPath): it
        plans from the player vehicle's position (the spawn) with the
        game's parameters, matching the route the env planned, and renders
        it as in-world ground decals that track the vehicle. Called after
        the spawn (the display needs the player vehicle). Best-effort - a
        failure only means no in-game display, the env's own route is
        unaffected."""
        if self._route_goal is None:
            return
        try:
            display_route_game(self.beamng, self._route_goal)
            _dbg("reset: route shown in-game")
        except Exception as exc:
            _dbg(f"reset: in-game route display failed: {exc}")

    def _save_resume_pose(self):
        """Human mode: remember the end pose so the next reset resumes here.

        Called when an episode ends (crash or termination); the saved pose is
        restored on the next reset so the driver keeps collecting from where
        they left off. A pose in the water is skipped (the previously saved
        pose, if any, is kept).
        """
        pos = self.ego.state["pos"]
        if pos[2] < 1.0:
            return
        self._resume_pose = (tuple(pos), tuple(self.ego.state["rotation"]))

    def _setup_human_mode(self):
        """Human mode: read the wheel lock and hand the car to the driver.

        No tcom Control is sent during the episode, so the game's own input
        (wheel/pedals/keyboard) drives the car. We read the steering wheel
        lock to normalise the wheel angle, then zero all inputs (including
        releasing the parking brake a fresh spawn engages) so the car is
        drivable the moment the driver takes over.
        """
        lock = self.ego.queue_lua_command(
            "return v.data.input.steeringWheelLock", response=True)
        try:
            self._steering_wheel_lock = float(lock)
        except (TypeError, ValueError):
            self._steering_wheel_lock = DEFAULT_STEERING_WHEEL_LOCK
            _dbg(f"reset: could not read steering wheel lock ({lock!r}); "
                 f"using default {DEFAULT_STEERING_WHEEL_LOCK}")
        # hand the car over in neutral: tcom vehicles spawn in neutral, and
        # the driver shifts for themselves
        r = self.ego._send(dict(type="Control", steering=0.0, throttle=0.0,
                                brake=0.0, parkingbrake=0.0, gear=0))
        r.recv("Controlled")
        # Run the physics at real time (1x) - see GameDriver.set_realtime
        self.driver.set_realtime()
        _dbg(f"reset: human mode ready (steering wheel lock="
             f"{self._steering_wheel_lock:g} deg, physics at real time)")

    def _setup_ai_mode(self):
        """AI (synthetic) mode: hand the car to the game's built-in AI driver.

        Sets the AI mode on the spawned vehicle (beamngpy's ``Vehicle.ai``)
        and switches the gearbox to arcade (the AI shifts for itself), then
        runs the physics at real time, exactly like human mode. No tcom
        Control is sent at all (a Control can reset the arcade gearbox, and
        the AI sends its own inputs once it starts driving), so step() reads
        the applied action back from the electrics sensor and the collector
        records it as the episode's actions. In ``route`` mode (the default)
        the AI is handed the env's planned route to drive (_setup_ai_route);
        the other modes (random/span/traffic) make it wander the network.
        """
        ai = self.ego.ai
        if self._ai_mode_name == "route":
            self._setup_ai_route(ai)
        else:
            ai.set_mode(self._ai_mode_name)
        if self._ai_speed is not None:
            ai.set_speed(self._ai_speed)
        ai.set_aggression(self._ai_aggression)
        # the AI shifts for itself: arcade gearbox (the rig attached in
        # realistic_manual, which is for a human or agent shifting). The
        # vehicle's lua controller initializes after spawn and re-applies its
        # default gearbox behavior, so a shift-mode set right after spawn is
        # reverted (notebook 01 hit this); wait for the init to settle, then
        # set arcade and verify it stuck
        behavior = None
        for _ in range(10):
            time.sleep(0.5)
            self.ego.set_shift_mode("arcade")
            behavior = self.ego.queue_lua_command(
                "return controller.mainController and "
                "controller.mainController.gearboxBehavior or 'none'",
                response=True)
            if behavior == "arcade":
                break
        _dbg(f"reset: arcade gearbox {'set' if behavior == 'arcade' else 'NOT set (reverted?)'}")
        # No tcom Control at all in AI mode: a Control request can reset the
        # arcade gearbox (a gear request in arcade behavior switches it back
        # to realistic). The AI sends its own inputs (including releasing the
        # parking brake a fresh spawn engages) once it starts driving.
        # Run the physics at real time (1x) - see GameDriver.set_realtime
        self.driver.set_realtime()
        _dbg(f"reset: AI mode ready (mode={self._ai_mode_name}, "
             f"speed={self._ai_speed}, aggression={self._ai_aggression}, "
             f"physics at real time)")

    def _setup_ai_route(self, ai):
        """AI route mode: drive the route the env planned (the rig's route,
        set by _plan_route / _apply_route_skip - its centerline starts at
        the spawn) instead of wandering the road network. The route's
        centerline is handed to the AI as a line to follow (beamngpy's
        Vehicle.ai.set_line -> the game's driveUsingPath with a script,
        manual mode): the AI follows the drift line the env planned. The
        line's z is the route's (the road surface), so no surface cling is
        needed; the per-node speed is left unset so the AI uses its own
        speed logic (cornering, the speed limit set by --ai-speed). Falls
        back to span (wander the network) when there is no route (planning
        failed)."""
        route = self.rig.route
        if route is None:
            _dbg("reset: AI route mode: no route, falling back to span")
            ai.set_mode("span")
            return
        centerline = np.asarray(route.centerline, float)
        line = [{"pos": (float(p[0]), float(p[1]), float(p[2])),
                 "speed": None} for p in centerline]
        ai.set_line(line, cling=False)
        _dbg(f"reset: AI route mode: driving the planned route "
             f"({len(line)} line points, {route.length:.0f} m)")

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        # the re-reset guard is per reset() call (see _RoutePlanningFailed)
        self._route_rereset_pending = False
        time = self.ego.state['time'] - self._t0 if self.ego is not None else 0
        dmg = self.ego.sensors["damage"] if self.ego is not None else None
        lowpressure = dmg.get("lowpressure", 0.0) if isinstance(dmg, dict) else 0.0
        eval = reset_is_eval()
        _dbg(f"reset requested{" [eval]" if eval else ""}; prev_damage: {self.current['damage']}; prev_timer: {time}; lowpressure: {lowpressure}")
        if options is None:
            options = dict(
              eval = eval
            )

        while True:
            try:
                # start BeamNG.drive on the first reset (works with reset-first ordering)
                if self.window is None:
                    self._call_with_timeout(self._first_time_setup, SETUP_TIMEOUT)
                    _dbg("reset: first_time_setup done")
                if self._check_game_fd_budget():
                    continue
                try:
                    self._call_with_timeout(
                        self._reset_running_game, RESET_TIMEOUT, options)
                except _RoutePlanningFailed:
                    # the route could not be planned even after the retries
                    # (fresh goals, refetched navigraph): re-run the reset
                    # once - a fresh spawn and navigraph fetch may succeed -
                    # before giving up (the rig then has no route: no
                    # centerline, NaN distance, never a fallback centerline)
                    if self._route_rereset_pending:
                        _dbg("reset: route planning failed again; "
                             "continuing without a route")
                    else:
                        self._route_rereset_pending = True
                        # make the re-run genuinely fresh: a new spawn
                        # waypoint (waypoint-based spawns use it; resume and
                        # checkpoint keep their own pose) and a refetched
                        # navigraph (consumed by _plan_route's first attempt)
                        self.key = random.choice(
                            list(self.driver.waypoints.keys()))
                        self._nav_refresh_pending = True
                        _dbg("reset: route planning failed, re-running reset")
                        continue
                self._route_rereset_pending = False
                self.driver.reset_hang_count()
                return self._finish_reset()
            except (OSError, BNGError, BNGDisconnectedError, BNGValueError,
                    TimeoutError) as err:
                self._recover_from_hang(err)

    # -- step ---------------------------------------------------------------
    def _recover_stalled_engine(self):
        """Restart a stalled engine (RPM < ENGINE_STALL_RPM) by engaging the
        starter - the code equivalent of holding the starter key (V). Setting
        the ignition to the cranking level (3) engages the starter; the game's
        vehicle controller drops it back to the running level (2) once the
        engine catches, so a single crank request is enough. The
        ``_engine_cranking`` flag avoids re-issuing the (blocking) lua request
        on every tick while the starter is already engaged."""
        rpm = float(self.ego.sensors["electrics"].get("rpm", 0.0))
        if rpm >= ENGINE_STALL_RPM:
            self._engine_cranking = False
            return
        if self._engine_cranking:
            return
        self.ego.queue_lua_command("electrics.setIgnitionLevel(3)")
        self._engine_cranking = True

    def _step_tick(self, steering, throttle, brake, parkingbrake, gear):
        # Human / AI mode: the external driver (wheel/pedals or the game's
        # built-in AI) drives the car, so no tcom Control is sent; the applied
        # action is read back from the electrics sensor after the tick (see
        # step).
        if not self.free_driving:
            # Store the control input and wait for the game to accept
            # it. This must complete before the step so the tick runs with the
            # new input regardless of the order the game drains its sockets.
            # (Sending it fire-and-forget instead makes the game drain the
            # vehicle socket - control + sensor read - before the main socket's
            # Step, so the state is read pre-tick and the stale-read repoll
            # below fires every step: the round trip is cheaper than the
            # repoll it would cause.)
            # gear is None when the requested gear did not change (see step):
            # omitting the field keeps the game's shift state machine from
            # restarting a shift that is already in progress.
            control = dict(
                type="Control",
                steering=steering,
                throttle=throttle,
                brake=brake,
                parkingbrake=0.0 if parkingbrake < 0.0 else parkingbrake,
            )
            if gear is not None:
                control["gear"] = gear
            r_control = self.ego._send(control)
            r_control.recv("Controlled")
            # One tick plus the sensor read, sent as one batch. No ack
            # on the Step: the game processes requests in order and the tick runs
            # inside the Step handler, so by the time the sensor data arrives the
            # tick is done. The state["time"] check below catches a stale read
            # (vehicle socket drained before the engine socket in the same frame)
            # and re-polls once.
            self.beamng._send(dict(type="Step", count=1, ack=False))
            self.rig.send_sensor_request()
            # queue the merged FFB + wheel-position read in the same batch:
            # the game runs the tick first, then the lua command, so the
            # values are the post-tick ones and the read costs no extra round
            # trip (read in get_obs' read_ffb / _bev_up)
            self.rig.send_ffb_wheel_request()
            self.rig.recv_sensor_data()
            if self.ego.state["time"] - self._last_step_time < 0.04:
                self.rig.poll_sensors()
        else:
            # Free driving: the game runs freely, so the physics ticks on its
            # own. Wait for the sim time to advance by a full tick (this also
            # paces the loop to real time), then read the fresh state.
            # Queue the merged FFB + wheel-position read first: the vehicle
            # socket only drains at the vehicle's own update rate, so a
            # blocking round trip costs a full vehicle-lua period (~30 ms);
            # queued now, it is processed while we wait for the tick and
            # get_obs' read_ffb / _bev_up only receive the already-sent
            # response (a few ms stale, which is fine for a 50 ms tick).
            self.rig.send_ffb_wheel_request()
            for _ in range(20):
                self.rig.poll_sensors()
                if self.ego.state["time"] - self._last_step_time >= 0.04:
                    break
                time.sleep(0.01)

    def step(self, action):
        t_step = time.perf_counter()
        action = np.asarray(action, dtype=np.float32)
        steering, combined, parkingbrake = (float(value) for value in action[:3])
        brake = 0.0
        throttle = 0.0
        if combined > 0.0:
            throttle = combined
        else:
            brake = -combined
        # Throttle and parking brake are exclusive: only the larger of the two
        # contradicting actions is applied. Simple max on the raw throttle
        # (not abs): a negative combined means braking, which does not
        # contradict the parking brake.
        if throttle >= parkingbrake:
            parkingbrake = 0.0
        else:
            throttle = 0.0
        # Absolute gear: the gear vector is one [0, 1] value per allowed gear
        # (reverse and 1st-4th); the max picks the gear, none above 0.5 means
        # neutral; the game clamps the result to the car's range. The gears
        # that are invalid at the current airspeed are masked out (see
        # gear_mask) so the agent can't select them (e.g. reverse while
        # moving forward, or 4th at low speed).
        airspeed_kph = float(np.linalg.norm(self.ego.state["vel"]) * 3.6)
        gear = action_to_gear(action[3:] * gear_mask(airspeed_kph))

        if not self.free_driving and self._last_is_shifting:
            # The gearbox is mid-shift: the game's shift state machine needs a
            # quiet period to complete. Lifting the throttle and holding the
            # last requested gear (not re-requesting a new one) lets it finish;
            # the model resumes full control on the next step.
            throttle = 0.0
            gear = self._last_requested_gear
        elif not self.free_driving and self._gear_engaged_steps > 0 and self._last_sent_gear != 0:
            # The previous agent action shifted the gearbox: keep the gear
            # engaged for MIN_STEPS_ENGAGED steps so the agent can't chatter
            # between gears; ignore new requests in the meantime. Skipped in
            # neutral: a shift out of gear 0 is always honoured.
            gear = self._last_requested_gear
            self._gear_engaged_steps -= 1
        else:
            self._last_requested_gear = gear
            if not self.free_driving:
                if self._last_sent_gear == 0:
                    # Shifting out of neutral: no minimum engagement, so the
                    # agent can freely pick (and re-pick) its first gear.
                    self._gear_engaged_steps = 0
                elif gear != self._last_sent_gear:
                    # The action results in a shift: keep the gear engaged for
                    # at least MIN_STEPS_ENGAGED steps.
                    self._gear_engaged_steps = MIN_STEPS_ENGAGED

        # Send the gear only when it changes (or on a timed retry): the game
        # restarts the shift state machine on every gear request, so sending
        # the same gear every tick keeps restarting the shift before it can
        # complete and the car sits in neutral.
        send_gear = (gear != self._last_sent_gear
                     or self.ego.state["time"] - self._last_sent_time >= GEAR_RESEND_DT)
        if send_gear:
            self._last_sent_gear = gear
            self._last_sent_time = self.ego.state["time"]

        try:
            self._call_with_timeout(
                self._step_tick, STEP_TIMEOUT,
                steering, throttle, brake, parkingbrake,
                gear if send_gear else None,
            )
        except (OSError, BNGError, BNGDisconnectedError) as err:
            return self._recover_and_end_episode(err)

        # reward and failure from fresh data, then build the observation
        self._update_reward_state()
        self._derive_imu(self.ego.state)
        # the agent can stall the engine (e.g. a high gear at low speed);
        # restart it the way a driver would (hold the starter) so the episode
        # can continue - human mode lets the driver do it themselves
        if not self.human_mode:
            self._recover_stalled_engine()
        terminated, failure_reason = self._check_failure()
        reward, comps = self._compute_reward()
        observation = self.rig.get_obs()
        self._last_is_shifting = bool(observation["is_shifting"][0])
        self._last_step_time = self.ego.state["time"]
        # truncate if the car covered less than PROGRESS_MIN_DISTANCE over the
        # full rolling window (it has stopped making forward progress)
        no_progress = (len(self._dist_window) >= self._dist_window.maxlen
                       and self._dist_window_sum < PROGRESS_MIN_DISTANCE)
        truncated = ((self.ego.state["time"] - self._t0) > EPISODE_TIMEOUT
                     or no_progress)
        if self.human_mode and (terminated or truncated):
            self._save_resume_pose()
        info = self._get_info()
        info["reward_components"] = comps
        # the game's open-fd count (it leaks 2 per reset; the fd-budget check
        # in reset restarts the game past MAX_GAME_FDS)
        info["game_fds"] = self.driver.game_fd_count()
        if terminated:
            info["failure_reason"] = failure_reason
        if self.free_driving:
            # the external driver (wheel/pedals or the built-in AI) drove the
            # car this tick: read the applied action back from the electrics
            # sensor (fresh after the tick)
            info["applied_action"] = self._read_human_action()
        self._last_info = info
        self.driver.reset_hang_count()

        if self.free_driving:
            # the game runs free (not stepped), so pace the loop to real time
            # (one 50 ms sim tick per 50 ms of wall clock); otherwise the car
            # would outrun the driver's reactions
            time.sleep(max(0.0, 1.0 / FPS - (time.perf_counter() - t_step)))

        return observation, reward, terminated, truncated, info

    def render(self):
        # the game takes care of this without any work.
        pass
