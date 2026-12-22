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
import math
import time

import numpy as np
from beamngpy import Vehicle
from beamngpy.logging import BNGDisconnectedError, BNGError, BNGValueError

from beamng_tech_env.core.constants import (
    AI_ARCADE_CHECK_STEPS,
    CAR_PAINTS,
    DEFAULT_LEVEL,
    DEFAULT_STEERING_WHEEL_LOCK,
    ENGINE_STALL_RPM,
    EPISODE_TIMEOUT,
    FIXED_CAR,
    FPS,
    GEAR_RESEND_DT,
    MIN_STEPS_ENGAGED,
    PROGRESS_MIN_DISTANCE,
    RENDER_FPS,
    RESET_TIMEOUT,
    ROUTE_DISPLAY_DECAL_BLEND_M,
    ROUTE_DISPLAY_DECAL_DISTANCE_M,
    ROUTE_DISPLAY_LOOKAHEAD_M,
    ROUTE_DISPLAY_MAX_WAYPOINTS,
    ROUTE_DOUBLE_DIST,
    ROUTE_MIN_LENGTH,
    ROUTE_PLAN_ATTEMPTS,
    ROUTE_SKIP_TURN_ANGLE,
    ROUTE_SKIP_WAYPOINTS,
    ROUTE_WALK_LENGTH,
    ROUTE_WALK_MIN_ACCEPT_M,
    ROUTE_WALK_SPAWN_OFFSET_M,
    SPAWN_ROUTE_OFFSET_M,
    STEERING_AXES,
    STEP_TIMEOUT,
    TCOM_PORT,
    action_to_gear,
    gear_mask,
    pedals_from_action,
    steering_position_from_action,
)
from beamng_tech_env.core.game import _dbg, paint_car
from beamng_tech_env.core.obs import reset_is_eval
from beamng_tech_env.core.roads import (
    GAME_DIR_MULT,
    Route,
    display_route_game,
    get_navigraph,
    plan_route_game,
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
    level:
        The BeamNG.tech level whose scenario the env drives on.
    route_random:
        Pick each episode's route goal at random from the pins the env drops on
        the road network instead of always the farthest one, so consecutive
        episodes run a different route (see _goal_pins). The draw is weighted by
        how far the pin is, so routes stay long; a goal whose route is too short
        or doubles back on itself is passed over for the next ranked pin.
    route_walk:
        Build each episode's route by walking connected road sections from the
        spawn, turning left or right at every junction and carrying straight on
        where no turn is open, until ROUTE_WALK_LENGTH metres of road are covered
        (see _plan_walk_route and core.roads.Navigraph.walk_route). The game is
        then shown the stretch of road ahead of the car, pinned to the section
        ends the walk ran through, since the game's own pathfinding would
        otherwise route along a different road than the walked one.
    off_road_mult:
        What a step taken off the road the route runs on keeps of its driving
        reward: 0 (OFFROAD_REWARD_MULT, the default) pays nothing for it, 1 pays
        it as if the car were on the road. A damage penalty is charged whatever
        this says.
    """

    def __init__(self, render_mode=None, human_mode=False, ai_mode=False,
                 ai_speed=None, ai_aggression=0.3, host="localhost",
                 tcom_port=TCOM_PORT, launch=True, level=DEFAULT_LEVEL,
                 distance_cap_kmh=None, route_random=True, route_walk=False,
                 idle_spawn_chance=None, off_road_termination=True,
                 off_road_mult=None):
        super().__init__(render_mode=render_mode, human_mode=human_mode,
                        ai_mode=ai_mode, host=host, tcom_port=tcom_port,
                        launch=launch, distance_cap_kmh=distance_cap_kmh,
                        idle_spawn_chance=idle_spawn_chance,
                        off_road_termination=off_road_termination,
                        off_road_mult=off_road_mult)
        self.level = level
        # how each episode's route goal is chosen (see _goal_pins)
        self.route_random = bool(route_random)
        # walk the route along connected road sections instead of having the game
        # plan one between two pins (see _plan_walk_route)
        self.route_walk = bool(route_walk)
        # the sections of a walked route as (arc length at its end, its end
        # position), which of them the game is currently shown, and how far the
        # stretch shown in-game reaches into that list
        self._route_sections = []
        # how far along a walked route the car is dropped, worked out when the
        # route is walked (see _plan_walk_route and _spawn_on_route)
        self._spawn_arc = None
        self._section_shown = 0
        self._displayed_end = -1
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
        # how many waypoints the last reset's route skip treated as passed
        self._route_skip_count = 0

    # -- reset --------------------------------------------------------------
    def _first_time_setup(self):
        self.driver.connect()
        # Reuse the scenario if the game already has it loaded (saves the
        # ~35 s map load); otherwise load it fresh.
        if not self.driver.reuse_scenario(self.level, "Gymnasium"):
            self.driver.load_scenario(self.level, "Gymnasium")

        # done in reset (the actual spawn); pick a vehicle and a first spawn
        # pose. The waypoint's .rot is in the scene convention, so convert it to
        # the add_vehicle convention (see _scene_to_add_vehicle).
        car = FIXED_CAR
        spawn_pos, spawn_quat, _ = self._spawn_pose(self._navigraph())
        self.ego = Vehicle(
            "ego", license="DRIFT", color=CAR_PAINTS[0], color2=CAR_PAINTS[1],
            color3=CAR_PAINTS[2], **car
        )
        self.driver.scenario.add_vehicle(
            self.ego, pos=spawn_pos, rot_quat=spawn_quat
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
        if "car" in options:
            car = options["car"]
        # fresh_spawn (set by the data collector) starts every episode from
        # scratch: it ignores the checkpoint and the human resume pose and
        # spawns on a freshly picked pin, so recorded episodes are independent.
        # Training keeps the resume so a crash mid-episode does not throw away
        # the whole run
        fresh_spawn = bool(options.get("fresh_spawn", False))
        # human mode resumes from the saved end pose (crash/termination), AI
        # mode and a human with no saved pose are dropped on a pin of their
        # own, and training respawns at the last undamaged checkpoint. The
        # checkpoint/resume quats come from the State sensor's rotation, which
        # _quat_from_dir_up already builds in the add_vehicle convention; a pin
        # spawn faces along the road it sits on (see _spawn_pose)
        nav = self._navigraph()
        if self.free_driving:
            if (self.human_mode and not fresh_spawn
                    and self._resume_pose is not None):
                spawn_pos, spawn_quat = self._resume_pose
                spawn_desc = "resume"
                self.key = "resume"
            else:
                spawn_pos, spawn_quat, spawn_desc = self._spawn_pose(nav)
        elif (not fresh_spawn and self._checkpoint is not None
              and not options.get("eval", False)):
            spawn_pos, spawn_quat = self._checkpoint
            spawn_desc = "checkpoint"
        else:
            spawn_pos, spawn_quat, spawn_desc = self._spawn_pose(nav)
        # plan the route before spawning, skip its leading segment (the game's
        # pathfinding can start by running back over ground the route already
        # covered, see _apply_route_skip), move the car down the route (a metre of
        # a planned one, a few of a walked one, see _spawn_on_route) and re-orient
        # the spawn to face the direction of the tail's first stretch of
        # centerline (see _orient_to_route): the car sits at the route's start and
        # faces along the route, whatever the checkpoint/waypoint's own
        # orientation was. A missing route keeps the (already add_vehicle-
        # convention) pose.
        self._plan_route(spawn_pos)
        spawn_pos, route_skipped = self._apply_route_skip(spawn_pos)
        if route_skipped:
            spawn_desc += f" +route{self._route_skip_count}"
        spawn_pos = self._spawn_on_route(spawn_pos)
        spawn_quat = self._orient_to_route(spawn_pos, spawn_quat)
        # remember where this episode spawned from, for the TB callback
        self._reset_spawn = spawn_desc
        self.ego = Vehicle(
            "ego", license="DRIFT", color=CAR_PAINTS[0], color2=CAR_PAINTS[1],
            color3=CAR_PAINTS[2], **car
        )
        self.driver.scenario.add_vehicle(
            self.ego, pos=spawn_pos, rot_quat=spawn_quat
        )
        _dbg(f"setup: vehicle added {car} at {spawn_desc} {tuple(round(c, 1) for c in spawn_pos)}")
        self._paint_car()

        self._show_route_in_game()

        self.rig.attach(self.ego, self.beamng, self.human_mode)
        # the rig read this car's wheel lock when it attached; the steering
        # axes and the human-action reader are both relative to it
        self._steering_wheel_lock = self.rig.steering_wheel_lock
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
            # settle the car (real time, arcade gearbox) with the AI still off:
            # setting its mode starts it driving at once, so the handover is a
            # separate call at the end of the reset (see _start_ai)
            self._setup_ai_mode()
        else:
            # tcom vehicles spawn in neutral with the handbrake on; release it
            # and hand the car over in neutral (the policy shifts for itself)
            self._release_parking_brake()
        if self.free_driving:
            # the game runs freely in human/AI mode, so the car needs a moment
            # of real time to settle before the first step reads it; in stepped
            # mode the physics is paused and waiting buys nothing
            time.sleep(1)
        else:
            self.driver.pause()
        if self.ai_mode:
            self._start_ai()

    def _release_parking_brake(self, ticks=2, attempts=3):
        """Hand the car over with the handbrake off.

        A tcom spawn starts braked, and the release only reaches the electrics
        after a physics tick has run, so the Control is followed by a couple of
        ticks and the result is checked. The car is stationary at the start of
        an episode, so stepping it here costs nothing a step() would not have
        paid anyway; without the ticks the first thing the agent sees is a
        parked car it has to unbrake.
        """
        brake = 1.0
        for _ in range(attempts):
            r = self.ego._send(dict(type="Control", steering=0.0, throttle=0.0,
                                    brake=0.0, parkingbrake=0.0, gear=0))
            r.recv("Controlled")
            # the tick runs inside the Step handler and the game processes
            # requests in order, so the sensor read below sees the inputs of
            # this release
            self.beamng._send(dict(type="Step", count=ticks, ack=False))
            self.rig.poll_sensors()
            brake = float(self.ego.sensors["electrics"].get("parkingbrake", 0.0))
            if brake <= 0.0:
                _dbg("reset: parking brake released")
                return
        _dbg(f"reset: parking brake still engaged ({brake:g}) after release")

    def _orient_to_route(self, spawn_pos, spawn_quat):
        """A spawn quaternion (add_vehicle convention) facing along the route:
        the car is placed at the route's start (a metre down it, see
        _spawn_on_route) and turned to the direction of the route's first
        stretch, read
        off the centerline (Route.start_direction, ROUTE_ORIENT_DIST metres of
        it) rather than off the second waypoint - waypoints are a few metres
        apart plus one at every planned graph node, so the next one can sit
        within a metre of the spawn and its direction is mostly noise. The pose
        is kept as-is (already add_vehicle convention) when there is no route
        (nothing to face) or the route has no usable start direction."""
        route = self.rig.route
        if route is None:
            return spawn_quat
        to_gate = route.direction_at(getattr(self, "_spawn_arc", None) or 0.0)
        if to_gate is None:
            return spawn_quat
        return _quat_from_dir_up(to_gate, (0.0, 0.0, 1.0))

    def _navigraph(self, refresh=False):
        """The cached road network (core.roads.get_navigraph), or None when it
        cannot be fetched: the spawn pins and the route ranking need it, and a
        missing network only means the env falls back to the level's scenario
        waypoints for spawning."""
        try:
            return get_navigraph(self.beamng, refresh=refresh)
        except Exception as exc:
            _dbg(f"reset: navigraph fetch failed: {exc}")
            return None

    def _spawn_pose(self, nav):
        """The pose an episode starts at: a pin dropped at random on the road
        network (core.roads.Navigraph.route_pins), facing along the road it
        lands on, as (position, add_vehicle quaternion, descriptor). When the
        navigraph is unavailable or has no pins, the level's scenario waypoints
        are the fallback - the only spawn positions the scenario itself offers.

        A walked route draws its own road, so the car is dropped only on a pin the
        walk has enough road to work with (see Navigraph.walkable_pin_indices): a
        pin on a street the graph joins to the network only by a link between two
        carriageways has nowhere to walk, and the episode would get a route a few
        tens of metres long.
        """
        if nav is not None:
            pins = nav.route_pins()
            if pins.shape[0]:
                usable = nav.walkable_pin_indices() if self.route_walk else None
                if usable is not None and usable.size:
                    i = int(usable[int(self.np_random.integers(usable.shape[0]))])
                else:
                    i = int(self.np_random.integers(pins.shape[0]))
                pos = tuple(float(c) for c in pins[i])
                quat = _quat_from_dir_up(tuple(nav._pin_dir[i]), (0.0, 0.0, 1.0))
                self.key = f"pin {pos[0]:.0f},{pos[1]:.0f}"
                return pos, quat, self.key
        keys = list(self.driver.waypoints.keys())
        if not keys:
            raise RuntimeError("no spawn pose: the navigraph has no road "
                               "segments and the scenario has no waypoints")
        self.key = keys[self.np_random.integers(len(keys))]
        wp = self.driver.waypoints[self.key]
        return (tuple(wp.pos), _scene_to_add_vehicle(wp.rot),
                f"waypoint {self.key}")

    def _ranked_pins(self, nav, start):
        """The pins an episode's route can be planned to (core.roads.
        Navigraph.route_pins) sorted by road distance from ``start``, farthest
        first: a single Dijkstra on the cached navigraph (the same graph and
        one-way costs the game's pathfinding uses) gives the shortest road
        distance to every graph node, and each pin is scored by that distance
        plus how far along its segment it sits. Planning toward a far pin keeps
        the route long (a short route is unlikely) and removes the "retry with a
        fresh random goal" churn. None when there is no navigraph, or no pin on
        it is reachable from ``start``."""
        if nav is None:
            return None
        dist = nav.pin_road_distances(start, GAME_DIR_MULT)
        if dist.size == 0:
            return None
        # the shuffle before the sort makes equal-distance pins tie-break
        # randomly instead of in segment order
        order = np.arange(dist.shape[0])
        self.np_random.shuffle(order)
        order = order[np.argsort(-dist[order], kind="stable")]
        pins = nav.route_pins()
        ranked = [tuple(pins[i]) for i in order
                  if float(dist[i]) < float("inf")]
        return ranked or None

    def _goal_pins(self, nav, start):
        """The pins an episode's route can end at, in the order the planner tries
        them: the farthest reachable one first, down to the nearest (see
        _ranked_pins). With ``route_random`` the order starts at a rank-weighted
        draw (1/rank of the distance order) instead of the farthest pin, so a far
        pin is still the most likely goal but any pin can win, and carries on from
        there in distance order. Empty when the road network offers no reachable
        pin at all."""
        goals = self._ranked_pins(nav, start)
        if not goals:
            return []
        if self.route_random and len(goals) > 1:
            weights = 1.0 / np.arange(1, len(goals) + 1, dtype=np.float64)
            draw = int(self.np_random.choice(len(goals),
                                            p=weights / weights.sum()))
            return goals[draw:] + goals[:draw]
        return goals

    def _give_up_route(self, reason):
        """Say that this spawn has no route: retry once, then drive without one.

        The route is planned before the car is spawned, so an unhandled failure
        would leave the reset half done: the scenario already restarted and the
        old vehicle is gone, and ``_finish_reset`` would then read the state of a
        car that no longer exists. The first failure raises, which makes the
        reset run again with a fresh spawn pin and a refetched navigraph; the
        second one is accepted - the rig keeps no route (no centerline, NaN
        distance, never a fallback centerline) and the episode is driven on the
        pin as it is.
        """
        self.rig.set_route(None)
        self._route_goal = None
        if self._route_rereset_pending:
            _dbg(f"reset: no route for this episode ({reason}); "
                 "spawning the car without one")
            return
        raise _RoutePlanningFailed(reason)

    def _plan_walk_route(self, spawn_pos, nav):
        """Build the episode's route by walking connected road sections from the
        spawn, turning left or right at every junction and carrying straight on
        along the same road where no turn is open, until ROUTE_WALK_LENGTH metres
        of road are covered (see core.roads.Navigraph.walk_route), and hand it to
        the rig like any other route: the
        rig's centerline, road surface, gates and progress queries work the same
        way, only the in-game display is fed a stretch of it at a time (see
        _show_route_in_game and _advance_route_sections), because the game's own
        navigation would pathfind its own way to the end of a walked route instead
        of along the sections the walk took. Returns True when the walk was long
        enough to be the route, False when the spawn sits on a stretch of road the
        walk cannot get off, in which case the caller plans one with the game
        instead of running the episode without a route."""
        path, arc = nav.walk_route(spawn_pos, ROUTE_WALK_LENGTH,
                                   rng=self.np_random)
        if arc[-1] < ROUTE_WALK_MIN_ACCEPT_M:
            # the spawn sits on a stretch of road the walk cannot get off, so the
            # best walk from it is a stub: this spawn pin still makes a fine route
            # through the game's planner
            _dbg(f"reset: the walk from {spawn_pos[0]:.0f},{spawn_pos[1]:.0f} "
                f"reached only {arc[-1]:.0f} m of road, too short to be a route; "
                "planning one with the game from that pin instead")
            return False
        route = Route.from_points(nav, path[0], path, path[-1])
        self.rig.set_route(route)
        self._route_goal = path[-1]
        # one section per road walked, each ending at the junction it reaches
        self._route_sections = [(float(s), tuple(p))
                                for s, p in zip(arc[1:], path[1:])]
        # the spawn pin sits part way along a road section, not on a graph node,
        # so the walk's opening leg is a straight line from the pin to the junction
        # it turns at, which need not be road at all. The car is dropped where the
        # walk leaves the section the pin sits on: the junction at which the next
        # section begins (see _spawn_on_route)
        start_seg = nav.nearest_segment(spawn_pos)
        advance = None
        for i in range(1, len(path) - 1):
            mid = tuple((path[i][j] + path[i + 1][j]) / 2.0 for j in range(3))
            if not nav.on_segment(mid, start_seg):
                advance = float(arc[i])
                break
        # a walk that never leaves its opening section is one straight stretch of
        # road, so a few metres of it is enough to put road behind the car
        self._spawn_arc = (advance if advance is not None
                           else min(float(arc[1]), ROUTE_WALK_SPAWN_OFFSET_M))
        self._section_shown = 0
        self._displayed_end = -1
        _dbg(f"reset: route walked ({route.length:.0f} m, "
            f"{len(self._route_sections)} sections)")
        return True

    def _display_window(self, progress):
        """The stretch of a walked route to show in-game at a given progress: the
        index of its last section end and the section ends themselves.

        The window reaches ROUTE_DISPLAY_LOOKAHEAD_M metres ahead of the car, so
        the road coming up is visible rather than only the section the car is on.
        Its ends are handed to the game as fixed nodes: asked for a route to a far
        goal, the game's navigation plans its own way there instead of drawing the
        road the walk took. A stretch with more than ROUTE_DISPLAY_MAX_WAYPOINTS
        junctions is cut short at the cap rather than thinned - dropping a junction
        out of the middle of the chain leaves the game to pathfind its own road
        between the two that remain, and that road is not the one walked."""
        end = self._section_shown
        limit = progress + ROUTE_DISPLAY_LOOKAHEAD_M
        while (end + 1 < len(self._route_sections)
               and self._route_sections[end + 1][0] <= limit):
            end += 1
        end = min(end, self._section_shown + ROUTE_DISPLAY_MAX_WAYPOINTS - 1)
        points = [point for _arc, point
                  in self._route_sections[self._section_shown:end + 1]]
        return end, points

    def _paint_car(self):
        """Put this episode's paint on the spawned car. The palettes are also
        handed to the vehicle at spawn, so a failure here only means the car
        keeps the colours it came with; the paint design (livery) is never
        changed, since the game can only equip a part by respawning the car,
        which ends the connection mid-scenario.
        """
        try:
            paint_car(self.beamng, CAR_PAINTS)
        except Exception as exc:
            _dbg(f"reset: car repaint failed: {exc}")

    def _show_route_in_game(self, progress=0.0):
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
        if self._route_sections:
            # a walked route is shown a stretch at a time, not whole: asked for
            # a route to the end of a walked route, the game's navigation plans
            # its own way there, so the stretch ahead is pinned to the section
            # ends the walk actually took (see _advance_route_sections)
            end, points = self._display_window(progress)
            self._displayed_end = end
        else:
            points = [self._route_goal]
        try:
            display_route_game(self.beamng, points[-1], through=points,
                               decal_distance=ROUTE_DISPLAY_DECAL_DISTANCE_M,
                               decal_blend=ROUTE_DISPLAY_DECAL_BLEND_M)
            _dbg("reset: route shown in-game")
        except Exception as exc:
            _dbg(f"reset: in-game route display failed: {exc}")

    def _advance_route_sections(self):
        """Show the stretch of a walked route ahead of the car, updating it every
        time the car moves that stretch forward.

        The game's navigation plans a route to a goal rather than drawing a path
        it was handed, so a walked route shown whole would be displayed as the
        road the game would have chosen to reach its end, not the sections the
        walk actually took. The route is therefore fed to it a stretch at a time:
        the first stretch is shown at the spawn, and every time the car's progress
        along the route (core.roads.Route.progress_on_route) reaches the end of
        the section it is on, the display is re-set to the sections ahead, pinned
        to their ends so the game draws the road walked. No-op for a route the
        game planned, and best-effort: a failed round trip leaves the display as
        it was, the env's own route being unaffected."""
        if not self._route_sections:
            return
        progress = self.current.get("route_progress")
        if progress is None or math.isnan(progress):
            return
        shown = self._section_shown
        while (shown + 1 < len(self._route_sections)
               and progress >= self._route_sections[shown][0]):
            shown += 1
        if shown == self._section_shown:
            return
        self._section_shown = shown
        end, points = self._display_window(progress)
        if end == self._displayed_end:
            # the whole route ahead of the car is already on screen
            return
        self._displayed_end = end
        goal = points[-1]
        try:
            display_route_game(self.beamng, goal, through=points,
                               decal_distance=ROUTE_DISPLAY_DECAL_DISTANCE_M,
                               decal_blend=ROUTE_DISPLAY_DECAL_BLEND_M)
            _dbg(f"step: route shown to section {end + 1}/"
                 f"{len(self._route_sections)} at {goal[0]:.0f},{goal[1]:.0f}")
        except Exception as exc:
            _dbg(f"step: route display failed: {exc}")

    def _plan_route(self, spawn_pos):
        """Plan the episode's route across the road network from the spawn pin to
        another pin, deferring the pathfinding to the game (core.roads.
        plan_route_game runs the game's own map.getPointToPointPath, the same
        function the in-game route planner and navigation use, with the game's
        parameters) and hand the result to the rig, which serves the live
        centerline / waypoint / distance queries from it. Deferring to the game
        keeps the route identical to the in-game navigation (our own Dijkstra used
        a simpler cost model and node snapping, which could combine road sections
        with different headings).

        The route is one path, never a chain of legs: a joined leg takes the route
        back over ground it has already driven, and two stretches of one route that
        land in the same BEV window read as two routes in the debug window and
        leave the progress anchor unsure which of them the car is on (see
        core.roads.Route.overlaps). The goal is the farthest pin by road distance
        (see _ranked_pins), or a rank-weighted random one when the env was built
        with route_random, so routes stay long and every episode's differs. A goal
        whose route is shorter than ROUTE_MIN_LENGTH (measured on the tail the car
        drives after the start skip, see _apply_route_skip) or doubles back is
        passed over for the next ranked pin - but a doubled-back route is tried
        trimmed first: cutting it at the end where it doubles back, or at the front
        where the doubled stretch begins, usually leaves a clean stretch long
        enough to drive (core.roads.Route.trim), which costs a few array operations
        instead of another pathfinding round trip. After ROUTE_PLAN_ATTEMPTS pins
        the least doubled, longest route found is kept (a short route still works,
        the episode just ends at the goal). When route walking is on the route is
        walked from the spawn pin instead (see :meth:`_plan_walk_route`), and a
        walk that comes back with too little road falls back to this planner from
        the same pin rather than leaving the episode routeless. The navigraph is
        fetched once and cached
        (core.roads.get_navigraph) for the route's geometry. If every attempt
        fails, the episode runs with no route at all (see :meth:`_give_up_route`):
        the first failure makes the reset re-run once with a fresh spawn pin, the
        second is accepted so the car still gets spawned."""
        self._route_sections = []
        self._spawn_arc = None
        self._section_shown = 0
        nav = None
        if self.route_walk:
            # a walked route needs only the road network, not the game's
            # pathfinding: the walk is built from the graph the navigraph carries
            nav = self._navigraph(refresh=self._nav_refresh_pending)
            self._nav_refresh_pending = False
            if nav is None:
                self._give_up_route("route walking needs the road network, which "
                                    "could not be fetched")
                return
            if self._plan_walk_route(spawn_pos, nav):
                return
            # a spawn on a stretch of road the walk cannot get off is not a dead
            # end: the game plans a route from that pin instead, so the episode
            # still has a route rather than none
        self._plan_game_route(spawn_pos, nav)

    def _plan_game_route(self, spawn_pos, nav=None):
        """Plan the episode's route with the game's own pathfinding from the spawn
        pin, ``nav`` being a road network already fetched (a walked route that
        came out too short hands the spawn to this, rather than running the
        episode with no route at all)."""
        best = None  # (too short, folds, length, route, goal): the fall-back route
        goals = None
        failed = False
        for attempt in range(ROUTE_PLAN_ATTEMPTS):
            if attempt and failed:
                time.sleep(1.0)
            failed = False
            try:
                if nav is None or attempt > 0:
                    # a re-reset (route-planning failure) forces a fresh navigraph
                    # fetch on its first attempt (see reset's _RoutePlanningFailed
                    # handler); the flag is consumed here
                    refresh = attempt > 0 or self._nav_refresh_pending
                    self._nav_refresh_pending = False
                    nav = get_navigraph(self.beamng, refresh=refresh)
                if goals is None:
                    goals = self._goal_pins(nav, spawn_pos)
                if not goals or attempt >= len(goals):
                    _dbg(f"reset: route planning attempt {attempt + 1} "
                        "found no reachable pin")
                    failed = True
                    continue
                goal = goals[attempt]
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
            folds = route.overlaps()
            if folds:
                # a fold is a pair of stretches on the same ground, so cutting
                # the route at one of its ends removes it - far cheaper than
                # planning a whole new route to another pin (see Route.trim)
                trimmed = route.trim(ROUTE_MIN_LENGTH, folds=folds)
                if trimmed is not None:
                    _dbg(f"reset: route to {goal} doubles back "
                        f"{len(folds)} time(s) over {route.length:.0f} m; "
                        f"trimmed to a clean {trimmed.length:.0f} m instead "
                        "of searching for another route")
                    route = trimmed
                    goal = tuple(route.waypoints[-1])
                    folds = []
            # the car drives the route from where the start skip cuts it, so the
            # length that matters is what is left of it after that cut
            detour = self._leading_detour(route, ROUTE_SKIP_WAYPOINTS, folds)
            drive_len = route.length if detour is None else (
                route.length - float(route.gate_s[detour]))
            short = drive_len < ROUTE_MIN_LENGTH
            if not folds and not short:
                best = (0, 0, -route.length, route, goal)
                break
            _dbg(f"reset: route planning attempt {attempt + 1} to {goal}: "
                 f"{route.length:.0f} m, {len(folds)} stretch the route runs back "
                 f"over ground it already drove"
                 + ("" if not short else
                    f", only {drive_len:.0f} m of it left for a full episode"))
            rank = (1 if short else 0, len(folds), -route.length)
            if best is None or rank < best[:3]:
                best = (rank[0], rank[1], rank[2], route, goal)
        if best is None:
            self._give_up_route("no route reachable from the spawn pin")
            return
        _short, folds, _length, route, goal = best
        self.rig.set_route(route)
        self._route_goal = goal
        _dbg(f"reset: route planned ({route.length:.0f} m, goal {goal}, "
            f"{folds} stretch doubled back)")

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

    def _leading_detour(self, route, limit, folds=None):
        """The waypoint where the route's opening detour ends: the first waypoint
        (of at most ``limit``) at which the route either turns more than
        ROUTE_SKIP_TURN_ANGLE, or returns to a stretch of ground it has already
        driven (core.roads.Route.overlaps). ``folds`` is the route's folds as
        already found (recomputed when not given). None when the route's opening
        stretch is driven forward from the spawn. Used by _apply_route_skip."""
        wps = route.waypoints
        m = wps.shape[0]
        if m < 3:
            return None
        limit = min(limit, m - 2)
        for i in range(1, limit + 1):
            if self._differential_angle(wps, i) > ROUTE_SKIP_TURN_ANGLE:
                return i
        gate_s = route.gate_s
        for fold in sorted(route.overlaps(max_dist=ROUTE_DOUBLE_DIST)
                          if folds is None else folds):
            if fold[0] > float(gate_s[limit]):
                continue
            # the cut is where the route comes back over the ground it drove
            # first: everything up to there is the detour
            for i in range(1, limit + 1):
                if float(gate_s[i]) >= fold[2]:
                    return i
        return None
    def _random_route_skip(self, route, skipped):
        """A random number of further waypoints to treat as already passed.

        Any cut up to the remaining ROUTE_SKIP_WAYPOINTS budget is fair as long
        as the tail it leaves is still longer than ROUTE_MIN_LENGTH, so a full
        episode cannot run to its end; one of those cuts is drawn at random,
        which is what makes consecutive episodes start at different points of
        the same route. None when no cut leaves a tail long enough."""
        limit = min(ROUTE_SKIP_WAYPOINTS - skipped,
                    route.waypoints.shape[0] - 2)
        if limit <= 0:
            return None
        gate_s = route.gate_s
        cuts = [i for i in range(1, limit + 1)
                if route.length - float(gate_s[i]) >= ROUTE_MIN_LENGTH]
        if not cuts:
            return None
        return int(self.np_random.choice(cuts))

    def _apply_route_skip(self, spawn_pos):
        """Skip the route's leading segment.

        The game's pathfinding can start with a segment that runs backwards from
        the spawn (its start snap lands behind the car), so the car would drive
        backwards through the first waypoints before heading to the goal. The
        route is walked forward from the spawn and cut where the doubled-back
        stretch ends: the first waypoint (of at most ROUTE_SKIP_WAYPOINTS) where
        the route either turns more than ROUTE_SKIP_TURN_ANGLE or comes back
        over ground it already covered (see _leading_detour). A cut can leave a
        tail that doubles back again (the detour continues past the first turn),
        so the tail is checked the same way and cut again, until
        ROUTE_SKIP_WAYPOINTS waypoints in total have been treated as passed.
        On top of that a random number of further waypoints is skipped (see
        _random_route_skip), so each episode starts partway down its route. A
        route that neither doubles back nor has room for a random cut is driven
        whole: the spawn is not moved and nothing is assumed to be behind the
        car. The
        rig's route is replaced by the tail (Route.tail - its progress,
        centerline and gates restart at the cut) and the spawn moves to the cut
        waypoint; the caller then re-orients the spawn to the tail's first
        stretch of centerline (see _orient_to_route). A missing route, or a
        route with fewer than three waypoints (too short to skip), is kept
        whole. Returns (spawn_pos, skipped)."""
        route = self.rig.route
        if route is None:
            return spawn_pos, False
        if self._route_sections:
            # a walked route starts at the car: nothing of it runs behind the
            # spawn, and cutting it would drop the sections the walk took
            _dbg("reset: route skip: a walked route is driven whole from the "
                 "spawn")
            return spawn_pos, False
        skipped = 0
        while skipped < ROUTE_SKIP_WAYPOINTS:
            cut = self._leading_detour(route, ROUTE_SKIP_WAYPOINTS - skipped)
            if cut is None:
                break
            tail = route.tail(cut)
            if tail is None:
                break
            route = tail
            skipped += cut
        extra = self._random_route_skip(route, skipped)
        if extra is not None:
            tail = route.tail(extra)
            if tail is not None:
                route = tail
                skipped += extra
        self._route_skip_count = skipped
        if skipped == 0:
            _dbg("reset: route skip: the route does not double back; "
                 "driven whole from the spawn")
            return spawn_pos, False
        self.rig.set_route(route)
        _dbg(f"reset: route skip: {skipped} waypoints "
            f"treated as passed (route {route.length:.0f} m)")
        return tuple(route.waypoints[0]), True

    def _spawn_on_route(self, spawn_pos):
        """The spawn moved along the route to where the car has road under it.

        The spawn pose is the route's first point, and the route's road surface -
        the raster the on-road test reads (see core.roads.Route.road_surface) -
        starts there, so a car dropped exactly on it has no road behind it: on a
        banked or sloping pin gravity alone slides it past that edge in a single
        step and the episode is reset before the car has done anything (see
        _off_road_steps). A little further along puts road on both sides of the
        car. A walked route keeps its opening whole (see _apply_route_skip), so it
        is advanced along rather than cut: the advance is the one _plan_walk_route
        worked out, which runs to the junction where the section the spawn pin sat
        on ends and the next one begins, and never goes back less than
        SPAWN_ROUTE_OFFSET_M from the route's start. The car's height is the
        route's at that point, since the advance can be a long way from the pin. A
        spawn with no route, or a route too short to step along, stays where it is."""
        route = self.rig.route
        if route is None:
            return spawn_pos
        offset = max(self._spawn_arc or 0.0, SPAWN_ROUTE_OFFSET_M)
        point = route.point_at(offset)
        if point is None:
            return spawn_pos
        return (float(point[0]), float(point[1]), float(point[2]))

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
        """Human mode: hand the car to the driver.

        No tcom Control is sent during the episode, so the game's own input
        (wheel/pedals/keyboard) drives the car. The rig read this car's steering
        wheel lock when it attached; the recorded steering axes are normalised
        by it. We zero all inputs (including releasing the parking brake a fresh
        spawn engages) so the car is drivable the moment the driver takes over.
        """
        self._steering_wheel_lock = self.rig.steering_wheel_lock
        # hand the car over in neutral: tcom vehicles spawn in neutral, and
        # the driver shifts for themselves
        r = self.ego._send(dict(type="Control", steering=0.0, throttle=0.0,
                                brake=0.0, parkingbrake=0.0, gear=0))
        r.recv("Controlled")
        # Run the physics at real time (1x) - see GameDriver.set_realtime
        self.driver.set_realtime()
        _dbg(f"reset: human mode ready (steering wheel lock="
             f"{self._steering_wheel_lock:g} deg, physics at real time)")

    def _gearbox_behavior(self):
        """The spawned car's gearbox behaviour as the game reports it ("arcade",
        "realistic", ...)."""
        return self.ego.queue_lua_command(
            "return controller.mainController and "
            "controller.mainController.gearboxBehavior or 'none'",
            response=True)

    def _keep_arcade_gearbox(self):
        """Put the car back on the arcade gearbox if the game switched it off,
        and report whether it is on arcade now.

        The built-in AI needs it: with a manual gearbox it never shifts, so an
        AI-driven car stays parked where it spawned. It comes off arcade twice -
        when the vehicle's lua controller finishes initializing after spawn, and
        again a second or two after the AI takes over - so AI mode re-applies it
        at reset and every AI_ARCADE_CHECK_STEPS steps afterwards.
        """
        if self._gearbox_behavior() == "arcade":
            return True
        self.ego.set_shift_mode("arcade")
        return self._gearbox_behavior() == "arcade"

    def _setup_ai_mode(self):
        """AI (synthetic) mode: get the spawned car ready for the game's built-in AI.

        Switches the gearbox to arcade (the AI shifts for itself) and runs the
        physics at real time, exactly like human mode, but leaves the AI off:
        setting its mode starts it driving at once, so the handover is a separate
        call at the very end of the reset (see :meth:`_start_ai`) and the
        episode's first observation is taken with the car still at the spawn. No
        tcom Control is sent at all (a Control can reset the arcade gearbox, and
        the AI sends its own inputs once it starts driving), so step() reads the
        applied action back from the electrics sensor and the collector records it
        as the episode's actions. In ``route`` mode (the default) the AI is handed
        the env's planned route to drive (_setup_ai_route); the other modes
        (random/span/traffic) make it wander the network.
        """
        # Run the physics at real time (1x) - see GameDriver.set_realtime
        self.driver.set_realtime()
        # the AI shifts for itself: arcade gearbox (the rig attached it in
        # realistic_manual, which is for a human or agent shifting)
        self._keep_arcade_gearbox()
        # No tcom Control at all in AI mode: a Control request can reset the
        # arcade gearbox (a gear request in arcade behavior switches it back
        # to realistic). The AI sends its own inputs (including releasing the
        # parking brake a fresh spawn engages) once it starts driving.
        # arcade has to be re-applied while the physics actually runs, since
        # that is when the game's own gearbox default comes back; it only counts
        # as set if it survives a second read a beat later (notebook 01 hit the
        # post-spawn revert). The AI switching the gearbox back to manual a
        # second or two after it takes over is caught by step()'s arcade check
        arcade = False
        for _ in range(6):
            arcade = self._keep_arcade_gearbox()
            time.sleep(0.4)
            if arcade and self._gearbox_behavior() == "arcade":
                break
        _dbg(f"reset: arcade gearbox {'set' if arcade else 'NOT set (reverted?)'}")

    def _start_ai(self):
        """Hand the car to the game's built-in AI, as the last thing a reset does.

        Setting the AI mode (or handing it the route line) makes it start driving
        immediately, since the game is already running freely in AI mode, so this
        has to come after every other part of the reset: handed over early, the
        car is already rolling by the time the episode begins.
        """
        ai = self.ego.ai
        if self._ai_speed is not None:
            ai.set_speed(self._ai_speed)
        ai.set_aggression(self._ai_aggression)
        if self._ai_mode_name == "route":
            self._setup_ai_route(ai)
        else:
            ai.set_mode(self._ai_mode_name)
        _dbg(f"reset: AI handed over (mode={self._ai_mode_name}, "
             f"speed={self._ai_speed}, aggression={self._ai_aggression})")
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
                    self._call_with_timeout(self._first_time_setup,
                                           self._setup_timeout())
                    _dbg("reset: first_time_setup done")
                if self._check_game_fd_budget():
                    continue
                try:
                    self._call_with_timeout(
                        self._reset_running_game, RESET_TIMEOUT, options)
                except _RoutePlanningFailed:
                    # the road network gave no route for this spawn: re-run the
                    # reset once - a fresh spawn pin and a refetched navigraph
                    # may succeed. A planning failure on the re-run is accepted
                    # where it happens (see _give_up_route), so the car is still
                    # spawned and the episode runs with no route: no centerline,
                    # NaN distance, never a fallback centerline
                    if self._route_rereset_pending:
                        raise RuntimeError(
                            "reset found no spawn to plan a route from") from None
                    self._route_rereset_pending = True
                    # make the re-run genuinely fresh: a new spawn pin
                    # (picked by the reset's _spawn_pose) and a refetched
                    # navigraph (consumed by _plan_route's first attempt)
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
        # steering is one [0, 1] value per direction (see
        # constants.steering_position_from_action): the larger axis is the one
        # applied, at its own value, so a pair with no winner leaves the wheel
        # centred. The resulting angle is sent to the game normalised by the
        # car's steering wheel lock, the convention tcom Control uses.
        lock = self._steering_wheel_lock or DEFAULT_STEERING_WHEEL_LOCK
        wheel_deg = steering_position_from_action(action[:STEERING_AXES], lock)
        steering = wheel_deg / lock
        # Absolute gear and throttle come off the same gear channels: one [0, 1]
        # value per allowed gear (reverse and 1st-4th), the max picks the gear, no
        # gear above GEAR_MIN means neutral, and the game clamps the result to the
        # car's range. The gears invalid at the current airspeed are masked out
        # (see gear_mask) before either is read, so the agent can't select them
        # (e.g. reverse while moving forward, or 4th at low speed) and a request
        # that selects no gear at all gets no throttle either: with the gearbox in
        # neutral there is nothing for the throttle to drive.
        airspeed_kph = float(np.linalg.norm(self.ego.state["vel"]) * 3.6)
        mask = gear_mask(airspeed_kph)
        throttle, brake, parkingbrake = pedals_from_action(action, mask)
        gear = action_to_gear(action[STEERING_AXES + 2:] * mask)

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

        if self.ai_mode and self._steps_since_reset % AI_ARCADE_CHECK_STEPS == 0:
            # the AI driver switches the gearbox back to realistic manual once it
            # settles, and with a manual gearbox it never shifts, so the car just
            # sits at the spawn: keep re-applying arcade (see _keep_arcade_gearbox)
            self._keep_arcade_gearbox()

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
        self._advance_route_sections()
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
        # full rolling window (it has stopped making forward progress), if it
        # has left the route entirely: no perpendicular through the car meets the
        # route, so there is no route left to drive (see Route.progress_on_route),
        # or - for an agent, not a human - if its reward has been under
        # REWARD_MIN_PER_STEP per step for a whole REWARD_WINDOW_SECONDS: the car
        # is idling or crawling rather than drifting, so the episode is cut and
        # - idle_spawn_chance of the time - the next one starts at a fresh
        # waypoint instead of where the car stalled
        no_progress = (len(self._dist_window) >= self._dist_window.maxlen
                       and self._dist_window_sum < PROGRESS_MIN_DISTANCE)
        off_route = self._off_route()
        low_reward = not self.human_mode and self._low_reward()
        truncated = ((self.ego.state["time"] - self._t0) > EPISODE_TIMEOUT
                     or no_progress or off_route or low_reward)
        if low_reward and self._change_spawn_on_idle():
            # the car is not driving here, so the last undamaged pose is not
            # worth respawning to: dropping the checkpoint makes the next reset
            # pick a waypoint (and plan a new route from it) instead of putting
            # the episode back in the same dead spot
            self._checkpoint = None
        if self.human_mode and (terminated or truncated) and not off_route:
            # not when the episode ended because the car left the route: resuming
            # there would end the next episode at its first step for the same
            # reason, so the next reset starts fresh at a waypoint instead
            self._save_resume_pose()
        info = self._get_info()
        info["reward_components"] = comps
        # the game's open-fd count (it leaks 2 per reset; the fd-budget check
        # in reset restarts the game past MAX_GAME_FDS)
        info["game_fds"] = self.driver.game_fd_count()
        if terminated:
            info["failure_reason"] = failure_reason
        if off_route:
            info["off_route"] = True
        if self._off_centerline():
            # the agent is outside the centerline corridor: the step's reward is
            # already faded to 0 and this step ends the episode
            info["off_centerline"] = True
        if low_reward:
            info["low_reward"] = True
        if self.free_driving:
            # the external driver (wheel/pedals or the built-in AI) drove the
            # car this tick: read the applied action back from the electrics
            # sensor (fresh after the tick)
            info["applied_action"] = self._read_human_action()
            info["applied_pedals"] = self._read_pedals()
        else:
            # the pedals this step actually commanded, after the mask and the
            # shift-hold rules: the raw action alone can ask for a gear that the
            # airspeed mask or the tie rule rejects, and decoding it would show a
            # throttle the car never received
            info["applied_pedals"] = [throttle, brake, parkingbrake]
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
