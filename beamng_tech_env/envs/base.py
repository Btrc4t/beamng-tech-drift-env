"""Shared gymnasium scaffolding for the BeamNG.tech drift environments.

``BeamNGBaseEnv`` holds everything the drive and replay environments have in
common: the action/observation spaces, the reward/failure bookkeeping, the
human-action reader, the game-hang recovery, and the thin delegates that expose
the underlying :class:`~beamng_tech_env.core.game.GameDriver` and
:class:`~beamng_tech_env.core.rig.VehicleRig` as env attributes (so existing
callers that poke at ``env.ego`` / ``env.beamng`` / ``env._poll_sensors`` keep
working).

Subclasses provide the parts that differ: how a step advances the simulation
(drive sends a tcom Control + explicit step; replay runs free and paces to the
physics tick) and how a vehicle is obtained (drive spawns one; replay attaches
to the vehicle a replay spawns).
"""
import math
import random
from collections import deque

import gymnasium as gym
import numpy as np
from beamngpy.logging import BNGDisconnectedError, BNGError, BNGValueError
from gymnasium import spaces

from beamng_tech_env.core.constants import (
    ALLOWED_GEARS,
    BEV_N,
    CENTERLINE_CORRIDOR,
    CHECKPOINT_DAMAGE,
    DAMAGE_LIMIT,
    DEFAULT_STEERING_WHEEL_LOCK,
    DISTANCE_REWARD_MAX_KMH,
    FIRST_SETUP_TIMEOUT,
    FPS,
    FPS_FACTOR,
    IDLE_SPAWN_CHANGE_CHANCE,
    MAX_GAME_FDS,
    OFFROAD_REWARD_MULT,
    OFFROAD_TERMINATION_STEPS,
    PROGRESS_WINDOW_SECONDS,
    RESET_TIMEOUT,
    REWARD_MIN_PER_STEP,
    REWARD_WINDOW_SECONDS,
    SETUP_TIMEOUT,
    SPAWN_DAMAGE_STEPS,
    SPAWN_GRACE_STEPS,
    STEERING_AXES,
    TCOM_PORT,
    TICK_DT,
    gear_to_action,
    steering_action_from_position,
    wheel_position_deg,
)
from beamng_tech_env.core.game import GameDriver, _dbg
from beamng_tech_env.core.obs import neutral_obs
from beamng_tech_env.core.reward import compute_reward
from beamng_tech_env.core.rig import VehicleRig


def make_action_space():
    """The drive action space: [steering, brake, parkingbrake, gears].

    Steering is one [0, 1] value per direction (see
    constants.steering_position_from_action): the larger axis is the one applied,
    at its own value, so equal values leave the wheel centred. The gears are one
    [0, 1] value per allowed gear (reverse,
    1st-4th); the gear with the max value is selected, and all zeros means
    neutral (see constants.action_to_gear). That same gear value is the throttle
    once it reaches GEAR_ENGAGE, with the band [GEAR_ENGAGE, 1.0] spanning the
    whole throttle range (see constants.gear_value_to_throttle); below it the gear
    is still requested but its throttle is shut. There is no separate throttle
    pedal (see constants.pedals_from_action). The brake and the parking brake are their own
    pedals, and the env applies only the pedal that wins: the gear's throttle only
    gets through if it beats the brake, and the parking brake only if the throttle
    does not overpower it. Shared by the live env and the remote client
    (envs/remote.py) so the two always agree on the action layout.
    """
    n_gears = len(ALLOWED_GEARS)
    low = np.concatenate([np.zeros(STEERING_AXES, dtype=np.float32),
                          np.zeros(2, dtype=np.float32),
                          np.zeros(n_gears, dtype=np.float32)])
    high = np.concatenate([np.ones(STEERING_AXES, dtype=np.float32),
                           np.ones(2, dtype=np.float32),
                           np.ones(n_gears, dtype=np.float32)])
    return spaces.Box(low=low, high=high, dtype=np.float32)


def make_observation_space():
    """The drive observation space: one Dict, one key per sensor channel.

    Every value is a float already normalized into a bounded range (the BEV
    grids are the exception: uint8 / float32 images). Shared by the live env
    and the remote client (envs/remote.py) so the two always agree.
    """
    return spaces.Dict({
        "rpm":         spaces.Box(low=0.0,             high=1.0,            shape=(1,),           dtype=np.float32),
        "imu_acc":     spaces.Box(low=-1.0,            high=1.0,            shape=(3,),           dtype=np.float32),
        "imu_angvel":  spaces.Box(low=-1.0,            high=1.0,            shape=(3,),           dtype=np.float32),
        "drift_angle": spaces.Box(low=-1.0,            high=1.0,            shape=(1,),           dtype=np.float32),
        "airspeed":    spaces.Box(low=0.0,             high=1.0,            shape=(1,),           dtype=np.float32),
        "is_shifting": spaces.Box(low=0.0,             high=1.0,            shape=(1,),           dtype=np.float32),
        "gear":        spaces.Box(low=0.0,             high=1.0,            shape=(1,),           dtype=np.float32),
        "ffb":         spaces.Box(low=-1.0,            high=1.0,            shape=(1,),           dtype=np.float32),
        "steering":    spaces.Box(low=-1.0,            high=1.0,            shape=(1,),           dtype=np.float32),
        "bev":         spaces.Box(low=0,               high=255,            shape=(1, BEV_N, BEV_N), dtype=np.uint8),
    })


class BeamNGBaseEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": FPS * FPS_FACTOR}

    def __init__(self, render_mode=None, human_mode=False, ai_mode=False,
                 host="localhost", tcom_port=TCOM_PORT, launch=True,
                 distance_cap_kmh=None, idle_spawn_chance=None,
                 off_road_termination=True, off_road_mult=None):
        self.human_mode = human_mode
        # AI (synthetic) mode: the game's built-in AI drives the car instead
        # of a human or an agent (see the drive env's _setup_ai_mode)
        self.ai_mode = ai_mode
        # True for the replay env, where the car is driven by a recorded .rpl
        # rather than by the policy being trained (see agent_driven)
        self.is_replay = False
        # steering wheel lock (deg) of the current car, used to turn a wheel
        # angle (electrics.steering) into the normalised value tcom Control
        # expects; the rig reads it from the game when it attaches
        self._steering_wheel_lock = DEFAULT_STEERING_WHEEL_LOCK
        # the reusable building blocks: the game driver and the vehicle rig
        self.driver = GameDriver(host=host, tcom_port=tcom_port, launch=launch)
        self.rig = VehicleRig()
        # the vehicle this env tracks (spawned for drive, discovered for
        # replay); None until the first reset
        self.ego = None
        # the spawn descriptor for the last reset (road pin / replay file)
        self.key = ""

        self.action_space = make_action_space()
        self.observation_space = make_observation_space()
        # ceiling on the route-progress reward of one step: the metres the car
        # covers in a tick at this speed (0 = no ceiling). None keeps the
        # DISTANCE_REWARD_MAX_KMH default, so a run can raise, lower or drop the
        # speed the distance term pays for (see core.reward.compute_reward).
        self.distance_cap_kmh = (DISTANCE_REWARD_MAX_KMH if distance_cap_kmh is None
                                 else float(distance_cap_kmh))
        self._distance_cap = (None if self.distance_cap_kmh <= 0.0
                              else self.distance_cap_kmh / 3.6 * TICK_DT)
        # how often an episode cut by the reward floor gives up its respawn pose
        # and so starts on a fresh pin of the road network (see
        # _change_spawn_on_idle)
        self.idle_spawn_chance = (IDLE_SPAWN_CHANGE_CHANCE if idle_spawn_chance is None
                                  else min(1.0, max(0.0, float(idle_spawn_chance))))
        # whether an agent-driven episode ends as a failure once the car has been
        # off the road it is meant to drive for OFFROAD_TERMINATION_STEPS steps in
        # a row (see _off_road). Off, the car keeps driving after it leaves the
        # road band: only the reward's off-road penalty still applies to those
        # steps, and the episode still ends on damage, the route or reward timeouts
        self.off_road_termination = bool(off_road_termination)
        # what an off-road step keeps of its driving reward: OFFROAD_REWARD_MULT
        # (0, nothing) by default, raised here it keeps part of the driving a step
        # did off the road (see core.reward.compute_reward). A crash is charged
        # whatever this says
        self.off_road_mult = (OFFROAD_REWARD_MULT if off_road_mult is None
                             else min(1.0, max(0.0, float(off_road_mult))))

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        # relevant information for a previous frame, for reward calculation
        self.previous = dict(
            speed=0.0,
            score=0.0,
            damage=0.0,
            distance=0.0,
            centerline_dist=float("nan"),
            ideal_speed=float("nan"),
            route_progress=float("nan"),
            attack_angle=float("nan"),
            on_road=None,
            reversing=False,
            throttle=None,
            gear=None,
        )

        # relevant information for a current frame, for reward calculation
        self.current = dict(
            speed=0.0,
            score=0.0,
            damage=0.0,
            distance=0.0,
            centerline_dist=float("nan"),
            ideal_speed=float("nan"),
            route_progress=float("nan"),
            attack_angle=float("nan"),
            on_road=None,
            reversing=False,
            throttle=None,
            gear=None,
        )

        # running total of the self-computed drift score for the episode
        self._score_total = 0.0
        # simulation time at the last reset, for the episode timeout
        self._t0 = 0.0
        # sim time of the last completed step, for the stale-read check
        self._last_step_time = 0.0
        # info dict from the last completed step (read by the reward-components callback)
        self._last_info = {}
        # bird's-eye view at the last reset (read by the callback to log the
        # episode start state)
        self._reset_bev = None
        # BEV of the last step (read by the callback for the crash image when
        # the env is wrapped and the observation no longer carries the BEV)
        self._last_bev = None
        # spawn point of the last reset (pos + where it came from), read by the
        # callback to log where each episode started
        self._reset_pos = None
        self._reset_spawn = ""
        # previous position, for the per-step distance reward
        self._prev_pos = None
        # rolling window of per-step distances, for the progress timeout
        self._dist_window = deque(maxlen=int(PROGRESS_WINDOW_SECONDS * FPS))
        self._dist_window_sum = 0.0
        # rolling window of per-step rewards, for the reward-floor truncation
        # (see REWARD_MIN_PER_STEP)
        self._reward_window = deque(maxlen=int(REWARD_WINDOW_SECONDS * FPS))
        self._reward_window_sum = 0.0
        # the car's arc length along the route as of the last step: the route
        # progress and the attack angle are measured against the stretch of the
        # route the car is on (see Route.progress_on_route's near_s)
        self._progress_s = 0.0
        # last undamaged (pos, quat) checkpoint; persists across episodes
        self._checkpoint = None
        # human mode: the pose to resume from on the next reset, saved when an
        # episode ends (crash or termination); None until the first end
        self._resume_pose = None
        # steps since the last reset (spawn), for the spawn damage check
        self._steps_since_reset = 0
        # consecutive steps the car has been off the road it is meant to drive,
        # for the off-road termination (see OFFROAD_TERMINATION_STEPS)
        self._off_road_steps = 0
        # last step's is_shifting flag and the last gear we sent; while the
        # gearbox is mid-shift the game needs a quiet period (no throttle, no
        # new gear request) to complete the shift, so step() holds these
        self._last_is_shifting = False
        self._last_requested_gear = 0
        # edge-triggered gear sending: the last gear actually sent and when
        self._last_sent_gear = 0
        self._last_sent_time = 0.0
        # steps left to keep the gear engaged after an agent action shifted
        # the gearbox (see MIN_STEPS_ENGAGED); new requests are ignored while
        # this is above zero
        self._gear_engaged_steps = 0
        # stalled-engine recovery: True while the starter is engaged (see
        # _recover_stalled_engine in the drive env)
        self._engine_cranking = False

    # -- driver / rig access (compat + convenience) -------------------------
    @property
    def free_driving(self):
        """True when the car is driven by an external driver (a human or the
        game's built-in AI): no tcom Control is sent, the game runs free at
        real time, and the applied action is read back from the electrics
        sensor each step."""
        return self.human_mode or self.ai_mode

    @property
    def agent_driven(self):
        """True when the policy under training is the one driving: neither a
        human, the game's AI, nor a recorded replay. Only such episodes are held
        to the centerline corridor (see _off_centerline)."""
        return not self.free_driving and not self.is_replay

    @property
    def beamng(self):
        return self.driver.beamng

    @property
    def scenario(self):
        return self.driver.scenario

    @property
    def waypoints(self):
        """The level's scenario waypoints. Episodes no longer start from them
        (they are dropped on pins of the road network), so these remain only the
        spawn fallback when the road network cannot be fetched."""
        return self.driver.waypoints

    @property
    def window(self):
        return self.driver.window

    @property
    def _imu_acc(self):
        return self.rig._imu_acc

    @_imu_acc.setter
    def _imu_acc(self, value):
        self.rig._imu_acc = value

    @property
    def _imu_angvel(self):
        return self.rig._imu_angvel

    @_imu_angvel.setter
    def _imu_angvel(self, value):
        self.rig._imu_angvel = value

    def _call_with_timeout(self, func, timeout, *args, **kwargs):
        return self.driver.call_with_timeout(func, timeout, *args, **kwargs)

    def _poll_sensors(self):
        return self.rig.poll_sensors()

    def _get_obs(self):
        return self.rig.get_obs()

    def _poll_lidar_points(self):
        return self.rig.poll_lidar_points()

    def _send_sensor_request(self):
        return self.rig.send_sensor_request()

    def _recv_sensor_data(self):
        return self.rig.recv_sensor_data()

    def _derive_imu(self, state):
        return self.rig.update_imu(state)

    # -- reward / failure (shared by drive and replay) ----------------------
    def _update_reward_state(self):
        """Update the reward bookkeeping from fresh sensor data. Called in
        step() before _compute_reward, so the reward reflects the tick that
        just ran."""
        from beamng_tech_env.core.obs import drift_from_state
        drift = drift_from_state(self.ego.state)
        self.current["speed"] = drift["airSpeed"]
        # moving backwards (the velocity has a backward component), scales the
        # reward down (see compute_reward)
        self.current["reversing"] = drift["reversing"]
        self._score_total += drift["scoreAdded"]
        self.current["score"] = self._score_total
        dmg = self.ego.sensors["damage"]
        if isinstance(dmg, dict):
            self.current["damage"] = dmg.get("damage", 0.0)
        else:
            self.current["damage"] = 0.0
        # distance traveled this step (m), rewarded instead of raw speed
        pos = np.asarray(self.ego.state["pos"], float)
        self.current["distance"] = (float(np.linalg.norm(pos - self._prev_pos))
                                    if self._prev_pos is not None else 0.0)
        self._prev_pos = pos
        # arc length (m) along the route, measured at the point where the line
        # through the car perpendicular to the route meets it (the progress
        # potential for the signed distance reward): it increases monotonically
        # while the car drives forward on the route, unlike the distance to the
        # nearest gate (which oscillates per gate). NaN when there is no route,
        # and also when that perpendicular meets no part of the route - the car
        # is past either end of it or outside the corridor - which means the
        # step has no route progress to reward (see compute_reward's off_route).
        # The search is anchored on the previous step's progress: a step moves
        # the car a couple of metres, so its progress has to be near the last
        # one, and a route that passes close to a part of itself further along
        # would otherwise put the car a kilometre into its own route
        progress = self.rig.route_progress_on_route(near_s=self._progress_s)
        self.current["route_progress"] = progress
        if not math.isnan(progress):
            self._progress_s = progress
        # distance to the road centerline (m), for the on-road determination
        # (fast track) and the debug window; NaN when there is no road nearby
        # (off-road) or the navigraph is missing. It is measured against the
        # stretch of route the car is on, so a route that comes back near ground
        # it has already driven, or near ground it reaches much later, is not
        # mistaken for the line the car is following
        self.current["centerline_dist"] = self.rig.road_centerline_dist(progress)
        # attack angle (deg) on the route centerline: while the car reverses its
        # reward is the drop in this angle's magnitude (see reward.compute_reward)
        # - measured against the stretch of route the car is on
        self.current["attack_angle"] = self.rig.route_attack_angle(
            s=None if math.isnan(progress) else progress)
        # the speed the route asks for at this pose (core.roads.Route.ideal_speed):
        # the cornering speed of the tightest bend within a lookahead that grows
        # with speed, so the step can be paid for matching it (see compute_reward).
        # NaN when there is no route, which means there is no speed to match
        self.current["ideal_speed"] = self.rig.ideal_speed(
            self.current["speed"], None if math.isnan(progress) else progress)
        # on-road determination: the car's position against the road the route
        # runs on - the route centerline widened to the road's edges and
        # rasterized (see core.roads.Route.road_surface), not a distance from
        # the centerline
        self.current["on_road"] = self.rig.on_road()
        # how long the car has been off the road in a row: the count is only
        # raised by a definite "off the road" reading, and a read that fails
        # (None) or puts the car back on the road clears it
        self._off_road_steps = (self._off_road_steps + 1
                               if self.current["on_road"] is False else 0)
        # the pedal and the gear this tick, for the driving bonus: a gear selected
        # with the throttle open is driving whatever its speed (see
        # core.reward.driving_bonus)
        self.current["throttle"], self.current["gear"] = self._read_drive_inputs()
        # rolling distance window for the progress timeout: evict the oldest
        # sample once the window is full, then add the current step's distance
        if len(self._dist_window) == self._dist_window.maxlen:
            self._dist_window_sum -= self._dist_window[0]
        self._dist_window.append(self.current["distance"])
        self._dist_window_sum += self.current["distance"]
        # spawn verification: damage in the first steps after a spawn means
        # the saved spawn point is bad (the car hit something right after
        # spawning), so invalidate it - the next reset drops the car on a fresh
        # pin. A pose
        # off the route is invalidated the same way: respawning there would end
        # the next episode at its first step, since it is already off the route
        self._steps_since_reset += 1
        # a pose outside the centerline corridor is no good to respawn into
        # either: the next episode would end at its first step for the same
        # reason this one did
        off_route = self._off_route()
        off_centerline = self._off_centerline()
        off_road = self._off_road()
        if ((self._steps_since_reset <= SPAWN_DAMAGE_STEPS
                and self.current["damage"] > 0.0)
                or off_route or off_centerline or off_road):
            self._checkpoint = None
            self._resume_pose = None
        # checkpoint: remember the last undamaged pose so reset can respawn there
        if (self.current["damage"] < CHECKPOINT_DAMAGE and not off_route
                and not off_centerline and not off_road):
            if pos[2] < 1.0:
                # the car fell into the water: don't respawn here, drop the
                # saved spawn (None makes reset pick a fresh pin)
                self._checkpoint = None
            else:
                # save the pose as-is: the reset re-orients it to face along the
                # route's first stretch of centerline, because the route (and the
                # direction to face) is only known at reset time (see
                # BeamNGTechEnv._orient_to_route)
                self._checkpoint = (tuple(self.ego.state["pos"]),
                                    tuple(self.ego.state["rotation"]))

    def _check_failure(self):
        """Return (failed: bool, reason: str) from the Damage sensor poll."""
        dmg = self.ego.sensors["damage"]
        if not isinstance(dmg, dict):
            return False, ""
        overall = dmg.get("damage", 0.0)
        tire_flat = dmg.get("lowpressure")

        if overall > DAMAGE_LIMIT:
            return True, f"damage={overall:.3f}"
        if tire_flat:
            return True, f"tire flat (lowpressure={tire_flat})"
        if self._off_centerline():
            return True, (f"off the route centerline "
                          f"({self.current['centerline_dist']:.1f} m)")
        if self.off_road_termination and self._off_road():
            return True, (f"off the road for {self._off_road_steps} steps")
        return False, ""

    def _off_route(self):
        """True when the car has left the route it was given: a route exists,
        but no perpendicular through the car meets it (see
        ``Route.progress_on_route``), so this step has no route progress to
        credit and the episode is truncated there."""
        return self.rig.route is not None and math.isnan(self.current["route_progress"])

    def _off_centerline(self):
        """True when an agent-driven car has drifted outside the centerline
        corridor (CENTERLINE_CORRIDOR metres from the route's centerline): it is
        no longer driving along the route it was given, so the episode ends there
        and the reward fades to nothing on the way out (see
        ``reward.corridor_factor``). Human and built-in-AI runs are not held to
        it - a recording that swings wide of the planned route is still a usable
        recording - and a car with no route, or with no navigraph to measure the
        distance against, cannot be off a line that does not exist."""
        if not self.agent_driven or self.rig.route is None:
            return False
        dist = self.current["centerline_dist"]
        return not math.isnan(dist) and dist > CENTERLINE_CORRIDOR

    def _off_road(self) -> bool:
        """True when an agent-driven car has been off the road it is meant to
        drive (``rig.on_road()``: the route's road surface, or any nearby road
        when there is no route) for OFFROAD_TERMINATION_STEPS steps in a row.
        The car is no longer driving on a road, so the episode ends there unless
        the env was built with ``off_road_termination=False``, which keeps this
        measurement (the reward's off-road penalty and the respawn-pose rules
        still use it) but lets the episode run on. Human and built-in-AI runs are
        not held to it, the same way they are exempt from the centerline corridor:
        a recording that dips off the road is still a recording, and a step whose
        read failed (``None``) never counts as off-road.
        """
        return (self.agent_driven
                and self._off_road_steps >= OFFROAD_TERMINATION_STEPS)

    def _low_reward(self) -> bool:
        """True when the mean reward per step over the whole rolling window is
        below REWARD_MIN_PER_STEP: the car has earned nothing worth training on
        for that long (idling, crawling, spinning in place). False while the
        window is still filling, so a freshly spawned episode always gets its
        first window before it can be cut."""
        if len(self._reward_window) < self._reward_window.maxlen:
            return False
        return (self._reward_window_sum
                < REWARD_MIN_PER_STEP * self._reward_window.maxlen)

    def _change_spawn_on_idle(self) -> bool:
        """Whether an episode cut by the reward floor loses its respawn pose.

        The car has been idling where it stopped, so that pose is not always
        worth putting the next episode back into - but only
        ``idle_spawn_chance`` of the time. False keeps the checkpoint, so the
        next reset respawns where the episode ended instead of teleporting to a
        new pin on the road network.
        """
        return random.random() < self.idle_spawn_chance

    def _compute_reward(self):
        """Return (total, components_dict). All values are floats.

        The step total is floored at 0.0 for the first SPAWN_GRACE_STEPS steps
        of an episode, so an episode can never open on a loss (see the spawn
        grace note in core.constants).
        """
        # signed change in the arc-length progress along the route this step
        # (positive when the car advances forward along it); the progress is
        # monotonic while the car stays on the route, so driving forward
        # always rewards (the old distance-to-nearest-gate potential
        # oscillated per gate and read as negative while the car moved away
        # from the gate it had just passed); NaN on either side (no route, or
        # no perpendicular onto the route) -> 0.0
        prev_prog = self.previous["route_progress"]
        curr_prog = self.current["route_progress"]
        if math.isnan(prev_prog) or math.isnan(curr_prog):
            wp_delta = 0.0
        else:
            wp_delta = curr_prog - prev_prog
        # the car is off the route when a route exists but no perpendicular
        # through it meets the route: it has no route progress to credit, so
        # the step earns nothing but the damage penalty (see compute_reward).
        # Only the current step decides - self.previous is seeded with NaN at
        # reset, and a step that returns to the route is on it again
        off_route = self._off_route()
        # the attack angle's magnitude closing on the centerline: positive when
        # the car rotates back toward the route, negative when it swings further
        # away. This is the reversing reward; NaN on either side (no route) -> 0.0
        prev_angle = self.previous["attack_angle"]
        curr_angle = self.current["attack_angle"]
        if math.isnan(prev_angle) or math.isnan(curr_angle):
            attack_delta = 0.0
        else:
            attack_delta = abs(prev_angle) - abs(curr_angle)
        # off-road: the on_road determination is False (None = unknown, e.g.
        # no navigraph, counts as on-road); reversing: the drift data
        total, comps = compute_reward(
            self.current["distance"],
            self.current["score"] - self.previous["score"],
            self.current["damage"] - self.previous["damage"],
            wp_delta,
            offroad=self.current["on_road"] is False,
            reversing=self.current["reversing"],
            attack_delta=attack_delta,
            off_route=off_route,
            distance_cap=self._distance_cap,
            offroad_mult=self.off_road_mult,
            centerline_dist=self.current["centerline_dist"],
            airspeed=self.current["speed"],
            ideal_speed=self.current["ideal_speed"],
            throttle=self.current["throttle"],
            gear=self.current["gear"])
        # spawn grace: the route progress jitters as the game settles the car
        # into the spawn pose, so the first steps can read negative without the
        # car having done anything wrong. Flooring them keeps an episode from
        # opening on a loss, which would otherwise drag the reward-floor window
        # and cut a fresh episode before it has a chance to drive
        # _update_reward_state counts the step just run, so 0 means no step has
        # happened since the reset yet and there is nothing to floor
        comps["spawn_grace"] = 0 < self._steps_since_reset <= SPAWN_GRACE_STEPS
        if comps["spawn_grace"] and total < 0.0:
            total = 0.0
        # copy, not a reference: _update_reward_state mutates self.current in
        # place, so a reference would make every delta zero after the first step
        self.previous = dict(self.current)
        # keep the rolling reward window: evict the oldest sample once the
        # window is full, then add this step's total
        if len(self._reward_window) == self._reward_window.maxlen:
            self._reward_window_sum -= self._reward_window[0]
        self._reward_window.append(total)
        self._reward_window_sum += total
        return total, comps

    def _read_wheel_deg(self) -> float:
        """The steering wheel position (deg) the car is at, in the steering
        action's convention (negative = left, positive = right), clamped to
        the wheel lock. The electrics sensor reports the wheel angle negated
        relative to the steering input, so it is flipped back here (see
        constants.wheel_position_deg). Returns 0.0 when the sensor has no
        steering field."""
        try:
            value = self.ego.sensors["electrics"].get("steering")
        except (KeyError, TypeError, AttributeError):
            return 0.0
        return float(np.clip(wheel_position_deg(value), -self._steering_wheel_lock,
                             self._steering_wheel_lock))

    def _read_pedals(self):
        """The pedals the car actually received this tick: ``(throttle, brake,
        parking brake)``, each 0..1, straight from the electrics sensor.

        The ``*_input`` fields are the driver's pedal positions; the applied
        values carry a non-zero baseline (``brake`` idles at ~0.3), so they are
        not what a driver asked for. In human and AI mode nothing is sent to the
        game, so this is the only record of how the car was driven - and it is
        finer than the action vector, which has no throttle pedal: the gear
        channel carries the throttle, only over its engaged band (see
        constants.gear_value_to_throttle), so a raw pedal is a finer reading than
        the action can express.
        """
        e = self.ego.sensors["electrics"]
        return np.array([
            float(np.clip(e.get("throttle_input", 0.0), 0.0, 1.0)),
            float(np.clip(e.get("brake_input", 0.0), 0.0, 1.0)),
            float(np.clip(e.get("parkingbrake_input", 0.0), 0.0, 1.0)),
        ], dtype=np.float32)

    def _read_drive_inputs(self):
        """The throttle and the gearbox the car has this tick: ``(throttle, gear)``.

        The pedal is 0..1 and the gear is the absolute one (-1 reverse, 0 neutral,
        1.. forward), so the reward can tell a car that is being driven from one
        sitting in neutral (see core.reward.driving_bonus). Anything the electrics
        sensor does not report is None rather than 0.0, so a recording without
        electrics is never read as driving.
        """
        # the sensor map is indexed, not a dict: beamngpy's Sensors has no .get,
        # so a missing sensor raises here rather than returning None
        try:
            e = self.ego.sensors["electrics"]
        except (KeyError, TypeError):
            return None, None
        if not isinstance(e, dict):
            return None, None
        throttle = e.get("throttle_input")
        gear = e.get("gear")
        return (None if throttle is None else float(np.clip(throttle, 0.0, 1.0)),
                None if gear is None else int(round(float(gear))))

    def _read_human_action(self):
        """Reconstruct the applied action from the electrics sensor.

        The steering pair encodes the wheel position the driver actually has
        (``_read_wheel_deg``, which flips the electrics angle back into the
        action's convention) as a fraction of that car's wheel lock on the axis
        of its direction (see steering_action_from_position). Throttle
        and brake are read from the ``*_input`` fields (the actual pedal input,
        each 0..1) rather than the applied values, which carry a non-zero
        baseline (e.g. ``brake`` idles at ~0.3); the brake becomes the action's
        brake pedal and the throttle is carried by the gear the driver is in
        (see constants.pedals_from_action). The gear is one [0, 1] value per
        allowed gear, encoding the absolute gear the driver selected via
        ``gear_to_action`` (the nearest allowed gear) with the recorded throttle
        mapped onto the gear channel's engaged band, so reading the action back
        recovers the throttle the driver actually used.
        """
        e = self.ego.sensors["electrics"]
        steering = steering_action_from_position(self._read_wheel_deg(),
                                                self._steering_wheel_lock)
        throttle, brake, parkingbrake = self._read_pedals()
        gear = int(round(float(e.get("gear", 0))))
        return np.concatenate([
            steering,
            np.array([
                float(np.clip(brake, 0.0, 1.0)),
                float(np.clip(parkingbrake, 0.0, 1.0)),
            ], dtype=np.float32),
            gear_to_action(gear, throttle),
        ])

    def _get_info(self):
        return {}

    # -- recovery (shared) --------------------------------------------------
    def _setup_timeout(self):
        """How long this env's first setup may take.

        A game that is already connected just re-loads the scenario (tens of
        seconds), but a setup that has to launch the game and load the map cold
        can run for several minutes. Treating that as a wedge kills a healthy
        game and relaunches it, which is what makes a test run start BeamNG over
        and over.
        """
        if self.driver.beamng is not None:
            return SETUP_TIMEOUT
        return FIRST_SETUP_TIMEOUT

    def _recover_from_hang(self, err):
        """The game stopped answering tcom (or the ego was lost): clear the
        env's vehicle/rig and force a full re-setup on the next reset, so the
        env reconnects (if needed) and re-spawns its ego.

        Resetting ``driver.window`` to None is what makes the next reset re-run
        ``_first_time_setup`` (reconnect + re-spawn). Without it, a lost ego
        (e.g. one despawned by another env sharing the same game) would leave
        the env stuck: it would skip ``_first_time_setup`` and then fail in
        ``_reset_running_game`` with a None/despawned ego.
        """
        self.driver.recover_from_hang(err)
        self.ego = None
        self.rig.reset()
        self.driver.window = None

    def _recover_and_end_episode(self, err):
        """A step wedged the game: kill and relaunch it, then end the episode.

        If the relaunch itself wedges, return a neutral observation and let
        the next reset() try again; each attempt counts toward
        MAX_HANG_RECOVERIES, so a systemic problem still crashes training.
        """
        self._recover_from_hang(err)
        try:
            # rebuild the game and get a vehicle + rig the same way a normal
            # reset would (drive re-spawns the ego; replay plays the replay and
            # attaches to the recorded vehicle)
            self._call_with_timeout(self._first_time_setup, self._setup_timeout())
            self._call_with_timeout(self._reset_running_game, RESET_TIMEOUT, None)
            self.rig.reset_imu_state()
            self._last_step_time = self.ego.state["time"]
            self._score_total = 0.0
            self._t0 = self.ego.state["time"]
            _dbg("recover: fresh game ready, ending episode")
            return self.rig.get_obs(), 0.0, False, True, self._get_info()
        except (OSError, BNGError, BNGDisconnectedError, BNGValueError,
                TimeoutError) as err2:
            self._recover_from_hang(err2)
            _dbg("recover: relaunch also failed, ending episode with neutral obs")
            return self._neutral_obs(), 0.0, False, True, self._get_info()

    def _check_game_fd_budget(self):
        """Restart the game if its open-fd count is past MAX_GAME_FDS.

        The game leaks 2 shm fds per LiDAR lifecycle (see
        GameDriver.game_fd_count); past ~1024 its tcom select() dies. Returns
        True if the game was restarted (the caller must retry the reset).
        Only applies to a game we launched (we own the process and can
        restart it); a game we only connected to has its fd budget owned by
        whoever launched it, so we leave it alone.
        """
        if not self.driver.owns_process:
            return False
        fds = self.driver.game_fd_count()
        if fds is not None and fds > MAX_GAME_FDS:
            _dbg(f"reset: game fd count {fds} > {MAX_GAME_FDS}; restarting game")
            self._recover_from_hang(RuntimeError(f"game fd count {fds}"))
            return True
        return False

    # -- reset helpers (shared) ---------------------------------------------
    def _finish_reset(self):
        self.rig.reset_imu_state()
        self._last_is_shifting = False
        self._last_requested_gear = 0
        self._last_sent_gear = 0
        self._last_sent_time = self.ego.state["time"]
        self._gear_engaged_steps = 0
        self._last_step_time = self.ego.state["time"]
        self._engine_cranking = False
        # anchor the distance baseline to the spawn pose so the first step's
        # distance is measured from the respawn point, not the prior episode
        self._prev_pos = np.asarray(self.ego.state["pos"], float)
        # reset the progress window for the new episode
        self._dist_window.clear()
        self._dist_window_sum = 0.0
        # the reward window starts empty too: a new episode is not judged by
        # the steps of the one that just ended
        self._reward_window.clear()
        self._reward_window_sum = 0.0
        # the episode starts at the route's beginning: the spawn pose is on the
        # route's first point (see BeamNGTechEnv._apply_route_skip/_orient_to_route)
        self._progress_s = 0.0
        # reset the spawn damage counter for the new episode
        self._steps_since_reset = 0
        # so does the off-road streak: the new episode starts on the road
        self._off_road_steps = 0

        obs = self.rig.get_obs()
        # keep the reset bird's-eye view so the callback can log the start state;
        # a road-as-geometry env carries no raster, so there may be none
        self._reset_bev = obs.get("bev")
        # keep the full reset observation so the callback can also log the
        # numeric spawn channels (rpm/gear/airspeed/...) next to the BEV image
        self._reset_obs = obs
        # keep the spawn point (fixed for the episode; _prev_pos moves each step)
        self._reset_pos = np.asarray(self.ego.state["pos"], float)
        # anchor the episode clock and score to the freshly spawned car
        self._score_total = 0.0
        self._t0 = self.ego.state["time"]
        info = self._get_info()
        # the spawn descriptor (where the car was dropped, replay file for replay)
        info["spawn"] = self.key
        # the route's world geometry (centerline / waypoints / gate_s) travels
        # with the reset info: a collector that cannot reach the rig (the
        # remote client, whose route channels the host computed) still records
        # the route the episode is driven on (see data.collector)
        info["route_geometry"] = self.rig.route_geometry()
        _dbg("reset: done")
        return obs, info

    def _neutral_obs(self):
        return neutral_obs()

    def close(self):
        # Tear down the rig before dropping the connection: the beamngpy
        # LiDAR's shared memory is unlinked here (CloseLidar needs the
        # connection alive). Without this, a connected (not owned) game keeps
        # an open LiDAR shmem for every closed env, and the game slows down in
        # proportion.
        self.rig.remove_lidar()
        self.driver.close()
