"""A sensor suite attached to a single vehicle, by handle.

``VehicleRig`` is the reusable "attach sensors to a vehicle and read its
observation" building block. It does not care *how* the vehicle got there: the
drive environment spawns it, the replay environment discovers an already
running one. Given a ``beamngpy.Vehicle`` handle it attaches the electrics,
damage and LiDAR sensors, polls them (blocking or pipelined), derives the IMU
from State snapshots, and builds the shared observation dict.
"""

import numpy as np
from beamngpy.sensors import Damage, Electrics, Lidar

from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    ANGLE_MAX,
    BEV_N,
    CAR_Z_HI,
    CAR_Z_LO,
    DEFAULT_STEERING_WHEEL_LOCK,
    LIDAR_DENSITY,
    LIDAR_HZ,
    LIDAR_MAX_DIST,
    LIDAR_RES_V,
    LIDAR_V_ANGLE,
    MAX_GEAR,
    ROAD_BEV_Z_TOL,
    ROUTE_PROGRESS_MAX_DIST,
    SPINE_DRAW_STEP_M,
    TURN_AHEAD_M,
    wheel_position_deg,
)
from beamng_tech_env.core.obs import (
    bev_rotation_angle,
    bev_to_obs,
    car_bev_rotation,
    car_body_box,
    car_rotation,
    derive_imu,
    draw_route_corridor,
    drift_from_state,
    lidar_bev,
    state_snapshot,
    wheel_plane_normal,
)
from beamng_tech_env.core.roads import (
    car_grid_axes,
    get_navigraph,
)
from beamng_tech_env.core.world import (
    box_extents,
    box_world_corners,
    build_spine,
    ego_local_corners,
    fetch_ego_corners,
    ground_base,
    ground_point,
    road_sides,
)

# The virtual steering wheel the rig installs on every car it attaches to in
# non-human mode. The game's own virtual wheel (lua/vehicle/hydros.lua) turns the
# steering input into a torque on a simulated wheel and integrates that torque
# into the wheel angle, which is what a human arm does but makes a commanded
# ratio wind the wheel up to full lock. The angle function below replaces that
# integration with the commanded ratio, so the wheel position follows the command
# while the wheel still exists: the FFB force (read back as hydros.forceAtDriver)
# is computed exactly as it would be for a real wheel. The force-sending function
# is a no-op because there is no hardware to push back on, and the wheel angle is
# set, not torque-driven.
VIRTUAL_WHEEL_LUA = (
    "hydros.enableVirtualWheel(true, "
    "function() return math.min(1, math.max(-1, input.state.steering.val or 0)) end, "
    "function() end)"
)

# the (virtual) steering-wheel force (hydros.forceAtDriverNorm, see read_ffb)
# and the 4 wheel-hub positions (the local road surface the wheels sit on), in
# one lua chunk: "ffb" or "ffb;x,y,z,...,x,y,z" (12 wheel coords, 4 wheels x 3,
# in the car's local frame); the wheel part is omitted when a wheel is missing.
# The wheels are 0-indexed in v.data.wheels and each wheel's hub is the node
# w[i].node1 (its position is v.data.nodes[id].pos). The wheel-plane normal
# (the BEV's up axis, see VehicleRig._bev_up) is derived from the wheel part.
FFB_WHEEL_LUA = (
    "local ffb = 0\n"
    "if hydros and hydros.forceAtDriverNorm then\n"
    "  ffb = hydros.forceAtDriverNorm\n"
    "end\n"
    "local w = v.data.wheels\n"
    "local p = nil\n"
    "if w then\n"
    "  p = {}\n"
    "  for i = 0, 3 do\n"
    "    local n = v.data.nodes[w[i].node1]\n"
    "    if not n or not n.pos then p = nil break end\n"
    "    p[#p+1] = n.pos.x\n"
    "    p[#p+1] = n.pos.y\n"
    "    p[#p+1] = n.pos.z\n"
    "  end\n"
    "end\n"
    "if p then return tostring(ffb) .. ';' .. table.concat(p, ',') end\n"
    "return tostring(ffb)"
)


class VehicleRig:
    """Sensors + observation for one vehicle.

    Call :meth:`attach` with a vehicle handle (and the BeamNGpy connection) to
    set up the sensor suite; the vehicle is connected to the game if it is not
    already. Then use :meth:`poll_sensors` (or the pipelined
    :meth:`send_sensor_request` / :meth:`recv_sensor_data`) to refresh the
    readings and :meth:`get_obs` to build the observation.
    """

    def __init__(self):
        self.vehicle = None
        self.beamng = None
        self.electrics = None
        self.damage = None
        self.lidar = None
        # State snapshot from the previous step, for the derived IMU
        self._prev_state = None
        # derived IMU channels for the current step (see update_imu)
        self._imu_acc = np.zeros(3, dtype=np.float32)
        self._imu_angvel = np.zeros(3, dtype=np.float32)
        # BEV of the last get_obs (read by callbacks)
        self._last_bev = None
        # whether the observation still carries the BEV image: a policy handed the
        # road as geometry (--road-3d) is given no raster at all, so the LiDAR
        # binning and the corridor painting are skipped for it (see
        # wrappers.Road3DWrapper)
        self.bev_needed = True
        # the z of the street level (the road surface under the car) in the BEV
        # frame, the middle of the BEV's height range (see obs.lidar_bev)
        self._street_z = 0.0
        # the full navigraph, fetched once and cached (core.roads.get_navigraph)
        self._navigraph = None
        # the route planned with the game's own pathfinding (core.roads.Route);
        # None when there is no route (see set_route)
        self._route = None
        # the vector road model of the current route (core.world.RoadSpine) and
        # the ego's bounding box, measured in the car frame (see ego_box)
        self._road_spine = None
        self._road_spine_route = None
        self._ego_local_box = None
        # in-flight merged FFB + wheel-position lua response (see
        # send_ffb_wheel_request)
        self._ffb_wheel_resp = None
        # True once the current step's FFB + wheel response has been received
        # (read_ffb / read_wheel_data then read the caches, no round trip)
        self._ffb_wheel_received = False
        # the steering-wheel force of the last read (see read_ffb), clamped to
        # [-1, 1]
        self._ffb_value = 0.0
        # the steering wheel lock (deg) of the attached car, read at attach:
        # the wheel angle the game reports (electrics.steering, in degrees) is
        # normalised by it for the observation's steering channel, after being
        # negated back into the steering action's convention (see
        # constants.wheel_position_deg)
        self.steering_wheel_lock = DEFAULT_STEERING_WHEEL_LOCK
        # the 4 wheel-center world positions of the last read (see
        # read_wheel_data); (4, 3) or None. Feeds the wheel-plane normal
        # (the BEV's up axis, see _bev_up).
        self._wheel_pos = None
        # the normalised wheel position of the last observation, in [-1, 1]: the
        # 3D panel turns the front tyres by it (see road_spine_view)
        self._steering = 0.0
        # per-step cache (keyed on the State time and pose, see _step_key): the
        # two on-road determinations (the car's position against the route's
        # road surface, and against any road the navigraph knows) and the
        # nearby-segment mask are each computed once per step and shared by the
        # callers that would otherwise re-run the same query
        self._on_road_step = None
        self._on_road_value = None
        self._any_road_step = None
        self._any_road_value = None
        self._nearby_step = None
        self._nearby_value = None
        # per-step cache (keyed on the State time and pose, see _step_key): the BEV
        # grid rotation (deg) this step, shared by the LiDAR BEV and the route
        # geometry, and the damage the car took this step (the
        # travel-direction freeze needs it, see _bev_rotation_angle).
        # _bev_rot_angle holds the rotation of the last completed step, which
        # is what a damaged step falls back to.
        self._bev_rot_step = None
        self._bev_rot_angle = 0.0
        self._damage_step = None
        self._damage_delta_value = 0.0
        self._damage_total = 0.0
        # in-flight sensor request responses (see send_sensor_request)
        self._sensor_engine_resp = None
        self._sensor_vehicle_resp = None

    # -- vehicle access -----------------------------------------------------
    @property
    def state(self):
        """The vehicle's latest State snapshot (refreshed by a poll)."""
        return self.vehicle.state

    @property
    def sensors(self):
        return self.vehicle.sensors

    # -- setup --------------------------------------------------------------
    def remove_lidar(self):
        """Remove the LiDAR from the game and release its shared memory.

        The game's LiDAR registry is keyed by name and only consulted by
        CloseLidar; when the owning vehicle is destroyed the sensor is
        dropped from the game's sensor manager but the LiDAR keeps running
        in the game's per-frame sensor pass (and its shared memory stays
        open). Call this while the vehicle still exists, before it is
        removed, so CloseLidar finds the live sensor: otherwise every reset
        leaks one simulated LiDAR and the game's main loop slows down in
        proportion to the number of resets.
        """
        lidar = self.lidar
        if lidar is None:
            return
        self.lidar = None
        try:
            lidar.remove()
        except Exception:
            pass
        for shmem in (lidar.point_cloud_shmem, lidar.colour_shmem):
            if shmem is not None:
                try:
                    shmem.unlink()
                except Exception:
                    pass

    def _make_lidar(self):
        """Attach this vehicle's LiDAR, unless the rig already has one.

        The point cloud is read from shared memory (the game writes it to
        /dev/shm, read in poll_lidar_points). The sensor runs whether or not
        anyone reads it: the game scans it in every tick of its per-frame
        sensor pass and keeps 48 MB of shared memory open for it, so a rig
        whose observation carries no raster builds it only if something asks
        for the cloud after the fact.
        """
        if self.lidar is not None or self.vehicle is None or self.beamng is None:
            return
        self.lidar = Lidar(
            "roof",
            self.beamng,
            self.vehicle,                        # attached to the car -> rides with it
            requested_update_time= 1.0/LIDAR_HZ, # 20 Hz
            pos=(0.0, 0.0, 1.5),                 # on the roof, in vehicle space
            vertical_resolution=LIDAR_RES_V,
            vertical_angle=LIDAR_V_ANGLE,
            frequency=LIDAR_HZ,
            max_distance=LIDAR_MAX_DIST,
            density=LIDAR_DENSITY,
            is_360_mode=True,                    # full 360 degrees
            is_rotate_mode=False,
            is_using_shared_memory=True,
            is_visualised=False,
            is_streaming=True,
        )

    def attach(self, vehicle, beamng, human_mode=False, connect=True):
        """Attach the sensor suite to ``vehicle`` and (optionally) connect it.

        The vehicle must already exist in the running game (spawned for the
        drive env, created by the replay playback for the replay env). The
        sensor stream and the control go over the BeamNGpy socket; the LiDAR
        point cloud is read from shared memory.
        """
        # defensive: if the caller did not remove the previous LiDAR while
        # its vehicle still existed, do it now (a no-op once the vehicle is
        # gone, but still better than leaking a simulated LiDAR)
        self.remove_lidar()

        self.vehicle = vehicle
        self.beamng = beamng

        # connect the vehicle first (opens its socket); a vehicle added through
        # the scenario API is already connected, so this is a no-op for the
        # drive env and does the real work for a replay-discovered vehicle. The
        # calls below (set_shift_mode, queue_lua_command) send over this socket,
        # so the connection must exist before them.
        if connect and not vehicle.is_connected():
            vehicle.connect(beamng)

        # realistic manual gearbox: the agent shifts gears (sequentially) and
        # the game's autoClutch assist handles the clutch
        vehicle.set_shift_mode("realistic_manual")

        # Enable the virtual steering wheel so the game computes the wheel
        # force feedback (read back in read_ffb) with no physical wheel
        # hardware, and so the steering command is read as a wheel position
        # rather than as a torque (see VIRTUAL_WHEEL_LUA). In human mode a real
        # wheel is connected and already drives the FFB (FFBID >= 0), so the
        # virtual wheel is not enabled: it would divert the FFB away from the
        # real wheel and change the steering input source. The FFB is still
        # readable via hydros.forceAtDriver either way.
        if not human_mode:
            vehicle.queue_lua_command(VIRTUAL_WHEEL_LUA)

        # the wheel lock of this car (deg): the steering axes and the
        # steering observation are both expressed relative to it
        try:
            lock = float(vehicle.queue_lua_command(
                "return v.data.input.steeringWheelLock", response=True))
            if lock > 0.0:
                self.steering_wheel_lock = lock
        except Exception:  # noqa: BLE001 - a car without the field keeps the default
            self.steering_wheel_lock = DEFAULT_STEERING_WHEEL_LOCK

        # Sensors (State is auto-attached by beamngpy)
        self.electrics = Electrics()
        self.damage = Damage()
        vehicle.sensors.attach("electrics", self.electrics)
        vehicle.sensors.attach("damage", self.damage)

        # no AdvancedIMU: acc/angvel are derived from the State sensor in
        # update_imu, which saves one blocking round trip per step

        # A LiDAR the rig never reads is still a LiDAR the game runs: see
        # _make_lidar.
        if self.bev_needed:
            self._make_lidar()

    def reset(self):
        """Drop the current vehicle and clear all per-vehicle state."""
        self.vehicle = None
        self.beamng = None
        self.electrics = None
        self.damage = None
        self.lidar = None
        self._prev_state = None
        self._imu_acc = np.zeros(3, dtype=np.float32)
        self._imu_angvel = np.zeros(3, dtype=np.float32)
        self._last_bev = None
        self._street_z = 0.0
        self._navigraph = None
        self._road_spine = None
        self._road_spine_route = None
        self._ego_local_box = None
        # clear the per-step caches (keyed on the State time and pose): a stale key
        # would otherwise survive the reset and, if the sim time happened not
        # to advance across it, serve a one-step stale value
        self._on_road_step = None
        self._on_road_value = None
        self._any_road_step = None
        self._any_road_value = None
        self._nearby_step = None
        self._nearby_value = None
        self._bev_rot_step = None
        self._bev_rot_angle = 0.0
        self._damage_step = None
        self._damage_delta_value = 0.0
        self._damage_total = 0.0
        self._ffb_wheel_resp = None
        self._ffb_wheel_received = False
        self._ffb_value = 0.0
        self._wheel_pos = None
        self._sensor_engine_resp = None
        self._sensor_vehicle_resp = None

    def reset_imu_state(self):
        self._prev_state = None
        self._imu_acc = np.zeros(3, dtype=np.float32)
        self._imu_angvel = np.zeros(3, dtype=np.float32)
        if self._ffb_wheel_resp is not None:
            # drain a response that was queued but never read (e.g. the step
            # was interrupted), so it does not sit in the socket buffer
            try:
                self._ffb_wheel_resp.recv("ExecutedLuaChunkVE")
            except Exception:
                pass
            self._ffb_wheel_resp = None
        self._ffb_wheel_received = False
        self._ffb_value = 0.0
        self._wheel_pos = None

    # -- sensor polling -----------------------------------------------------
    def send_sensor_request(self):
        """Send the bundled sensor request without waiting (send half of poll)."""
        engine_reqs, vehicle_reqs = self.vehicle.sensors._encode_requests(
            tuple(self.vehicle.sensors._sensors.keys()))
        self._sensor_engine_resp = (self.beamng._send(engine_reqs)
                                    if engine_reqs["sensors"] else None)
        self._sensor_vehicle_resp = (self.vehicle._send(vehicle_reqs)
                                     if vehicle_reqs["sensors"] else None)

    def recv_sensor_data(self):
        """Receive and decode a previously sent sensor request (recv half of poll)."""
        sensor_data = dict()
        if self._sensor_engine_resp is not None:
            sensor_data.update(self._sensor_engine_resp.recv("SensorData")["data"])
        if self._sensor_vehicle_resp is not None:
            sensor_data.update(self._sensor_vehicle_resp.recv("SensorData")["data"])
        result = self.vehicle.sensors._decode_response(sensor_data)
        for sensor, data in result.items():
            self.vehicle.sensors._sensors[sensor].replace(data)
        self._sensor_engine_resp = None
        self._sensor_vehicle_resp = None

    def poll_sensors(self):
        """Blocking sensor poll; off the hot path (reset, stale-read fallback)."""
        self.send_sensor_request()
        self.recv_sensor_data()

    def poll_lidar_points(self):
        """Point cloud from shared memory, skipping the colour buffer (unused).

        Mirrors Lidar._convert_binary_to_array: in streaming mode the game
        writes the point count as the last float of the buffer. The buffer is
        read into a numpy array (the shared memory is a CPU buffer).
        """
        if self.lidar is None:
            return np.empty((0, 3), dtype=np.float32)
        shmem = self.lidar.point_cloud_shmem
        buf = np.frombuffer(shmem.read(self.lidar.point_cloud_shmem_size),
                                dtype=np.float32)
        n = int(buf[-1])
        if n <= 0 or n * 3 > len(buf) - 1:
            return np.empty((0, 3), dtype=np.float32)
        return buf[: 3 * n].reshape(-1, 3).copy()

    def send_ffb_wheel_request(self):
        """Queue the merged FFB + wheel-position read without waiting (send
        half of read_ffb / read_wheel_data).

        Called in the same batch as the Step so the game processes the tick
        first and the lua command right after: the returned values are the
        post-tick ones and the read costs no extra round trip. Merging the two
        reads into one QueueLuaCommandVE saves a socket message and a lua
        execution per step (both were already pipelined, so the gain is small,
        but the step now sends one fewer message).
        """
        self._ffb_wheel_resp = self.vehicle._send(dict(
            type="QueueLuaCommandVE",
            chunk=FFB_WHEEL_LUA,
            resp=True))
        self._ffb_wheel_received = False

    def _recv_ffb_wheel(self):
        """Receive and parse the merged FFB + wheel response once per step.

        If a request was queued via send_ffb_wheel_request (the step batch),
        this only receives the already-sent response; otherwise it does a full
        blocking round trip. The parsed values are cached (self._ffb_value,
        self._wheel_pos) and read_ffb / read_wheel_data read the caches, so a
        second call in the same step is a no-op.
        """
        if self._ffb_wheel_received:
            return
        if self._ffb_wheel_resp is not None:
            resp = self._ffb_wheel_resp.recv("ExecutedLuaChunkVE")["resp"]
            self._ffb_wheel_resp = None
        else:
            resp = self.vehicle.queue_lua_command(FFB_WHEEL_LUA, response=True)
        self._ffb_wheel_received = True
        try:
            # the lua returns "ffb" or "ffb;x,y,z,...,x,y,z" (12 wheel coords,
            # 4 wheels x 3, in the car's local frame); the wheel part is
            # omitted when a wheel is missing
            s = str(resp)
            if ";" in s:
                ffb_s, wheel_s = s.split(";", 1)
                values = [float(v) for v in wheel_s.split(",")]
                self._wheel_pos = (np.asarray(values, float).reshape(4, 3)
                                   if len(values) == 12 else None)
            else:
                ffb_s = s
                self._wheel_pos = None
            self._ffb_value = max(-1.0, min(1.0, float(ffb_s)))
        except (TypeError, ValueError):
            self._ffb_value = 0.0
            self._wheel_pos = None

    def read_ffb(self):
        """Read the (virtual) steering-wheel force feedback from the game's
        hydros lua module, normalised to [-1, 1] (0 on a failed read).

        The virtual wheel (enabled in attach) makes the game compute the wheel
        FFB without any physical wheel hardware; the value is the torque the
        wheel would apply to the driver (hydros.forceAtDriverNorm).

        The read is merged with the wheel-position read (see
        send_ffb_wheel_request / _recv_ffb_wheel); if a request was queued in
        the step batch this only receives the already-sent response, otherwise
        it does a full blocking round trip.
        """
        self._recv_ffb_wheel()
        return self._ffb_value

    def read_wheel_data(self):
        """Read the 4 wheel-hub positions (merged with the FFB read, see
        send_ffb_wheel_request) and cache them for _bev_up. Returns a (4, 3)
        array (in the car's local frame), or None on a failed read.

        If a request was queued in the step batch this only receives the
        already-sent response, otherwise it does a full blocking round trip.
        """
        self._recv_ffb_wheel()
        return self._wheel_pos

    def _local_to_world(self, v_local):
        """Rotate a vector from the car's local frame (X=left, Y=back, Z=up) to
        the world frame, using the car's orientation (the State sensor's dir
        and up). The columns of the rotation are the world-space left, back and
        up axes."""
        state = self.vehicle.state
        d = np.asarray(state["dir"], float)
        d = d / np.linalg.norm(d)
        u = np.asarray(state["up"], float)
        u = u / np.linalg.norm(u)
        left = np.cross(u, d)
        left = left / np.linalg.norm(left)
        R = np.stack([left, -d, u], axis=1)
        return R @ np.asarray(v_local, float)

    def _wheel_plane_normal(self):
        """The local road normal from the cached wheel positions (the plane
        through the 4 wheel hubs, the surface the wheels sit on), rotated from
        the car's local frame to the world frame, or None when the wheel data
        is missing or degenerate (see obs.wheel_plane_normal)."""
        n = wheel_plane_normal(self._wheel_pos)
        if n is None:
            return None
        return self._local_to_world(n)

    def update_imu(self, state):
        """Refresh the derived IMU channels from a fresh State snapshot.

        Returns (acc, angvel); also caches them on the rig for get_obs.
        """
        acc, angvel = derive_imu(self._prev_state, state)
        # copy the fields: vehicle.state is mutated in place by the next poll,
        # so a reference would make prev identical to state (dt = 0)
        self._prev_state = state_snapshot(state)
        self._imu_acc, self._imu_angvel = acc, angvel
        return acc, angvel

    def _gear(self):
        """The engaged gear from the Electrics sensor (0 when unavailable).

        Feeds the BEV alignment's reverse-gear gate (obs.bev_rotation_angle).
        """
        try:
            return int(self.vehicle.sensors["electrics"]["gear"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return 0

    def _damage_delta(self):
        """The damage the car took in the current step: the Damage sensor's
        cumulative total minus the total of the previous step (0.0 when the
        sensor is unavailable or the car took no hit).

        Cached per step (keyed on the State time and pose, like the on-road cache) so
        the several grid queries of one step agree instead of reading the same
        hit as 0 the second time.
        """
        key = self._step_key()
        if key is not None and self._damage_step == key:
            return self._damage_delta_value
        total = self._damage_total
        try:
            dmg = self.vehicle.sensors["damage"]
            if isinstance(dmg, dict):
                total = float(dmg.get("damage", 0.0))
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
        delta = max(0.0, total - self._damage_total)
        self._damage_step = key
        self._damage_total = total
        self._damage_delta_value = delta
        return delta

    def _bev_rotation_angle(self, drift=None):
        """The BEV grid rotation (deg) for the current step: the drift-based
        travel-direction alignment (obs.bev_rotation_angle), frozen to the
        previous step's rotation on a step that registers damage.

        The pose right after a hit has no reliable travel direction - the car
        bounces and spins - so re-deriving the rotation from it would swing the
        grid (and the road rasterized on the same axes) around the crash; reuse
        of the last good rotation keeps the observation stable while the car
        recovers.

        Cached per step (keyed on the State time and pose, like the on-road cache) so
        the LiDAR BEV, the road grid and the route geometry share one rotation.
        ``drift`` (a drift_from_state reading) may be passed by a caller that
        already has one."""
        key = self._step_key()
        if key is not None and self._bev_rot_step == key:
            return self._bev_rot_angle
        angle = self._bev_rot_angle
        try:
            if drift is None:
                drift = drift_from_state(self.vehicle.state)
            angle = bev_rotation_angle(drift, self._gear(),
                                       damage_delta=self._damage_delta(),
                                       prev_angle=self._bev_rot_angle)
        except Exception:
            pass   # keep the previous step's rotation
        self._bev_rot_step = key
        self._bev_rot_angle = angle
        return angle

    # -- observation --------------------------------------------------------
    def _bev_up(self):
        """The BEV's up axis (obs.car_bev_rotation's ``up``): the local road
        surface normal at the car's position when on-road, so the BEV's z-axis
        follows the road's slope and bank (a sloped road reads flat) while
        staying independent of the car's body roll; the world up (0, 0, 1) when
        off-road or the navigraph is unavailable (no road to align to - the raw
        terrain height is shown, measured against gravity).

        The on-road normal is the wheel-plane normal (the plane through the 4
        wheel centers, the local road surface the wheels sit on - measured
        where the car actually is and independent of body roll/pitch) when the
        wheel data is valid; otherwise it falls back to the navigraph road
        normal (a coarse average of the road graph's node normals). The
        on-road determination is the per-step cache (see _on_any_road_cached,
        filled before get_obs)."""
        up = np.array([0.0, 0.0, 1.0])
        try:
            if self.vehicle is None or self._navigraph is None:
                return up
            if not self._on_any_road_cached():
                return up
            pos = np.asarray(self.vehicle.state["pos"], float)
            self.read_wheel_data()
            n = self._wheel_plane_normal()
            if n is None:
                n = self._navigraph.road_normal_at(pos, sel=self._nearby_sel())
            if n is not None:
                up = np.asarray(n, float)
        except Exception:
            pass   # fall back to the world up
        return up

    def _remove_road_surface(self, pc, rot=None, drift=None):
        """The point cloud in the BEV frame (obs.car_bev_rotation, the
        road-normal up when on-road, the world up off-road - see _bev_up) with
        the car body and - on-road - the road surface removed, in one pass: the
        returns in the car's body box (the same box obs.lidar_bev uses, reaching
        further to the rear at speed because the cloud is a little older than the
        pose, see obs.car_body_box) are always dropped, and when the car is on
        the road the returns within
        ROAD_SURFACE_TOL of the road surface (the nearby navigraph segments'
        ribbons, core.roads.Navigraph.road_surface_mask) are dropped too, so the
        BEV reads the road as empty (road level) and only the obstacles (returns
        above the road) as returns. Off-road the road-surface drop is skipped
        (there is no road to flatten to), so the BEV shows the raw terrain
        height. The BEV frame's z-axis is the road surface normal when on-road
        (a sloped road reads flat) and the world up off-road, never the car's
        up, so body roll does not tilt the height axis. Pure computation: the
        navigraph is cached and the pose is the cached State, so no game round
        trip. Returns the BEV-frame filtered points, so lidar_bev
        (in_car_frame) skips the transform and the car-body mask; the point
        cloud is returned unchanged (world frame) only when there is no
        vehicle. The level of the road surface under the car is cached as
        self._street_z on the way: the BEV's height range is measured from it,
        so the street level reads 0 and a curb stands out above it. It is the
        surface at the car itself rather than the average of the dropped
        returns, which on a grade sits metres above or below the car."""
        self._street_z = 0.0
        if pc.shape[0] == 0 or self.vehicle is None:
            return pc
        state = self.vehicle.state
        pos = np.asarray(state["pos"], float)
        # the car's own body returns (the BEV frame, the same box
        # obs.lidar_bev uses) - grouped with the road-surface removal
        R = (rot if rot is not None
             else car_bev_rotation(state, up=self._bev_up()))
        p_car = (pc - pos) @ R
        x, y, z = p_car[:, 0], p_car[:, 1], p_car[:, 2]
        fwd_lim, back_lim, lat_lim = car_body_box(drift or drift_from_state(state))
        in_car = ((x <= fwd_lim) & (x >= -back_lim) & (np.abs(y) <= lat_lim)
                & (z >= CAR_Z_LO) & (z <= CAR_Z_HI))
        keep = ~in_car
        if self.beamng is not None:
            try:
                if self._navigraph is None:
                    self._navigraph = get_navigraph(self.beamng)
                # skip the road-surface flattening off-road: there is no road to
                # flatten to, so the BEV shows the raw terrain height (the
                # determination is the per-step cache, see _on_any_road_cached)
                if self._on_any_road_cached():
                    road = self._navigraph.road_surface_mask(
                        pc, pos, sel=self._nearby_sel())
                    keep = keep & ~road
                    # the street level the height range starts from is the road
                    # surface directly under the car, projected along the BEV's
                    # z axis - averaging the dropped returns instead would shift
                    # the whole scale on a grade
                    level = self._navigraph.surface_height_at(
                        pos, R[:, 2], sel=self._nearby_sel())
                    self._street_z = float(level) if level is not None else 0.0
            except Exception:
                pass   # keep the car-body-only mask
        return p_car[keep]

    def set_route(self, route):
        """Set the route planned with the game's own pathfinding
        (core.roads.Route) that provides the route-based centerline and
        waypoints; None clears it (the centerline is then empty and the
        distance NaN - there is no fallback to a road-surface centerline).
        The env sets a fresh one per reset (see BeamngTechEnv._plan_route)."""
        self._route = route
        self._route_s = None

    @property
    def route(self):
        """The current route (core.roads.Route) or None (see set_route)."""
        return self._route

    def _route_corridor(self, state, angle=None, n=BEV_N):
        """The road the planned route runs on, rasterized onto the BEV as the
        corridor gradient (BEV_CORRIDOR_MIN on the centerline, BEV_CORRIDOR_MAX
        at the edge of the road), or None when there is no route.

        Uses this step's grid rotation (``angle``, the same cached value the
        LiDAR BEV is built with), so the corridor sits on the axes the
        observation is drawn on (see roads.RoadSurface.corridor_grid). Only the
        stretch of route the car is on is drawn: the car's progress, cached for
        the step, sets how far behind and ahead of it the corridor reaches."""
        route = self._route
        if route is None:
            return None
        try:
            if angle is None:
                angle = self._bev_rotation_angle()
            fwd, left = car_grid_axes(state, angle=angle)
            return route.road_surface().corridor_grid(
                np.asarray(state["pos"], float), fwd, left, n=n,
                s=getattr(self, "_route_s", None))
        except Exception:
            return None

    def _route_centerline_grid(self, pos, fwd, left, n=BEV_N,
                               range_m=LIDAR_MAX_DIST, connected=True, s=None):
        """The route centerline in BEV grid (row, col) units for the car at
        world position ``pos`` with car axes ``fwd`` / ``left`` (see
        car_grid_axes), and the distance from the car to it (metres): pure
        in-memory array math on the route's precomputed centerline. None
        when there is no route.

        With ``connected`` the polyline is only the stretch that lies inside the
        panel and is joined, sample by sample, to the point nearest the car, so
        the debug window's centerline traces the line the car is driving along
        instead of a return leg or a parallel road that only happens to be within
        LiDAR range. ``s`` is the car's progress along the route, which keeps the
        distance read against the stretch of route still in play rather than a part
        of it the car has driven past or has not reached yet, and trims the drawn
        polyline to that same stretch.
        """
        route = self._route
        if route is None:
            return None
        centerline = route.centerline_window(s)
        if centerline is None:
            return None
        # the route's arrays are numpy; keep the math on the CPU (the grid
        # is small and the display path copies to the CPU anyway)
        d = centerline - pos
        cell = 2.0 * range_m / n
        row = (range_m - d @ fwd) / cell
        col = (range_m - d @ left) / cell
        pts = np.stack([row, col], axis=1)
        if connected:
            inside = (row >= 0) & (row < n) & (col >= 0) & (col < n)
            if inside.any():
                dist = np.linalg.norm(d, axis=1)
                anchor = int(np.argmin(np.where(inside, dist, np.inf)))
                lo = anchor
                while lo > 0 and inside[lo - 1]:
                    lo -= 1
                hi = anchor
                while hi + 1 < len(pts) and inside[hi + 1]:
                    hi += 1
                pts = pts[lo:hi + 1]
        return (pts, route.centerline_distance(pos, s))

    def route_waypoints(self, n=BEV_N, range_m=LIDAR_MAX_DIST):
        """The route waypoints (gates) in BEV grid (row, col) units for the
        current pose, for the debug window to draw them as arrows (see
        _route_centerline_grid): a dict with "points" (the (M, 2) gate
        positions) and "state" (the (M,) gate state: 0 = not crossed yet,
        1 = crossed toward the goal, -1 = crossed away from it). Only the
        next gates are returned (Route.active_gates: the gates ahead of the
        car within WAYPOINT_DEBUG_MAX_DIST of route distance, not yet
        cleared), so the window draws the near future of the route, not the
        whole thing. Also updates the gate states from the car's position
        (route.update_gates). The arrows point in the car's pointing
        direction (up in the BEV: row 0 = forward), so no per-gate direction
        is carried. None when there is no route or the vehicle state is
        unavailable."""
        try:
            if self.vehicle is None:
                return None
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            route = self._route
            if route is None:
                return None
            route.update_gates(pos, np.asarray(state.get("vel", [0, 0, 0]),
                                             float))
            waypoints = route.waypoints
            if waypoints is None:
                return None
            # only the next ~100 m of the route: drop the cleared gates
            # (already passed) and the far gates (see Route.active_gates)
            mask = route.active_gates(pos)
            waypoints = waypoints[mask]
            states = route.gate_states[mask]
            d = waypoints - pos
            cell = 2.0 * range_m / n
            row = (range_m - d @ fwd) / cell
            col = (range_m - d @ left) / cell
            return {"points": np.stack([row, col], axis=1),
                    "state": states}
        except Exception:
            return None

    def road_centerline(self):
        """The route centerline for the current pose when a route is set
        (core.roads.Route: the planned route's dense centerline, precomputed
        for fast live queries), in BEV grid (row, col) units, and the
        distance from the car to it (metres). ([], NaN) when there is no
        route (or the vehicle state is unavailable) - there is no fallback
        to a road-surface centerline. Called by the debug window, so it only
        runs while a window is open."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
                rc = self._route_centerline_grid(pos, fwd, left,
                                                s=getattr(self, "_route_s", None))
                if rc is not None:
                    return rc
        except Exception:
            pass
        return [], float("nan")

    def road_centerline_dist(self, s=None):
        """The distance (metres) from the car to the route centerline when a
        route is set (core.roads.Route). NaN when there is no route (or the
        vehicle state is unavailable) - there is no fallback to a
        road-surface centerline. Used by the centerline corridor the agent is
        held to and the debug window; it is not the on-road test (see
        on_road, which reads the road's edges). ``s`` is the car's progress along
        the route, which keeps the distance measured against the stretch the car
        is driving rather than against a part of the route that only happens to
        pass near it."""
        try:
            if self.vehicle is not None and self._route is not None:
                if s is None:
                    s = getattr(self, "_route_s", None)
                pos = np.asarray(self.vehicle.state["pos"], float)
                # the distance is a scalar: rasterising the line onto the BEV
                # grid (what road_centerline needs for the panel) would build
                # the polyline and its inside test for a number
                return float(self._route.centerline_distance(pos, s))
        except Exception:
            pass
        return float("nan")

    def ideal_speed(self, speed_kph=None, s=None):
        """The speed (kph) the route asks for at the car's pose when a route is
        set (core.roads.Route.ideal_speed): the slowest bend within a lookahead
        that grows with speed, raised by what the car can brake or speed up to
        over the distance to it, so a straight reads as IDEAL_SPEED_MAX_KPH and a
        corner as less. NaN when there is no route (or
        the vehicle state is unavailable). ``speed_kph`` is the car's airspeed,
        which only sets how far ahead the bend is read; it is read from the state
        when not given. ``s`` is the car's progress along the route as already
        computed for this step, so the bend is read from the stretch the car is
        really driving. The reward's speed term uses this (see
        reward.compute_reward)."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                if speed_kph is None:
                    speed_kph = float(np.linalg.norm(state["vel"])) * 3.6
                return float(self._route.ideal_speed(pos, speed_kph, s))
        except Exception:
            pass
        return float("nan")

    def next_waypoint_dist(self):
        """The distance (metres) from the car to the nearest route waypoint
        (gate) when a route is set (core.roads.Route.next_waypoint). NaN when
        there is no route (or the vehicle state is unavailable) - there is no
        fallback. Shown in the debug window; the reward uses the route progress
        instead (the distance to the nearest gate oscillates as the car passes
        between gates, so it is not a clean progress potential)."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                wp = self._route.next_waypoint(pos)
                if wp is not None:
                    return float(wp["distance"])
        except Exception:
            pass
        return float("nan")

    def route_progress(self):
        """The arc length (metres) along the route of the point on the route
        polyline nearest the car (core.roads.Route.progress): 0 at the route
        start, route.length at the end. NaN when there is no route (or the
        vehicle state is unavailable). Recorded per step for the episode's route
        progress channel, and the basis of the gate crossing detection: unlike
        next_waypoint_dist it is monotonic while the car drives forward along the
        route (no per-gate oscillation). The reward uses route_progress_on_route,
        which additionally reports when the car has left the route."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                return float(self._route.progress(pos))
        except Exception:
            pass
        return float("nan")

    def route_progress_on_route(self, max_dist=ROUTE_PROGRESS_MAX_DIST,
                                near_s=None):
        """Where the car is along the route, measured on the line through it
        perpendicular to the route's centerline
        (core.roads.Route.progress_on_route). NaN when no such point exists -
        the car is past either end of the route, or further from it than
        ``max_dist`` - or when there is no route (or the vehicle state is
        unavailable). The reward uses this to decide whether a step is on the
        route at all: route_progress (the nearest route point) saturates at the
        route's ends and never says the car has left it. ``near_s`` is the
        progress from the previous step, which keeps the car on the stretch of
        route it is driving instead of a near-by stretch further along. The
        car's own velocity is passed too: where a route runs back over ground it
        has already driven, two stretches sit at the same place and the direction
        of travel is what tells them apart."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                value = float(self._route.progress_on_route(
                    pos, max_dist, near_s=near_s,
                    travel=np.asarray(state.get("vel", [0, 0, 0]), float)))
                if np.isfinite(value):
                    # remembered so a caller that asks for the centerline distance
                    # in the same step measures it against the stretch of route the
                    # car is on (see road_centerline_dist)
                    self._route_s = value
                return value
        except Exception:
            pass
        return float("nan")

    def route_attack_angle(self, s=None):
        """The attack angle on the route centerline (degrees) for the current
        pose (core.roads.Route.attack_angle): the signed angle between the
        car's heading and the route's direction at the car's position, in the
        horizontal plane. 0 when aligned (facing along the route), ±180 when
        facing back from the route direction, ±90 when perpendicular (positive
        = the car is rotated left / counter-clockwise of the route). NaN when
        there is no route (or the vehicle state is unavailable). Shown in the
        debug window. ``s`` is the car's progress along the route as computed
        for this step: passing it measures the angle against the stretch of
        route the car is on, not against whatever part of the route happens to
        be nearest."""
        try:
            if self.vehicle is None or self._route is None:
                return float("nan")
            state = self.vehicle.state
            return float(self._route.attack_angle(
                np.asarray(state["pos"], float),
                np.asarray(state["dir"], float), s))
        except Exception:
            return float("nan")
    def route_turn_ahead(self, span=TURN_AHEAD_M, s=None):
        """How much the route's heading turns over the ``span`` metres of
        centerline ahead of the car, in signed degrees (positive = a left turn),
        read off the route's own dense centerline (core.roads.Route.turn_ahead)
        rather than off its gates: the heading gained metre by metre across that
        stretch, so a straight reads 0, a corner the span only reaches part of
        reads that part, and a hairpin saturates at 180. NaN when there is no
        route (or the vehicle state is unavailable). ``s`` is the car's progress
        along the route as computed for this step; without it the nearest
        centerline sample decides. This and the attack angle are the route
        channels the observation carries."""
        try:
            if self.vehicle is None or self._route is None:
                return float("nan")
            return float(self._route.turn_ahead(
                np.asarray(self.vehicle.state["pos"], float),
                span=span, s=s))
        except Exception:
            return float("nan")

    def route_geometry(self):
        """The route's world-coordinate geometry for offline recording / video
        rendering: a dict with ``centerline`` (N, 3), ``waypoints`` (M, 3),
        ``gate_s`` (M,) (each gate's arc length along the route, so the
        offline video can replay the live gate-state logic) and ``half_widths``
        (M,) - the width of the road at every centerline metre, which is what
        the route's road surface is built from - from the current route
        (Route.centerline / Route.waypoints / Route.gate_s), each None when the
        route lacks it, or None when there is no route. The route is fixed for
        the episode, so a caller records it once (see the collector)."""
        route = self._route
        if route is None:
            return None
        centerline = route.centerline
        waypoints = route.waypoints
        gate_s = route.gate_s
        if centerline is None and waypoints is None:
            return None
        return {
            "centerline": centerline if centerline is not None else None,
            "waypoints": waypoints if waypoints is not None else None,
            "gate_s": gate_s if gate_s is not None else None,
            "half_widths": route.road_half_widths,
        }

    def bev_pose(self):
        """The car's world position and the BEV grid axes (fwd, left) for the
        current pose (car_grid_axes, the same axes the LiDAR BEV is aligned
        with): ``(pos (3,), fwd (3,), left (3,))`` plain numpy, or None when
        the vehicle state is unavailable. Recorded per step so the offline
        video can place the route geometry in the BEV (see the collector)."""
        try:
            if self.vehicle is None:
                return None
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            return (pos, fwd, left)
        except Exception:
            return None

    def _step_key(self):
        """The per-step cache key: the State sensor's sim time and pose.

        The State snapshot is refreshed once per step (before get_obs), so every
        call within one step sees the same key and the same pose. The time alone
        is not enough: playing a replay sources the pose from the ``.rpl`` while
        the replayed vehicle's State time stays frozen at the moment playback
        attached, so a time-only key would freeze every per-step cache (the BEV's
        travel-direction rotation, the on-road determination, the nearby
        segments) at the spawn step for the whole episode. A plain tuple
        sync. None when the vehicle / read is unavailable."""
        try:
            state = self.vehicle.state
            pos = state.get("pos")
            if pos is None:
                return float(state["time"]), None
            return (float(state["time"]), (float(pos[0]), float(pos[1]), float(pos[2])))
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            return None
    def _set_on_road(self, value):
        """Store the route-road determination for the current step."""
        self._on_road_step = self._step_key()
        self._on_road_value = value

    def _set_any_road(self, value):
        """Store the "on any road" determination for the current step (see
        _on_any_road_cached)."""
        self._any_road_step = self._step_key()
        self._any_road_value = value

    def _on_any_road_cached(self):
        """Whether the car sits on any road the navigraph knows (a plain bool)
        for the current step, computed once and shared by _bev_up /
        _remove_road_surface (each would otherwise re-run the same strict
        navigraph check).

        A stale key (a different time or pose - e.g. a call before the first
        poll, or after a reset) recomputes, so the result is never older than
        the pose. None when the vehicle / navigraph is unavailable (treated as
        off-road by the callers). This is not the reward's on-road flag: that
        one is the car's position against the route's own road surface (see
        on_road); the BEV flattens whatever street the car is standing on,
        route or not."""
        key = self._step_key()
        if key is not None and self._any_road_step == key:
            return self._any_road_value
        value = None
        try:
            if self.vehicle is not None and self.beamng is not None:
                if self._navigraph is None:
                    self._navigraph = get_navigraph(self.beamng)
                if self._navigraph is not None:
                    pos = np.asarray(self.vehicle.state["pos"], float)
                    value = bool(self._navigraph.is_on_road(
                        pos, sel=self._nearby_sel()))
        except Exception:
            value = None
        self._set_any_road(value)
        return value

    def _nearby_sel(self):
        """The nearby-segment mask (Navigraph.nearby, the LIDAR_MAX_DIST /
        ROAD_BEV_Z_TOL filter) for the current step, computed once and shared
        by _on_any_road_cached / _remove_road_surface (each would otherwise
        re-run the same query). None when the vehicle / navigraph is
        unavailable (the callers then compute it themselves)."""
        key = self._step_key()
        if key is not None and self._nearby_step == key:
            return self._nearby_value
        value = None
        try:
            if self.vehicle is not None and self._navigraph is not None:
                pos = np.asarray(self.vehicle.state["pos"], float)
                value = self._navigraph.nearby(pos, LIDAR_MAX_DIST,
                                               ROAD_BEV_Z_TOL)
        except Exception:
            value = None
        self._nearby_step = key
        self._nearby_value = value
        return value

    def on_road(self):
        """Whether the car is on the road the route runs on (a bool) for the
        current pose.

        The reference is the route's road surface (core.roads.Route.road_surface):
        the route's centerline widened sideways to the half-width of the road
        every one of its metres sits on, rasterized into ROUTE_SURFACE_CELL
        metre cells with patches closer than ROUTE_SURFACE_MERGE metres joined
        into one surface. There is no centerline-distance shortcut any more -
        how far the car is from the centerline says nothing about whether it is
        on the road, and the road's edges are what decide.

        With no route set there is no route road to be on, so the strict
        navigraph check applies instead (within ON_ROAD_TOL of any nearby
        segment's ribbon, see roads.Navigraph.is_on_road). Either way the
        result is cached per step, so this is a pure in-memory computation.
        None when the vehicle is unavailable or the read fails, which the
        reward treats as off-road. Shown in the debug window; it is not an
        observation channel - the reward uses it as the off-road penalty."""
        try:
            if self.vehicle is None:
                return None
            key = self._step_key()
            if key is not None and self._on_road_step == key:
                return self._on_road_value
            route = self._route
            if route is None:
                value = self._on_any_road_cached()
            else:
                pos = np.asarray(self.vehicle.state["pos"], float)
                value = bool(route.road_surface().contains(pos))
            self._set_on_road(value)
            return value
        except Exception:
            return None


    def route_surface_cells(self):
        """The road surface the route runs on (core.roads.Route.road_surface)
        rasterized onto the road BEV grid for the current pose, as an
        (BEV_N, BEV_N) uint8 mask: 1 where the route's road covers a cell, 0
        where it does not. Pure computation (the surface is built once when the
        route is planned); None when there is no route or the vehicle state is
        unavailable. Called by the debug window, so it only runs while a window
        is open."""
        try:
            route = self._route
            if route is None or self.vehicle is None:
                return None
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            return route.road_surface().grid_mask(pos, fwd, left,
                                                 s=getattr(self, "_route_s", None))
        except Exception:
            return None

    def road_surface_outlines(self):
        """The edge outlines of the road surface that alters the BEV (the
        navigraph segments the road BEV rasterizes for the current pose), as
        (outline, active) tuples in BEV grid (row, col) units (see
        roads.Navigraph.surface_outlines): ``outline`` is the edge polyline,
        ``active`` is True for the road surface the car is closest to. Pure
        computation (the navigraph is cached and the pose is the cached
        State); [] when the rig is not attached or the read fails. Called by
        the debug window, so it only runs while a window is open."""
        try:
            if self.vehicle is None or self.beamng is None:
                return []
            if self._navigraph is None:
                self._navigraph = get_navigraph(self.beamng)
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            return self._navigraph.surface_outlines(pos, fwd=fwd, left=left)
        except Exception:
            return []

    def road_spine(self):
        """The road the route runs on as a vector spine (core.world.RoadSpine):
        one connected curve through space with the road's half-width at every
        node, built from the route's own centerline and widths and the
        navigraph's surface normals. Built once per route (the same caching
        ``Route.road_surface`` uses) and None when there is no route. Called by
        the debug window and the investigation probe, so it only runs when
        someone is looking at the world model."""
        try:
            route = self._route
            if route is None:
                return None
            if self._road_spine_route is route and self._road_spine is not None:
                return self._road_spine
            if self._navigraph is None and self.beamng is not None:
                self._navigraph = get_navigraph(self.beamng)
            spine = build_spine(route, self._navigraph)
            self._road_spine = spine
            self._road_spine_route = route
            return spine
        except Exception:
            return None

    def road_spine_overlay(self):
        """The road within the radius the world model carries - SPINE_RADIUS_M
        metres of it in every direction from the car, measured in a straight line,
        with the stretch behind the car cut back to SPINE_BEHIND_M metres of route -
        thinned to at most SPINE_MAX_NODES nodes - in BEV grid (row, col) units, as
        ``{"quads": (K, 4, 2), "nodes": (K, 2), "cells": (BEV_N, BEV_N),
        "segments": K}`` or None. ``cells`` is the occupancy the quads cover, so
        the vector road can be compared cell by cell with the raster the on-road
        test uses. Pure computation on the cached spine and the cached State."""
        try:
            spine = self.road_spine()
            if spine is None or self.vehicle is None:
                return None
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            window = spine.window(getattr(self, "_route_s", None) or 0.0)
            if window is None:
                return None
            window = window.thinned()
            quads = window.quads_to_grid(pos, fwd, left)
            if not quads.shape[0]:
                return None
            return {"quads": quads, "nodes": window.nodes_to_grid(pos, fwd, left),
                    "cells": window.cell_mask(pos, fwd, left),
                    "segments": int(quads.shape[0])}
        except Exception:
            return None

    def road_spine_view(self):
        """The road the world model carries, in the car's own frame:
        ``{"edges": (K, 2, 3), "edges_back": (M, 2, 3), "ego": (4, 3),
        "car_height": float, "travel": (3,), "segments": K + M - 1,
        "steering": float}`` or None.

        ``edges`` is the road in front of the car and ``edges_back`` the road behind
        it, each ordered outward from the car, sampled on the ladder of route metres
        the world model uses: the cross-section where the middle of the car's base
        projects onto the road, then 1, 2, 4, 7, 12, 20, 33 and 54 m of route ahead of
        it and 1, 2 and 4 m behind it. Two points per line, the left and right margin
        of the road, in ``(forward, left, up)`` metres measured from the middle of the
        ego box's bottom face - the origin of the car frame, so the road under the car
        sits at ``up = 0``. ``ego`` is the four corners of the face the car stands on:
        the footprint the 3D panel builds its body from, rather than the whole
        bounding box, and ``car_height`` the metres from that face to the roof.
        ``steering`` is the normalised wheel position of the last observation, in
        [-1, 1], which the 3D panel turns the front tyres by. Every
        line of the road, the first one included, is the road's own cross-section
        there: square to the road and tilted with its bank, never a line drawn across
        the car with the road's width put on it, which would hand the model road where
        there is none. ``travel`` is the unit vector of the direction the car is
        actually going (its heading turned by the drift angle), the axis the 3D view
        is aimed along.

        A route that ends before the ladder reaches it stops sampling, so the spare
        lines are simply absent. ``draw_edges`` and ``draw_edges_back`` are the same
        two chains sampled every SPINE_DRAW_STEP_M metre of route: the model is
        handed the ladder lines, but joining lines 21 metres of route apart with a
        straight chord cuts a tight bend's corner off, so the 3D panel draws the
        denser chain and shows the road the reward scores rather than the chord across
        a corner the road never covers. Pure computation on the cached spine and the
        cached State, so it costs a projection and a few hundred multiplies per call.
        """
        try:
            spine = self.road_spine()
            local_box = self.ego_local_box()
            if spine is None or local_box is None or self.vehicle is None \
                    or spine.num_nodes < 2:
                return None
            state = self.vehicle.state
            rot = car_rotation(state)
            origin = ground_point(local_box, np.asarray(state["pos"], float), rot)
            # the road on the channel's fixed grid, split at the car: the front side
            # starts with the cross-section the road makes where the middle of the
            # car's base projects onto it, and the road's height - the cached
            # navigraph's, which need not agree with where the game actually rests
            # the car on it - is anchored at the car so the surface under it is the
            # plane the box stands on
            front, back = road_sides(spine, origin, rot)
            # the drawing follows the road's own curve between the ladder lines, so
            # a hairpin is not painted as a chord across the corner the road never
            # covers - the ground the on-road rule calls off-road
            draw_front, draw_back = road_sides(spine, origin, rot,
                                              step=SPINE_DRAW_STEP_M)
            segments = int(front.shape[0] - 1 + back.shape[0])
            # the view follows the direction the car is travelling in, not the way
            # its nose points: heading turned by the drift angle, the same angle
            # the BEV grid is aligned to. That angle is in degrees, like every
            # other rotation the rig caches, so it has to be converted before it
            # can be used as a direction
            theta = np.deg2rad(self._bev_rotation_angle())
            travel = np.array([np.cos(theta), np.sin(theta), 0.0], float)
            return {"edges": front, "edges_back": back,
                    "ego": ground_base(local_box),
                    "car_height": float(box_extents(local_box)[2]),
                    "travel": travel, "segments": segments,
                    "steering": getattr(self, "_steering", 0.0),
                    "draw_edges": draw_front, "draw_edges_back": draw_back}
        except Exception:
            return None

    def ego_box(self):
        """The ego's oriented bounding box: its eight corners in world space at
        the current pose, or None.

        The box is read from the game once (``GetBBoxCorners`` returns the
        vehicle's live world OOBB, the same box the game's camera and traffic
        tests use), turned into the car's own frame, and cached - so each step
        only places the cached corners with the current rotation instead of
        asking the game again. That is why the box is the car's real extents
        rather than the CAR_LEN / CAR_WID constants: the OOBB is centred on the
        bounding box, not on the State position, so extents alone would put it
        in the wrong place. Called by the debug window and the probe."""
        try:
            if self.vehicle is None or self.beamng is None:
                return None
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            rot = car_rotation(state)
            if self._ego_local_box is None:
                corners = fetch_ego_corners(self.beamng,
                                           getattr(self.vehicle, "vid", "ego"))
                if corners is None:
                    return None
                self._ego_local_box = ego_local_corners(corners, pos, rot)
            return box_world_corners(self._ego_local_box, pos, rot)
        except Exception:
            return None

    def ego_local_box(self):
        """The ego's bounding box corners in the car's own frame, (8, 3) metres,
        or None. Measured once from the game (see :meth:`ego_box`) and cached, so
        the box's size never depends on where the car happens to be."""
        if self._ego_local_box is None and self.ego_box() is None:
            return None
        return self._ego_local_box

    def ego_box_extents(self):
        """The ego box as ``(length, width, height)`` in metres, or None."""
        local = self.ego_local_box()
        return None if local is None else box_extents(local)

    def ego_box_overlay(self):
        """The ego's box in the BEV frame as (8, 3) ``(forward, left, up)``
        metres relative to the car, or None (see :meth:`ego_box`)."""
        try:
            corners = self.ego_box()
            if corners is None or self.vehicle is None:
                return None
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            rel = corners - pos
            return np.stack([rel @ fwd, rel @ left, rel @ np.asarray(state["up"],
                                                                     float)], axis=1)
        except Exception:
            return None

    def get_obs(self):
        """Build the observation dict from the cached sensor data.

        Pure computation: no round trips here, the caller (step/reset) polls
        before calling this.
        """
        e = self.vehicle.sensors["electrics"]
        drift = drift_from_state(self.vehicle.state)

        acc, angvel = self._imu_acc, self._imu_angvel
        if drift["airSpeed"] <= 1.0:
            acc = np.zeros(3, dtype=np.float32)
            angvel = np.zeros(3, dtype=np.float32)

        # the LiDAR BEV, only built while the observation still carries it
        # (see bev_needed): a road-as-geometry policy is handed no raster
        bev = self._build_bev(drift) if self.bev_needed else None

        # the wheel position the car actually has, normalised to the wheel lock:
        # cached so the 3D panel can turn the front tyres with it without asking
        # the game again (see road_spine_view)
        steering = float(np.clip(wheel_position_deg(e.get("steering", 0.0))
                                 / self.steering_wheel_lock, -1.0, 1.0))
        self._steering = steering

        obs = {
            "rpm":         np.clip(np.array([e["rpm"] / e["maxrpm"]], np.float32), 0.0, 1.0),
            "imu_acc":     acc,
            "imu_angvel":  angvel,
            "drift_angle": np.clip(np.array([drift["angle"] / ANGLE_MAX], np.float32), -1.0, 1.0),
            "airspeed":    np.array([min(AIRSPEED_MAX_KPH, drift["airSpeed"]) / AIRSPEED_MAX_KPH], np.float32),
            "is_shifting": np.array([1.0 if e["is_shifting"] else 0.0], np.float32),
            "gear":        np.array([(float(e["gear"]) + 1.0) / (MAX_GEAR + 1.0)], np.float32),
            "ffb":         np.array([self.read_ffb()], np.float32),
            "steering":    np.array([steering], np.float32),
        }
        if bev is not None:
            obs["bev"] = bev
        return {k: v for k, v in obs.items()}

    def _build_bev(self, drift):
        """This step's road-corrected, corridor-painted LiDAR BEV image.

        The BEV-frame rotation (the road-normal up when on-road, the world up
        off-road - see _bev_up) is computed once and shared by the road-surface
        removal and the LiDAR binning (both transform the point cloud into the BEV
        frame; car_bev_rotation copies the State vectors, so computing it twice
        per step is wasteful), and is the rotation the corridor is painted with.

        The point cloud has the road surface removed (the returns within
        ROAD_SURFACE_TOL of it are dropped on-road), so the BEV reads the road as
        empty (street level) and only the obstacles (returns above the road) as
        returns; off-road the drop is skipped (raw terrain height). It comes back
        in the BEV frame, so lidar_bev skips the transform and the car-body mask,
        and caches the street level in self._street_z, the zero of the BEV's
        height range.

        The cloud is binned straight onto the observation grid: pooling the finer
        BEV_N_RAW grid down to BEV_N takes the highest return in every block, and
        every finer cell falls inside one coarser cell, so binning at BEV_N gives
        exactly the same grid without building the fine one - a thin wall covering
        only part of a cell still reads as an obstacle.

        The road the route runs on is then painted on the grid as a gradient: the
        cells the centerline runs through read BEV_CORRIDOR_MIN and the cells at the
        edge of that road read BEV_CORRIDOR_MAX, so the policy sees the line it is
        meant to follow and how close the edge of the road is. Where the LiDAR and
        that raster disagree the raster wins up to BEV_ROAD_LIDAR_MAX (140, about
        0.3 m above the street): only a reading above it keeps its value, so the
        corridor still shows what stands higher than a curb. Cached as
        self._last_bev, which the callbacks and the debug window read.
        """
        state = self.vehicle.state
        rot = car_bev_rotation(state, up=self._bev_up())
        angle = self._bev_rotation_angle(drift)
        self._make_lidar()
        pc = self._remove_road_surface(self.poll_lidar_points(), rot, drift)
        bev_grid = lidar_bev(
            pc, state, drift, n=BEV_N, rot=rot,
            rotation_angle=angle, in_car_frame=True, street_z=self._street_z)
        bev = bev_to_obs(bev_grid)
        corridor = self._route_corridor(state, angle)
        if corridor is not None:
            bev = draw_route_corridor(bev, corridor)
        self._last_bev = bev
        return bev
