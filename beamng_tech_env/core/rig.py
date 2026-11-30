"""A sensor suite attached to a single vehicle, by handle.

``VehicleRig`` is the reusable "attach sensors to a vehicle and read its
observation" building block. It does not care *how* the vehicle got there: the
drive environment spawns it, the replay environment discovers an already
running one. Given a ``beamngpy.Vehicle`` handle it attaches the electrics,
damage and LiDAR sensors, polls them (blocking or pipelined), derives the IMU
from State snapshots, and builds the shared observation dict.
"""
from contextlib import nullcontext

import numpy as _numpy
from beamngpy.sensors import Damage, Electrics, Lidar

from beamng_tech_env.core.array import (
    make_stream,
    np,
    to_cpu,
    to_gpu,
    use_device,
)
from beamng_tech_env.core.constants import (
    AIRSPEED_MAX_KPH,
    ANGLE_MAX,
    BEV_N,
    BEV_N_RAW,
    CAR_Z_HI,
    CAR_Z_LO,
    DEFAULT_STEERING_WHEEL_LOCK,
    LIDAR_DENSITY,
    LIDAR_HZ,
    LIDAR_MAX_DIST,
    LIDAR_RES_V,
    LIDAR_V_ANGLE,
    MAX_GEAR,
    ON_ROAD_FAST_TRACK_DIST,
    ROAD_BEV_Z_TOL,
    ROUTE_PROGRESS_MAX_DIST,
    wheel_position_deg,
)
from beamng_tech_env.core.obs import (
    bev_rotation_angle,
    bev_to_obs,
    car_bev_rotation,
    car_body_box,
    derive_imu,
    downscale_bev,
    drift_from_state,
    lidar_bev,
    state_snapshot,
    wheel_plane_normal,
)
from beamng_tech_env.core.roads import (
    car_grid_axes,
    get_navigraph,
)
from beamng_tech_env.wrappers import beam_traced_bev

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
        # the full navigraph, fetched once and cached (core.roads.get_navigraph)
        self._navigraph = None
        # the route planned with the game's own pathfinding (core.roads.Route);
        # None when there is no route (see set_route)
        self._route = None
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
        # per-step cache (keyed on the State time and pose, see _step_key): the
        # on-road determination and the nearby-segment mask are each computed
        # once per step and shared by on_road / _bev_up / _remove_road_surface,
        # which would otherwise each re-run the same navigraph query (a GPU
        # sync each)
        self._on_road_step = None
        self._on_road_value = None
        self._nearby_step = None
        self._nearby_value = None
        self._road_step = None
        self._road_value = None
        # per-step cache (keyed on the State time and pose, see _step_key): the BEV
        # grid rotation (deg) this step, shared by the LiDAR BEV, the road grid
        # and the route geometry, and the damage the car took this step (the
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
        # non-blocking CUDA stream for the get_obs LiDAR path (None when cupy
        # is not used)
        self._pc_stream = make_stream()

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

        # The LiDAR point cloud is read from shared memory (the game writes it
        # to /dev/shm, read in poll_lidar_points).
        self.lidar = Lidar(
            "roof",
            beamng,
            vehicle,                             # attached to the car -> rides with it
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
        self._navigraph = None
        # clear the per-step caches (keyed on the State time and pose): a stale key
        # would otherwise survive the reset and, if the sim time happened not
        # to advance across it, serve a one-step stale value
        self._on_road_step = None
        self._on_road_value = None
        self._nearby_step = None
        self._nearby_value = None
        self._road_step = None
        self._road_value = None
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
        read into a numpy array (the shared memory is a CPU buffer) and then
        moved to the active backend (the GPU when cupy is used) with to_gpu.
        """
        if self.lidar is None:
            return to_gpu(_numpy.empty((0, 3), dtype=_numpy.float32))
        shmem = self.lidar.point_cloud_shmem
        buf = _numpy.frombuffer(shmem.read(self.lidar.point_cloud_shmem_size),
                                dtype=_numpy.float32)
        n = int(buf[-1])
        if n <= 0 or n * 3 > len(buf) - 1:
            return to_gpu(_numpy.empty((0, 3), dtype=_numpy.float32))
        return to_gpu(buf[: 3 * n].reshape(-1, 3).copy())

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
        on-road determination is the per-step cache (see _on_road_cached,
        filled by on_road before get_obs)."""
        up = np.array([0.0, 0.0, 1.0])
        try:
            if self.vehicle is None or self._navigraph is None:
                return up
            if not self._on_road_cached():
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
        vehicle."""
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
                # determination is the per-step cache, see _on_road_cached)
                if self._on_road_cached():
                    road = self._navigraph.road_surface_mask(
                        pc, pos, sel=self._nearby_sel())
                    keep = keep & ~road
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

    @property
    def route(self):
        """The current route (core.roads.Route) or None (see set_route)."""
        return self._route

    def _route_centerline_grid(self, pos, fwd, left, n=BEV_N,
                               range_m=LIDAR_MAX_DIST):
        """The route centerline in BEV grid (row, col) units for the car at
        world position ``pos`` with car axes ``fwd`` / ``left`` (see
        car_grid_axes), and the distance from the car to it (metres): pure
        in-memory array math on the route's precomputed centerline. None
        when there is no route."""
        route = self._route
        if route is None:
            return None
        centerline = route.centerline
        if centerline is None:
            return None
        # the route's arrays are numpy; keep the math on the CPU (the grid
        # is small and the display path copies to the CPU anyway)
        d = to_cpu(centerline) - to_cpu(pos)
        cell = 2.0 * range_m / n
        row = (range_m - d @ to_cpu(fwd)) / cell
        col = (range_m - d @ to_cpu(left)) / cell
        return _numpy.stack([row, col], axis=1), \
            float(_numpy.linalg.norm(d, axis=1).min())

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
            route.update_gates(pos)
            waypoints = route.waypoints
            if waypoints is None:
                return None
            # only the next ~100 m of the route: drop the cleared gates
            # (already passed) and the far gates (see Route.active_gates)
            mask = route.active_gates(pos)
            waypoints = waypoints[mask]
            states = route.gate_states[mask]
            d = to_cpu(waypoints) - to_cpu(pos)
            cell = 2.0 * range_m / n
            row = (range_m - d @ to_cpu(fwd)) / cell
            col = (range_m - d @ to_cpu(left)) / cell
            return {"points": _numpy.stack([row, col], axis=1),
                    "state": to_cpu(states)}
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
                rc = self._route_centerline_grid(pos, fwd, left)
                if rc is not None:
                    return rc
        except Exception:
            pass
        return [], float("nan")

    def road_centerline_dist(self):
        """The distance (metres) from the car to the route centerline when a
        route is set (core.roads.Route). NaN when there is no route (or the
        vehicle state is unavailable) - there is no fallback to a
        road-surface centerline. Used by the on-road determination (fast
        track) and the debug window."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
                rc = self._route_centerline_grid(pos, fwd, left)
                if rc is not None:
                    return float(rc[1])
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
        route it is driving instead of a near-by stretch further along."""
        try:
            if self.vehicle is not None and self._route is not None:
                state = self.vehicle.state
                pos = np.asarray(state["pos"], float)
                return float(self._route.progress_on_route(
                    pos, max_dist, near_s=near_s))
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
    def route_turn_windows(self, normalize=True):
        """The cumulative signed angle change (degrees) of the route over the
        three lookahead windows of the upcoming waypoints (the gates ahead of
        the car's progress, in route order): the next 2 waypoints, waypoints
        3-5 and waypoints 5-10 (see core.roads.Route.turn_windows, which does
        the math). Positive = a net left / counter-clockwise turn, negative a
        net right one; a left-right chicane cancels. With ``normalize`` (the
        default) each window sum is wrapped to [-180, 180]; otherwise the raw
        (unwrapped) sums are returned (shown in the debug window).
        [0, 0, 0] when there is no route (or the vehicle state is unavailable)
        or fewer than two upcoming waypoints."""
        try:
            if self.vehicle is None or self._route is None:
                return [0.0, 0.0, 0.0]
            return self._route.turn_windows(
                np.asarray(self.vehicle.state["pos"], float),
                normalize=normalize)
        except Exception:
            return [0.0, 0.0, 0.0]
    def car_position(self, normalize=True):
        """The car's world position (x, y, z)
        from the latest State snapshot: normalized to [-1, 1] per axis by
        the road network's world span (Navigraph.normalize_world) when
        normalize (the default); the raw world position with
        normalize=False (shown in the debug window) or when the navigraph
        is not cached yet. None when the vehicle state is unavailable."""
        try:
            if self.vehicle is None:
                return None
            pos = to_cpu(np.asarray(self.vehicle.state["pos"], float))
            if normalize and self._navigraph is not None:
                return self._navigraph.normalize_world(pos)
            return pos.tolist()
        except Exception:
            return None

    def next_waypoint_delta(self, normalize=True):
        """The delta (x, y, z) from the
        car's world position to the next route waypoint (the first gate ahead
        of the car's progress, see Route.next_waypoint_index): the next
        waypoint's world position minus the car's (core.roads.Route
        computes it). Normalized to [-1, 1] per axis by the road network's
        world span (Navigraph.normalize_world, scale only - it is a
        displacement, not a position) when normalize (the default); the raw
        world-coordinate delta with normalize=False (shown in the debug
        window) or when the navigraph is not cached yet. [NaN, NaN, NaN] when
        there is no route (or the vehicle state is unavailable) or the car is
        at/past the route end (no gates ahead). Unlike next_waypoint_dist
        (the nearest gate by distance), this is the gate the car reaches next
        while following the route."""
        try:
            if self.vehicle is None or self._route is None:
                return [float("nan")] * 3
            delta = self._route.next_waypoint_delta(
                np.asarray(self.vehicle.state["pos"], float))
            if normalize and self._navigraph is not None:
                return self._navigraph.normalize_world(delta, center=False)
            return delta
        except Exception:
            return [float("nan")] * 3
    def route_geometry(self):
        """The route's world-coordinate geometry for offline recording / video
        rendering: a dict with ``centerline`` (N, 3), ``waypoints`` (M, 3) and
        ``gate_s`` (M,) (each gate's arc length along the route, so the
        offline video can replay the live gate-state logic) from the current
        route (Route.centerline / Route.waypoints / Route.gate_s), each None
        when the route lacks it, or None when there is no route. The route is
        fixed for the episode, so a caller records it once (see the
        collector)."""
        route = self._route
        if route is None:
            return None
        centerline = route.centerline
        waypoints = route.waypoints
        gate_s = route.gate_s
        if centerline is None and waypoints is None:
            return None
        return {
            "centerline": to_cpu(centerline) if centerline is not None else None,
            "waypoints": to_cpu(waypoints) if waypoints is not None else None,
            "gate_s": to_cpu(gate_s) if gate_s is not None else None,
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
            pos = to_cpu(np.asarray(state["pos"], float))
            fwd, left = car_grid_axes(state, angle=self._bev_rotation_angle())
            return (pos, to_cpu(fwd), to_cpu(left))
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
        segments) at the spawn step for the whole episode. A CPU tuple, no GPU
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
        """Store the on-road determination for the current step (see
        _on_road_cached)."""
        self._on_road_step = self._step_key()
        self._on_road_value = value

    def _on_road_cached(self):
        """The on-road determination (a plain bool) for the current step,
        computed once and shared by _bev_up / _remove_road_surface (each would
        otherwise re-run the same strict navigraph check - a GPU sync).

        on_road (the env's per-step call, which runs before get_obs) stores
        its result here; a stale key (a different time or pose - e.g. a call
        before the first poll, or after a reset) recomputes, so the result is
        never older than the pose. None when the vehicle / navigraph is
        unavailable (treated as off-road by the callers)."""
        key = self._step_key()
        if key is not None and self._on_road_step == key:
            return self._on_road_value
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
        self._set_on_road(value)
        return value

    def _nearby_sel(self):
        """The nearby-segment mask (Navigraph.nearby, the LIDAR_MAX_DIST /
        ROAD_BEV_Z_TOL filter) for the current step, computed once and shared
        by _on_road_cached / _remove_road_surface (each would otherwise re-run
        the same query - a GPU sync). None when the vehicle / navigraph is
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

    def _road_grid(self):
        """The road network around the car as a (BEV_N, BEV_N) grid (1.0 =
        drivable), rasterized on the same axes as this step's LiDAR BEV.

        Cached per step (keyed on the State time and pose, like the on-road
        determination and the nearby-segment mask) and shared with the beam
        trace, so the road surface is rasterized once and reused instead of
        being re-derived inside the fill. None when there is no road cache or no
        vehicle (the trace then has no road to protect).
        """
        key = self._step_key()
        if key is not None and self._road_step == key:
            return self._road_value
        value = None
        try:
            if self.vehicle is not None and self._navigraph is not None:
                state = self.vehicle.state
                fwd, left = car_grid_axes(
                    state, angle=self._bev_rotation_angle())
                value = self._navigraph.to_bev(
                    state["pos"], fwd=fwd, left=left, sel=self._nearby_sel())
        except Exception:
            value = None
        self._road_step = key
        self._road_value = value
        return value

    def on_road(self, fast_track=True, centerline_dist=None):
        """Whether the car is on the road (a bool) for the current pose.

        Fast-track (default): within ON_ROAD_FAST_TRACK_DIST of the road
        centerline the car is on the road, so the determination defaults to
        True without the strict edge check. Pass ``centerline_dist`` (metres,
        NaN when off-road) to reuse an already-computed distance (the env
        computes one for the reward every step). Otherwise (or with
        fast_track=False) the strict navigraph check applies (within
        ON_ROAD_TOL of the road surface of any nearby segment, see
        roads.Navigraph.is_on_road). The navigraph is fetched once and cached,
        so this is a pure in-memory computation. None when
        the vehicle / navigraph is unavailable or the read fails. Shown in the
        debug window. The result is cached per step (see _on_road_cached), so
        _bev_up and _remove_road_surface reuse it instead of re-running the
        same check.
        It is not an observation channel: the reward uses it as the off-road
        penalty."""
        try:
            if self.vehicle is None or self.beamng is None:
                return None
            if self._navigraph is None:
                self._navigraph = get_navigraph(self.beamng)
            if fast_track:
                if centerline_dist is None:
                    centerline_dist = self.road_centerline_dist()
                # NaN (no road nearby / no navigraph) compares False and falls
                # through to the strict check
                if centerline_dist < ON_ROAD_FAST_TRACK_DIST:
                    self._set_on_road(True)
                    return True
            state = self.vehicle.state
            pos = np.asarray(state["pos"], float)
            value = bool(self._navigraph.is_on_road(pos, sel=self._nearby_sel()))
            self._set_on_road(value)
            return value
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

        # the LiDAR path runs on its own non-blocking CUDA stream when cupy is
        # used (a null context otherwise); the stream is synced before the
        # result is read back to the CPU
        use_device()
        with (self._pc_stream or nullcontext()):
            # the BEV-frame rotation (the road-normal up when on-road, the
            # world up off-road - see _bev_up), computed once and shared by the
            # road-surface removal and the LiDAR BEV (both transform the point
            # cloud into the BEV frame; car_bev_rotation does H2D copies of the
            # State vectors, so computing it twice per step is wasteful)
            rot = car_bev_rotation(self.vehicle.state, up=self._bev_up())
            # the grid rotation this step (the travel-direction alignment, frozen
            # to the previous step's rotation on a damaged step, see
            # _bev_rotation_angle); shared by the LiDAR BEV and the road grids so
            # they all use the same axes
            angle = self._bev_rotation_angle(drift)
            # the LiDAR point cloud with the road surface removed (the returns
            # within ROAD_SURFACE_TOL of the road surface are dropped on-road),
            # so the BEV reads the road as empty (road level) and only the
            # obstacles (returns above the road) as returns; off-road the
            # road-surface drop is skipped (raw terrain height). It returns the
            # BEV-frame points, so lidar_bev skips the transform and the
            # car-body mask
            pc = self._remove_road_surface(self.poll_lidar_points(), rot, drift)
            # the LiDAR bins its cloud into the 256x256 grid and the observation
            # is the pooling of that grid down to BEV_N (obs.downscale_bev): the
            # highest return in every block, so a thin wall covering only part
            # of a cell still reads as an obstacle
            bev = bev_to_obs(downscale_bev(lidar_bev(
                pc, self.vehicle.state, drift, n=BEV_N_RAW, rot=rot,
                rotation_angle=angle, in_car_frame=True)))
        if self._pc_stream is not None:
            self._pc_stream.synchronize()

        # the observation is computed on the active backend (the GPU when
        # cupy is used); move it back to the CPU so the callbacks and the
        # rest of the stack keep seeing plain numpy arrays
        bev = to_cpu(bev)
        # the beams turn the grid into the map the policy drives by: every
        # surface a beam hits shadows the space behind it out to the edge of the
        # grid, the road that reaches the car excepted (wrappers.beam_traced_bev);
        # the road grid is the per-step one the rig already rasterized for the
        # on-road checks and the LiDAR filtering, so it is not built a second time
        bev = to_cpu(beam_traced_bev(bev, self._road_grid()))
        self._last_bev = bev

        obs = {
            "rpm":         np.clip(np.array([e["rpm"] / e["maxrpm"]], np.float32), 0.0, 1.0),
            "imu_acc":     acc,
            "imu_angvel":  angvel,
            "drift_angle": np.clip(np.array([drift["angle"] / ANGLE_MAX], np.float32), -1.0, 1.0),
            "airspeed":    np.array([min(AIRSPEED_MAX_KPH, drift["airSpeed"]) / AIRSPEED_MAX_KPH], np.float32),
            "is_shifting": np.array([1.0 if e["is_shifting"] else 0.0], np.float32),
            "gear":        np.array([(float(e["gear"]) + 1.0) / (MAX_GEAR + 1.0)], np.float32),
            "ffb":         np.array([self.read_ffb()], np.float32),
            "steering":    np.clip(np.array([wheel_position_deg(e.get("steering", 0.0))
                                            / self.steering_wheel_lock],
                                           np.float32), -1.0, 1.0),
            "bev":         bev,
        }
        return {k: to_cpu(v) for k, v in obs.items()}
