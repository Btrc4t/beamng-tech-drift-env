# beamng-tech-drift-env

A Gymnasium environment for drifting in BeamNG.tech (v0.39). It drives a
spawned car through a BeamNG.tech level (default `west_coast_usa`), provides
an observation space of sensors (LiDAR, IMU, electrics, force feedback) at the
game's physics rate, and exposes a continuous action space (steering, brake,
parking brake, gear selection).

This package is the environment used by the
[drift-ai](https://github.com/Btrc4t/beamng-tech-drift-ai) project, which
checks it out as a git submodule. See the
[drift-ai README](https://github.com/Btrc4t/beamng-tech-drift-ai/blob/dev/README.md)
for the full workflow around it: data collection, curation, online and
offline training, and live driving.

## Installation

You need Python 3.12+ and a copy of BeamNG.tech v0.39 (licensed) on disk (the
env reads its install path from the `BNG_HOME` environment variable, or from
the repo's `env-drift-tools` file when that variable is not set).

In the drift-ai project this package is installed editable by `uv sync`, so
there is nothing to run here. Standalone:

```sh
uv sync                     # or: pip install -e .
# optional extras:
uv sync --extra debug       # live cv2 debug window (opencv-python)
uv sync --extra dev         # pytest, pre-commit, ruff
```

## Usage

```python
import gymnasium as gym

env = gym.make("beamng_tech_env/BeamNGTech-v0.39")
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

The constructor takes:

- `human_mode` - a person drives (wheel/pedals/keyboard); the env sends no
  control and reads the applied action back from the game
- `ai_mode` - the game's built-in AI drives the car (for data collection;
  `ai_speed` and `ai_aggression` tune it). The car is put on the arcade
  gearbox, which the built-in AI needs in order to shift at all, and it is
  re-applied whenever the game switches it back. The AI is handed the car at
  the end of the reset, since setting its mode starts it driving at once, so
  an episode always begins at the spawn with the car parked
- `host`, `tcom_port` - where the game's tcom server listens
  (default: `localhost`, the package's `TCOM_PORT`)
- `launch` - launch the game if it is not running (default: true)

The action is a flat vector: one `[0, 1]` steering axis per direction (left and
right), one `[0, 1]` brake pedal, one `[0, 1]` parking-brake pedal, and one
`[0, 1]` value per allowed gear - reverse and gears 1-4. The larger steering
axis is the one applied, at its own value, so the wheel lands at `max(left,
right)` times the car's wheel lock towards the side that has it and an equal
pair leaves it centred; the whole range from full left to full right
is reachable in one step. There is no separate throttle pedal: the gear value
that selects a gear also carries the throttle, with its engaged band from
`GEAR_ENGAGE` (0.2) up to 1.0 stretched over the whole 0-1 pedal range, so a
gear can be held with the throttle shut at the bottom of that band. Only the
pedal that wins is applied. The
observation is a `Dict` with one key per sensor
channel: `rpm`, `imu_acc`, `imu_angvel`, `drift_angle`, `airspeed`, `is_shifting`,
`gear`, `ffb` (force feedback), `steering` (the wheel position, normalised by that
car's wheel lock), and `bev` (the LiDAR bird's-eye view: a 64x64 `uint8`
height map centred on the street level under the car - 128 is the road surface,
255 is 3 m above it and 0 is 3 m below, mapped linearly onto 0-255 (one step
being ~2.4 cm, so a curb stands a few steps out of the road). The planned route's
centerline is painted on that grid at 0 wherever the road is clear: a cell of
the line that reads above the street level - a curb, a wall, another car - keeps
its LiDAR value, so the line never hides an obstacle). Only the stretch of the
route the car is on is painted: another part of the same route that comes back
into LiDAR range (a hairpin, a road the route returns onto) is not the line
being driven and stays unpainted.

A second env id, `beamng_tech_env/BeamNGReplay-v0.39`, replays a recorded
`.rpl` file through the same observation pipeline (again for data collection).

## Observation wrappers

`beamng_tech_env/wrappers.py` adds optional channels on top of the base
observation (the wrapped env is untouched):

- `RouteObsWrapper` - the route channels, the debug window's ATTACK / TURN /
  TARGET normalized into `[-1, 1]`: `attack` (the attack angle on the route
  centerline, -180..180 deg -> -1..1), `turn` (the signed turn of the next
  `TURN_AHEAD_M` (10 m) of route centerline - the heading the road gains across
  that stretch, metre by metre, so a corner counts only for the part the span
  reaches - normalized like `attack`; positive is a
  left turn) and `speed` (the car's airspeed minus the speed the route asks for
  at this pose, divided by that speed times `SPEED_TOLERANCE`, so it is at its
  limit exactly where the speed reward for the mismatch is). With no route they
  read the neutral (zero) values. The remote game server applies it, so the
  channels cross the network with the observation.
- `BeamsWrapper` - swaps the `bev` image for `beams`: 20 ultrasonic-style
  radial distances (see the module docstring), the first raised LiDAR return
  along each of the 20 bearings, measured on the raw 256x256 grid the point
  cloud is binned into so an edge lands on a boundary 0.3125 m apart. A bearing
  whose ray meets nothing reads the full range, and one that runs off the
  route's road is cut at the edge of that road.

The training commands use `RouteObsWrapper` by default (the BEV image plus
the route channels); `--beams` swaps the BEV for the beams, and
`--no-route-obs` (online) drops the route channels.

More details are available on the training project page: [BeamNG.tech Drift AI](https://btrc4t.github.io/beamng-tech-drift-ai/)

## Remote env (ZeroMQ)

The tcom interaction loop must run on the machine that hosts the game
(the LiDAR reads from shared memory there). `host_game.py` hosts a game
instance and serves the env over a ZeroMQ REP socket, so a training host
can step it from another machine:

```sh
./host_game.py <ip> [zmq_port] [--debug-window]
```

On the training host, `RemoteBeamNGEnv` (in `beamng_tech_env.envs.remote`)
is a drop-in gymnasium env with the same action/observation spaces, and
`BeamNGTechHostedVectorEnv` wraps several game hosts in a vector env.

## Tests

The test suite lives in `tests/`. The pure-math tests run without the
game; the env and benchmark tests (marked `game`) launch BeamNG.drive once
per session and need `BNG_HOME` plus a display.

```sh
pytest -m "not game"   # fast tests only
pytest                 # everything, including the game tests
```
