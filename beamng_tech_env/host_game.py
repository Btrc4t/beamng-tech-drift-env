#!/usr/bin/env python3
"""Host a BeamNG.tech instance and serve its env over ZeroMQ.

Runs on the game's host. It owns the game (launches and recovers it, via the
env) and serves the drive env over a ZeroMQ REP socket, so the training host
can step it from another machine. The LiDAR reads from shared memory, which
only exists on this host, so the tcom interaction loop (and the observation
build) must run here; only the small observation crosses the network. The
tcom port stays internal to this host - the ZeroMQ port is the only external
interface.

    ./host_game.py <ip> [zmq_port] [--debug-window]

The game runs until Ctrl+C (which stops it for good). The ZeroMQ port
defaults to 5555. ``--debug-window`` shows a live cv2 debug window (BEV +
beams + telemetry) on this host. Needs DISPLAY and XAUTHORITY set in your
shell (see env-drift-tools); machine-specific paths (BNG_HOME) are read from
env-drift-tools next to this script. The python used is the project's uv
virtualenv (``.venv``, or ``VENV_PATH`` if you set one).
"""

import os
import re
import sys
import time


def log(msg):
    print(f"[host_game] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_tools():
    """Read the ``export KEY=VALUE`` pairs from env-drift-tools (next to this
    script): machine-specific paths (BNG_HOME)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env-drift-tools")
    tools = {}
    try:
        with open(path) as fh:
            for line in fh:
                m = re.match(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(\S+)", line)
                if m:
                    tools[m.group(1)] = m.group(2)
    except OSError:
        pass
    return tools


def venv_candidates():
    """Virtualenvs to try, in order: ``VENV_PATH``, the ``.venv`` next to this
    script (what ``uv sync`` creates), the ``.venv`` in the working directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    override = os.environ.get("VENV_PATH") or load_tools().get("VENV_PATH")
    return [override, os.path.join(here, ".venv"), os.path.join(os.getcwd(), ".venv")]


def use_venv_python():
    """Re-exec under the virtualenv's python (the env needs beamngpy and pyzmq)."""
    if sys.prefix != sys.base_prefix:
        return   # already running inside a virtualenv
    for venv in venv_candidates():
        venv_python = os.path.join(venv, "bin", "python") if venv else ""
        if venv and os.path.isfile(venv_python):
            os.execv(venv_python, [venv_python, os.path.abspath(__file__)] + sys.argv[1:])
    sys.exit("error: no virtualenv found; run 'uv sync' (or set VENV_PATH)")


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Host a BeamNG.tech instance and serve its env over ZeroMQ.")
    parser.add_argument("ip", help="the IP to bind the ZeroMQ socket to")
    parser.add_argument("zmq_port", nargs="?", type=int, default=None,
                        help="the ZeroMQ port (default: the env's ZMQ_PORT)")
    parser.add_argument("--debug-window", action="store_true",
                        help="show a live cv2 debug window (BEV + beams + "
                             "telemetry) on this host")
    parser.add_argument("--road-3d", action="store_true",
                        help="add the road the route runs on to every observation "
                             "as geometry (the road_front and road_back channels: "
                             "the route sampled every 5 m, each waypoint carrying "
                             "its left and right road margin point in the car's "
                             "frame), computed on this host so it crosses the "
                             "network with the obs")
    parser.add_argument("--distance-cap-kmh", type=float, default=None,
                        help="the speed (kph) beyond which the route-progress "
                             "reward stops growing (default 50; 0 removes the "
                             "cap) - the reward is computed here, on the host")
    parser.add_argument("--idle-spawn-chance", type=float, default=None,
                        help="when an episode is cut because the car has been "
                             "idling, the chance it also gives up its respawn "
                             "pose and starts the next one on a fresh pin of the "
                             "road network "
                             "(default 0.05; 0 always resumes where it stopped) "
                             "- the reward is computed here, on the host")
    parser.add_argument("--off-road-mult", type=float, default=None,
                        help="what a step taken off the road the route runs on "
                             "keeps of its reward (default 0, nothing at all; 1 "
                             "pays an off-road step like an on-road one) - the "
                             "reward is computed here, on the host")
    parser.add_argument("--no-off-road-termination", action="store_true",
                        help="do not end an agent's episode once it has been off "
                             "the road it is meant to drive for "
                             "OFFROAD_TERMINATION_STEPS steps in a row: the car "
                             "keeps driving, those steps still pay nothing, and "
                             "the episode still ends on damage or the route and "
                             "reward timeouts - the termination is decided here, "
                             "on the host")
    parser.add_argument("--route-walk", action="store_true",
                        help="build each episode's route by walking connected road "
                             "sections from the spawn, turning left or right at "
                             "every junction and going straight on where there is "
                             "no turn, skipping the links the graph draws between "
                             "roads running side by side, until ROUTE_WALK_LENGTH "
                             "(1800 m) of road is covered; the game is shown the "
                             "stretch of road ahead of the car, pinned to the "
                             "sections the walk took - the route is planned here, "
                             "on the host")
    args = parser.parse_args()
    ip = args.ip

    use_venv_python()
    for module in ("beamng_tech_env", "zmq"):
        try:
            __import__(module)   # fail early if the env or pyzmq is missing
        except ImportError as err:
            sys.exit(f"error: {err.name} not available under {sys.executable}; "
                     f"run 'uv sync' first")
    bng_home = os.environ.get("BNG_HOME") or load_tools().get("BNG_HOME")
    if not bng_home:
        sys.exit("error: BNG_HOME not set (is env-drift-tools next to this script?)")

    # the server owns the game (launches and recovers it) and serves the env
    # over ZeroMQ; the tcom port stays internal to this host
    from beamng_tech_env.envs.remote import ZMQ_PORT, RemoteGameServer
    zmq_port = args.zmq_port if args.zmq_port is not None else ZMQ_PORT
    server = RemoteGameServer(zmq_port=zmq_port, debug_window=args.debug_window,
                              distance_cap_kmh=args.distance_cap_kmh,
                              idle_spawn_chance=args.idle_spawn_chance,
                              off_road_termination=not args.no_off_road_termination,
                              off_road_mult=args.off_road_mult,
                              route_walk=args.route_walk,
                              road3d=args.road_3d)
    log(f"serving the env on {ip}:{zmq_port}"
        + (" (debug window on)" if args.debug_window else "")
        + " (Ctrl+C to stop)")
    try:
        server.run()
    except KeyboardInterrupt:
        log("stopping")
    finally:
        server.close()


if __name__ == "__main__":
    main()
