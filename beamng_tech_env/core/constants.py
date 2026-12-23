"""Shared constants for the BeamNG.tech drift environments.

The drive and replay environments share one source of truth for the tuning
values, sensor limits and tcom ports.

The array-valued data (BEAM_ANGLES, the gear one-hot) is plain numpy: it is
small and shared with every caller (the env's action encoding, the dataset,
the debug window).
"""

import numpy as np

# general limits
DAMAGE_LIMIT = 10  # damage above this ends the episode: light contact is tolerated
EPISODE_TIMEOUT = 60.0
FPS = 20  # physics tick rate (fixed by the engine, step(1) = 50 ms of sim time)
TICK_DT = 1.0 / FPS  # one physics tick in seconds (0.05 s)
RENDER_FPS = (
    120  # render loop rate: how often the game's main loop wakes up to process socket requests
)
REALTIME_FPS_LIMIT = 40  # render cap used for real-time (1x) pacing, see GameDriver.set_realtime
FPS_FACTOR = 1
TCOM_PORT = 25252  # tcom port: connect to a game here, or launch one on it
# the map the environments drive on, a BeamNG.tech level name; the envs take it
# as an argument, this is only the default
DEFAULT_LEVEL = "italy"
# route progress reward: a signed reward on the change in arc length along the
# route (the arc length of the route point nearest the car), positive when the
# car advances forward along the route and negative when it falls back (the
# delta is clamped to the distance travelled in the step, so a jump of the
# nearest route point cannot produce a spike)
WAYPOINT_RATE = 0.75  # reward per metre of route progress
# distance-reward ceiling: route progress pays only up to the metres the car can
# cover in one tick at this speed, so once it is faster than 50 kph, driving
# faster earns no extra distance reward per step (the drift term still does).
# Without a ceiling the distance term grows with speed, which trains the agent
# to floor the throttle instead of holding a drift. 0 = no ceiling.
DISTANCE_REWARD_MAX_KMH = 50.0
DISTANCE_REWARD_MAX_DELTA = DISTANCE_REWARD_MAX_KMH / 3.6 * TICK_DT  # m per tick
# drifting: this fraction of the drift score added this step becomes reward, up
# to DRIFT_REWARD_MAX per step
DRIFT_REWARD_PCT = 0.25
DRIFT_REWARD_MAX = 0.8  # reward ceiling from drifting in a single step
# route speed (the pure-pursuit-style term in reward.compute_reward): the route
# has an ideal speed for where it is - the ceiling on a straight, lower the
# tighter the corner coming up - and the step pays for matching it rather than
# for going as fast as possible. The ideal speed is the slowest bend in the
# lookahead window reached at sqrt(corner speed^2 + 2 * BRAKE_ACCEL * distance to
# it), clamped to this band so a hairpin never asks
# for a standstill and a long straight never asks for more than the car can hold
IDEAL_SPEED_MAX_KPH = 100.0  # kph, the ideal speed of a straight
IDEAL_SPEED_MIN_KPH = 15.0  # kph, the ideal speed of the tightest corner
# the lateral acceleration (m/s^2) a corner of a given radius is taken at:
# 8 m/s^2 puts a 20 m corner at ~45 kph and a 40 m one at ~64 kph, and a long
# straight (radius in the hundreds of metres) at the ceiling
CORNER_LAT_ACCEL = 8.0
# how far ahead of the car the route is read for its tightest corner: the window
# reaches at least the distance a car at the ceiling speed needs to brake down to
# the slowest corner speed the route can ask for, plus LOOKAHEAD_MIN_M of slack,
# capped at LOOKAHEAD_MAX_M - a corner is in view as soon as slowing for it stops
# being possible, not when it is already in front of the car
LOOKAHEAD_MIN_M = 12.0  # (m)
LOOKAHEAD_MAX_M = 100.0  # (m)
# the acceleration (m/s^2) the car is assumed to have on the approach to, and
# out of, a bend: a corner d metres away is reached at sqrt(corner speed^2 + 2 *
# BRAKE_ACCEL * d) - braking in time for one ahead, speeding up since one just
# driven - so the speed the route asks for ramps with distance instead of
# snapping to the corner speed the moment a bend enters the window. 3.5 m/s^2 is
# close to what the recorded human driving actually manages: the median step
# that slows the car decelerates 2.3 m/s^2, and only one in seven brakes as hard
# as 6
BRAKE_ACCEL = 3.5  # (m/s^2)
# the length of route (metres of arc) a corner is read from: each point in the
# lookahead window gets its radius fitted to the samples this far on either side
# of it, which is short enough to read a tight corner as itself instead of
# averaging it into the straight leading into it
CORNER_READ_M = 10.0
# the speed-matching term: SPEED_REWARD_MAX when the car's airspeed equals the
# route's ideal speed, falling linearly to 0 once it is that much (a fraction of
# the ideal speed) over or under it. Half the ideal speed is generous enough to
# let a drift carry through a corner while still punishing a car that floors it
# on a straight or stalls out in a bend
SPEED_REWARD_MAX = 0.5
SPEED_TOLERANCE = 0.5
# reward deadband: a total whose absolute value is below this is rounded to 0.
# It is meant for the per-step jitter of a parked car (a parked car drifts well
# under a centimetre of route progress, which at WAYPOINT_RATE is under 0.01 of
# reward), not for slow driving: anything above it is real movement, forward or
# backward, and has to reach the agent with its sign.
REWARD_DEADBAND = 0.005
# a gear selected with the throttle open is driving, however slowly: the step is
# paid this fixed amount whatever its speed or route progress, so a car crawling
# out of a hairpin is credited for driving rather than scoring nothing (see
# reward.driving_bonus)
DRIVING_REWARD = 0.03  # (reward) per step with a gear engaged and the throttle open
DRIVING_THROTTLE_MIN = 0.05  # (fraction) throttle below this is a shut pedal
# waypoint merging: consecutive route waypoints (gates) closer than this are
# merged at their midpoint (a graph node boundary can land within a couple of
# metres of a 10 m grid target, and two nearly coincident gates are a
# degenerate target and a degenerate spawn orientation)
WAYPOINT_MERGE_DIST = 2.0  # (m)
# debug window: only the next waypoints (gates) within this route distance of
# the car are sent to the window (the cleared gates behind it and the far
# gates ahead are dropped), so the window draws the near future of the route,
# not the whole thing (see rig.route_waypoints / Route.active_gates)
WAYPOINT_DEBUG_MAX_DIST = 100.0  # (m of route)
# route start skip: the route's leading waypoints (gates) are treated as
# already passed. Two things decide how many: the game's pathfinding can start
# with a segment that runs backwards from the spawn (its start snap lands
# behind the car), so the car would drive backwards through the first waypoints
# before heading to the goal; and a fixed skip would make every episode start
# at the same point of the route.
# The provably doubled-back opening is always cut first: the route is walked
# forward and cut at the first waypoint (of at most ROUTE_SKIP_WAYPOINTS) where
# it either turns more than ROUTE_SKIP_TURN_ANGLE, or at the turnaround of the
# earliest stretch the route runs back over (see ROUTE_DOUBLE_DIST and
# core.roads.Route.overlaps below). A tail that doubles back again is cut the
# same way. On top of that a random number of further waypoints is skipped,
# so each episode starts partway down its route - a cut is only taken when the
# tail it leaves is still longer than ROUTE_MIN_LENGTH, so a full episode cannot
# traverse it. The two together never exceed ROUTE_SKIP_WAYPOINTS. The car then
# spawns at the cut waypoint, facing along the tail's first stretch of
# centerline (see BeamNGTechEnv._apply_route_skip and _orient_to_route)
ROUTE_SKIP_WAYPOINTS = 29
# the waypoint turn (deg) that counts as the end of the backwards segment
ROUTE_SKIP_TURN_ANGLE = 90.0
# how far (metres of route) down the route the car is placed at the start of an
# episode. The spawn pose is the route's first point, and the route's road
# surface - the raster the on-road test reads (see Route.road_surface) - starts
# there, so a car dropped exactly on it has nothing behind it: on a banked or
# sloping pin gravity alone slides it past that edge in a single step and the
# episode is reset before the car has done anything (see
# OFFROAD_TERMINATION_STEPS). A metre down the centerline puts road on both
# sides of the car (see BeamNGTechEnv._spawn_on_route)
SPAWN_ROUTE_OFFSET_M = 1.0  # (m of route)
# how far (metres of route) down a walked route the car is placed when the walk
# never leaves the section its spawn pin sits on - a route that is one straight
# stretch of road, where running the whole of it would leave the car nothing to
# drive (see BeamNGTechEnv._plan_walk_route and _spawn_on_route). Otherwise the
# car is dropped at the junction where that section ends and the next begins
ROUTE_WALK_SPAWN_OFFSET_M = 5.0  # (m of route)
# how close (metres) two stretches of the same route have to be for the route to
# be counted as running back over ground it already ran through. The car's BEV
# scan reaches LIDAR_MAX_DIST metres in every direction, so stretches further
# apart than this never land in the same scan; stretches this close are the
# "two routes" the debug window shows
ROUTE_DOUBLE_DIST = 20.0
# the whole-route version of the same check (core.roads.Route.overlaps): every
# point of the route's dense centerline is matched against every other point that
# lands in the same patch of world - the points are bucketed into a grid of cells
# ROUTE_DOUBLE_DIST wide - instead of only the gates, so a fold that falls
# between gates is still found. Two points are a fold when they are within
# ``max_dist`` of each other in the world, at the same height (a road under a
# bridge is not the same ground), more than ROUTE_DOUBLE_ARC metres of arc apart
# (the points either side of any point are always close, so proximity alone says
# nothing), and running along nearly the same line, whichever way each stretch
# points: a route that only crosses its own path at a junction is not a fold
ROUTE_DOUBLE_ARC = 30.0  # (m of arc)
# how far (deg) the two stretches may be from parallel and still be the same
# ground: an out and back (180 deg apart) and a retrace in the same direction
# (0 deg apart) both count, a crossing at a right angle does not
ROUTE_DOUBLE_TURN_ANGLE = 45.0  # (deg from parallel)
ROUTE_DOUBLE_Z_TOL = 3.0  # (m of height)
# the spacing (metres of centerline) the fold check samples the route at: fine
# enough to catch a fold one BEV window can show, coarse enough to keep the
# search cheap on a several kilometre route
ROUTE_DOUBLE_SAMPLE = 5.0  # (m of centerline)
# the length (metres of ground) a fold has to have on both of its stretches to
# count: a route that brushes a part of itself at one point is not ground the car
# drives twice
ROUTE_DOUBLE_RUN = 20.0  # (m)
# route length: the driven route (after the start skip) must be long enough
# that a full EPISODE_TIMEOUT run cannot traverse it, so an episode ends on
# the timer rather than at the route end; _plan_route retries with fresh
# random goals until a route is long enough (past the cap it keeps the
# longest route found). Half ROUTE_MAX_SPEED (the fastest the fixed car can go)
# is the fastest a drift run realistically holds, so 1.8 km is well beyond what
# a 60 s episode covers.
ROUTE_MAX_SPEED = 60.0  # m/s (~216 kph, above the fixed car's top speed)
ROUTE_MIN_LENGTH = (ROUTE_MAX_SPEED / 2) * EPISODE_TIMEOUT  # 1800 m
# route planning: the max goal pins _plan_route tries before settling for the
# cleanest, longest route found (or giving up - no route)
ROUTE_PLAN_ATTEMPTS = 10
# route walking (--route-walk): instead of a route the game plans between two
# pins, the episode's route is walked along the network from the spawn: at every
# junction the walk takes a left or a right turn, and where a junction has no
# turn left it carries straight on along the road it is on, until it has covered
# ROUTE_WALK_LENGTH metres of road. It never walks the same road twice, and when
# a junction has no road left to walk it steps back to the last one that does and
# continues from there. A start that still dead-ends before the target length is
# tried again with a fresh random order, and the longest of those walks is the
# route.
ROUTE_WALK_LENGTH = ROUTE_MIN_LENGTH  # 1800 m
# how far (deg) from the direction the walk came in on still counts as going
# straight: an option within this angle of the incoming heading is not a turn, so
# the walk only takes it when the junction has no turn left
ROUTE_WALK_STRAIGHT_DEG = 30.0
# a turn sharper than this is a U-turn back along the road just walked, which is
# neither a left nor a right turn: a hairpin this tight is not a road the car can
# follow, it is the graph doubling back on itself
ROUTE_WALK_MAX_TURN_DEG = 120.0
# how many walks a walk start is tried with before the longest one is kept
ROUTE_WALK_ATTEMPTS = 6
# a walk that reaches less than this is not a route at all: the spawn sits on a
# stretch of road the graph only joins to the rest of the network by links the car
# cannot drive on, so the walk comes back after a couple of sections and the
# episode gets a stub to drive. Such a spawn is passed over for another pin (see
# Navigraph.walkable_pin_indices) instead of handed to the car
ROUTE_WALK_MIN_ACCEPT_M = 600.0
# the most sections a walked route may be cut into, however short they are: each
# one is handed to the game's navigation as the car reaches it, so this also caps
# how many route updates an episode makes
ROUTE_WALK_MAX_SECTIONS = 120
# the navigraph also links roads that run side by side - the two carriageways of
# a divided road, a street and the one next to it - even where a wall or a median
# keeps them apart. A walk that takes such a link leaves the road it was on for one
# it cannot reach, and the episode is unsolvable from there. A link is one when it
# joins two roads pointing the same way (within ROUTE_WALK_PARALLEL_DEG), runs
# neither of them (its angle to each is at least ROUTE_WALK_ACROSS_DEG, so it goes
# across the gap rather than along a road), and the roads are further apart than
# ROUTE_WALK_PARALLEL_GAP_M. A node whose arms are further apart than
# ROUTE_WALK_JUNCTION_DEG is a junction rather than a point along one road, so a
# link ending there is a real turn onto the crossing road
ROUTE_WALK_PARALLEL_DEG = 20.0
ROUTE_WALK_ACROSS_DEG = 15.0
ROUTE_WALK_PARALLEL_GAP_M = 5.0
ROUTE_WALK_JUNCTION_DEG = 30.0
# the graph also carries links that run clean over a road without joining it: no
# node of the network sits where they cross. Those are not roads either, so a
# crossing is a link only when the two segments meet within ROUTE_WALK_CROSSING_Z_M
# of each other (an overpass is a real road) and no graph node is within
# ROUTE_WALK_CROSSING_NODE_M of the crossing
ROUTE_WALK_CROSSING_Z_M = 1.5
ROUTE_WALK_CROSSING_NODE_M = 3.0
# a turn is only drivable if the road on either side of the junction is long
# enough to carry it: an arc turning ang degrees at radius r runs r * ang metres
# of road, so a section shorter than that at this tightest radius is a corner cut
# into too little space for the car to get through
ROUTE_WALK_MIN_TURN_RADIUS_M = 6.0

# how much of the route stays in play around the car: the road it has driven past,
# and the road further ahead than this, are forgotten, so a route that comes back
# near ground it has already driven - or near ground it will drive much later - is
# measured against the stretch the car is on rather than that one
ROUTE_MEMORY_BEHIND_M = 40.0
ROUTE_MEMORY_AHEAD_M = 40.0

# how much of the route the in-game display shows at a time: every update pins
# the displayed path to the section ends within this many metres ahead of the
# car, so the road coming up is visible instead of only the section it is on
ROUTE_DISPLAY_LOOKAHEAD_M = 400.0
# the most section ends one display may be pinned to, so the game's route planner
# is never handed a very long chain of fixed nodes. A stretch longer than this is
# cut short rather than thinned: dropping a junction would leave the game to
# pathfind its own road between the two that remain, drawing a route the walk did
# not take
ROUTE_DISPLAY_MAX_WAYPOINTS = 24
# how far ahead of the vehicle the game draws the navigation arrow decals; its
# own default is 120 m, about two seconds of driving at 60 kph
ROUTE_DISPLAY_DECAL_DISTANCE_M = 300.0
# how much of that stretch stays solid, the rest fading out: the game's fade
# starts at 100 m, so a longer stretch asked for without moving it comes out faint
ROUTE_DISPLAY_DECAL_BLEND_M = 240.0
# route pins: an episode's route is no longer built from the level's scenario
# waypoints. The road network is cut into pins - every road segment longer than
# PIN_MIN_SEGMENT, sampled every PIN_SPACING metres along its centerline - and
# the env drops a route on pins picked at random: the car spawns at one pin and
# each leg of the route ends at another (see Navigraph.route_pins and
# BeamNGTechEnv._plan_route). Far pins are likelier picks than near ones, so
# the routes stay long.
PIN_SPACING = 25.0      # (m) spacing of the candidate pin positions
PIN_MIN_SEGMENT = 10.0  # (m) road segments shorter than this carry no pins
# regenerating a route from a recording (data.regenerate --lidar): the route is
# the legs the game's pathfinding plans between the recording's start and end,
# so a leg counts as diverging when the driving strays further than this many
# metres from its centerline - only then is the leg split at that point and the
# two halves planned as routes of their own (core.roads.recording_route). No
# recorded pose in a dataset is allowed to sit further than this from the route
# it was generated for
ROUTE_DIVERGENCE_MAX = 20.0
# route progress: the reward credits progress by projecting the car onto the
# route's centerline along the line through the car perpendicular to it
# (core.roads.Route.progress_on_route). When that perpendicular meets no part
# of the route - the car is past either end of it, or further from it than this
# many metres - there is no progress to credit, the step earns no route reward
# at all, and the episode is truncated: a car that has left the route is no
# longer driving the episode it was given. Same corridor as
# ROUTE_DIVERGENCE_MAX: a recording whose poses stray that far from the route is
# rejected at generation time, so a live car that gets this far off the route
# has really left it
ROUTE_PROGRESS_MAX_DIST = ROUTE_DIVERGENCE_MAX
# how far past the route's first and last point the perpendicular is still
# allowed to land (metres). The route starts at the spawn pose, so a car idling
# a few metres behind it - or one that has just crossed the finish point - is on
# the route, not off it; without this, the perpendicular would miss the end
# segments and cut the episode at the first step
ROUTE_PROGRESS_END_MARGIN = 5.0
# the centerline corridor an agent-driven episode is held inside: the reward
# fades to 0 across this many metres from the route's centerline (see
# reward.compute_reward's corridor factor - full reward on the centerline, half
# at half the corridor, nothing at its edge), and an agent that strays further
# than it ends the episode as a failure, the same way a crash does. It is
# tighter than ROUTE_PROGRESS_MAX_DIST on purpose: the route corridor decides
# whether the car is on the route at all, this one says whether it is still
# driving along it. Human and built-in-AI recording runs are not held to it - a
# drift recording that swings wide of the planned route is still a usable
# recording, so they keep the wider ROUTE_PROGRESS_MAX_DIST
CENTERLINE_CORRIDOR = 15.0  # (m)
# the drift term fades across its own, tighter corridor: a car that slides with
# its tail out but stays within DRIFT_CORRIDOR metres of the centerline is still
# driving the route, so its drift counts in full, and the drift reward is gone by
# the time it is that far off the line. The distance, alignment and speed terms
# keep the wider CENTERLINE_CORRIDOR fade, since making route progress is worth
# something even a little way off the line
DRIFT_CORRIDOR = 5.0  # (m)
# how much of the route's centerline decides which way the spawned car faces
# (see BeamNGTechEnv._orient_to_route and Route.start_direction). The first
# waypoint is the spawn itself, and the next one can be a graph node within a
# metre of it, so facing "the second waypoint" would turn the car on a
# direction that is mostly noise
ROUTE_ORIENT_DIST = 10.0  # (m of route)
# a polyline segment shorter than this is a stitch rather than a stretch the
# route travels: the game's pathfinding joins the car to the nearest graph node
# (and sometimes stitches two nodes a metre apart). Where the car sits on one,
# the route's direction is read off the arc ahead instead (see Route.tangent);
# otherwise a spawn facing along its own route measures as facing back along it
ROUTE_STITCH_MAX = 2.0  # (m of polyline segment)
# how far (metres of arc) the route progress may move from the previous step's
# value. A step moves the car at most a couple of metres, so the centerline
# segment the car is on is found near the last one rather than at the globally
# nearest point: a route that passes close to a part of itself further along
# (a hairpin, a road it comes back onto) would otherwise read the car as being
# a kilometre into its own route, and the reward and the attack angle would be
# measured against the wrong stretch of it (see Route.progress_on_route's
# near_s)
ROUTE_PROGRESS_TRACK_WINDOW = 50.0  # (m of arc)
# a route that runs back over ground it already drove puts two stretches at the
# same place, and the perpendicular from the car meets both at the same distance:
# the one it is on is the stretch its direction of travel runs along (see
# Route.progress_on_route's travel). Below this speed (m/s, about 1 kph) the car
# has no direction worth judging by, so the check is skipped
ROUTE_PROGRESS_TRAVEL_MIN_SPEED = 0.3  # (m/s)
# a car standing where a route runs back over ground it already drove has the
# perpendicular to the route meet two stretches at the same distance. Feet within
# this many metres of the nearest one are the same place, and the stretch the car
# is on is then the one nearest its previous progress (and, when those tie, the
# one its direction of travel runs along) - see Route.progress_on_route
ROUTE_PROGRESS_TIE_DIST = 1.0  # (m)
# the most legs a regenerated route may be joined from: past it the recording is
# rejected rather than given a route the driving does not follow. Drift
# recordings wander enough that the game's plans need a fair number of legs
# before every one of them matches the driving
ROUTE_LEG_LIMIT = 64
# a leg shorter than this (metres of road between its ends) is not worth
# planning: the game's pathfinder has nothing to route between two poses that
# are effectively the same point, so splitting a leg that finely loses the whole
# chain
ROUTE_MIN_LEG_ARC = 5.0
# the most legs the evenly spaced hop chain (core.roads.recording_route) may be
# joined from. Its legs are short stretches of the road the car took, so a
# long recording needs many more of them than the split chain, and the recording
# is only rejected when even those hops fail to match the driving
ROUTE_HOP_LEG_LIMIT = 256

# checkpoint: respawn at the last undamaged pose so a crash doesn't force the
# agent to repeat the whole episode from the start
CHECKPOINT_DAMAGE = 1.0  # damage below this counts as "undamaged"
# spawn verification: damage within this many steps of a spawn means the
# saved spawn point is bad (the car hit something right after spawning), so
# it is invalidated and the next reset drops the car on a fresh pin
SPAWN_DAMAGE_STEPS = 5
# spawn grace: the first steps after a spawn can read a negative total - the
# route progress jitters as the game settles the car, and a respawn pose is
# only re-oriented once the route is planned - so an episode never opens on a
# loss. The floor applies to the step total, not the individual components
SPAWN_GRACE_STEPS = 5  # steps after a spawn whose reward is floored at 0.0
# progress timeout: if the car covers less than this in a rolling window, the
# episode is truncated (it has stopped making forward progress)
PROGRESS_WINDOW_SECONDS = 15.0  # rolling window length (s)
PROGRESS_MIN_DISTANCE = 15.0  # min metres in the window before truncation
# reward floor: if the mean reward per step over a rolling window stays below
# this, the car is doing nothing worth training on (idling, crawling, spinning
# in place), so the episode is truncated. It applies to agent-driven episodes
# only: a human pausing at a junction would end their episode and resume at the
# same pose, re-triggering it at once
REWARD_WINDOW_SECONDS = 5.0  # rolling window length (s)
REWARD_MIN_PER_STEP = 0.05  # mean reward per step below which the episode ends
# how often such an episode also gives up its respawn pose: the car is idling
# where it stopped, so the last undamaged pose is only sometimes worth
# respawning to. 0 always resumes at the pose the episode ended in, 1 always
# starts the next episode on a fresh pin of the road network
IDLE_SPAWN_CHANGE_CHANCE = 0.05  # probability, per idle-truncated episode
# off-road: a step taken while the car is off the road the route runs on (the
# env's on_road determination is False) pays nothing at all - the route terms,
# the driving bonus and the damage penalty are all multiplied by this, and 0
# makes an off-road step worth nothing. Raising it above 0 gives an off-road
# step back some of its reward
OFFROAD_REWARD_MULT = 0.0
# reversing (the drift data's ``reversing`` flag) replaces the route reward
# instead of scaling it: a car moving backwards earns nothing for drifting or for
# forward progress, is paid for how much the attack angle on the centerline closed
# this step (see reward.compute_reward), and is charged for backing up along the
# route at REVERSE_PROGRESS_MULT of the rate a forward step is paid. A 90 deg
# realign is worth 1.8 reward, about two metres of forward progress.
ALIGN_REWARD_RATE = 0.02  # reward per degree of attack-angle reduction
# how much attack-angle change a single step may pay for. The attack angle is
# measured against the route segment nearest the car, so a tangent flip at a
# junction (or a spin) can change it by close to 180 deg in one step; without a
# cap that single step would out-earn a whole episode of driving.
ALIGN_REWARD_MAX_DELTA = 45.0  # deg per step
# a reversing step keeps this fraction of the charge for route progress it lost:
# backing up out of a hairpin is not free, but it is not charged as hard as a
# forward step that drove the wrong way would be
REVERSE_PROGRESS_MULT = 0.5  # (fraction of WAYPOINT_RATE) charged for lost progress while reversing

# tcom has no protocol-level timeout: if the game wedges in an internal
# blocking state (scenario restart, vehicle spawn, vehicle connection),
# every request waits forever. These limits detect that and restart the game.
STEP_TIMEOUT = 10.0  # s; a normal step round trip is well under 1 s
RESET_TIMEOUT = 45.0  # s; a normal reset (restart + respawn) is 5-15 s
SETUP_TIMEOUT = 120.0  # s; a setup on a game that is already running
# the first setup in a process launches the game and loads the map cold, which
# can take several minutes: using the short SETUP_TIMEOUT for it reads a
# slow-but-healthy game as a wedged one, kills it and relaunches it (which costs
# minutes more, and repeats until the game warms up)
FIRST_SETUP_TIMEOUT = 600.0  # s
MAX_HANG_RECOVERIES = 5  # consecutive unresponsive games before giving up
# the last recovery attempt kills the wedged game even when we only connected
# to it (no process handle), then waits this long before reconnecting: a game
# hard-locked in the driver keeps its tcom port open after being killed, and
# reconnecting to that corpse just blocks until the setup timeout again.
FINAL_RECOVERY_WAIT = 10.0  # s
# the game leaks 2 shared-memory fds per LiDAR lifecycle (its C++ removeSensor
# never closes them); once the total fd count approaches the 1024 limit of
# select()'s fd_set, the tcom server's checkMessages() dies with "descriptor
# too large for set size" and the vehicle hangs. A fresh game starts at ~230
# fds, so this restarts the game after ~330 resets. For hosted games the
# budget is applied by host_game.py on the game's host (the training host
# can't read a remote /proc).
MAX_GAME_FDS = 900

# the wheel angle (electrics.steering, in degrees) is divided by the car's
# steering wheel lock to get the normalised value tcom Control expects; this is
# the fallback if the lock can't be read from the game
DEFAULT_STEERING_WHEEL_LOCK = 450.0  # deg

# Steering is one [0, 1] value per direction (STEERING_AXES: left and right).
# The larger axis wins and its own value is the amount, so the wheel goes to
# max(left, right) * lock towards the side of the winner: a pair with no winner
# leaves it centred. The whole range (-lock .. +lock) is reachable, and on a
# 450 deg car full lock is 450 deg.
STEERING_AXES = 2  # the steering axes in the action space (left, right)


def steering_position_from_action(values, lock: float = DEFAULT_STEERING_WHEEL_LOCK) -> float:
    """The wheel angle (deg) an action's steering pair commands.

    The larger steering axis is the one applied, at its own value and towards
    its side (negative = left, positive = right in the wheel's convention),
    scaled by the car's wheel lock. An exact tie has no winner, like an
    ambiguous gear selection, and leaves the wheel centred.

    This is what keeps SB3's clipping harmless: the policy's Gaussian outputs
    saturate at the action bounds, and a policy that drives both axes to 1.0
    nets out to a centred wheel instead of ratcheting to one extreme.

    Recorded data is unaffected by the switch from the difference rule: every
    action written to a dataset raises at most one steering axis, and for such
    a pair the max is the difference.
    """
    left, right = (float(value) for value in np.asarray(values, float)[:STEERING_AXES])
    if right > left:
        ratio = min(1.0, max(0.0, right))
    elif left > right:
        ratio = -min(1.0, max(0.0, left))
    else:
        ratio = 0.0
    return lock * ratio


def steering_action_from_position(deg: float, lock: float = DEFAULT_STEERING_WHEEL_LOCK):
    """Encode a wheel angle (deg) as the action's steering pair.

    The angle lands entirely on the axis of its direction, as a fraction of the
    lock (a centred wheel is [0, 0], full left is [1, 0]). Used to record a wheel
    angle a human or a replay actually had into the action space.
    """
    ratio = max(-1.0, min(1.0, float(deg) / lock))
    return np.array([-ratio if ratio < 0 else 0.0,
                         ratio if ratio > 0 else 0.0], dtype=np.float32)


def wheel_position_deg(electrics_steering) -> float:
    """The wheel position (deg) the car actually has, in the steering action's
    convention (negative = left, positive = right).

    The game stores the wheel angle in the electrics sensor negated relative to
    the steering input it applies (lua/vehicle/hydros.lua: ``electrics.steering
    = -toInputSpace(steeringHydro, steeringHydro.state) * steeringWheelLock``),
    so a wheel turned to the left reads as a positive angle. Negating it back
    keeps the observation and the recorded human action consistent with the
    steering axes the action space sends.
    """
    return -float(electrics_steering or 0.0)


# drift band, mirrored from the game's driftOptions (drift.lua:86-98); the
# airspeed threshold is deliberately lower than the game's 25 kph so a slow car
# can still earn drift reward while it is learning to get moving
DRIFT_MIN_ANGLE = 7.0  # deg, below this is not a drift
DRIFT_MAX_ANGLE = 165.0  # deg, above this is a spin
DRIFT_MIN_AIRSPEED = 10.0  # kph, minimum speed to count as drifting
DRIFT_ANGLE_SPEED_KPH = 5.0  # kph; below this, the drift angle is scaled by speed

# sensor value limits
IMU_ACC_MAX = 20.0  # m/s^2  (~2 g per axis, covers hard drift loads)
IMU_ANGVEL_MAX = 10.0  # rad/s
ANGLE_MAX = 180.0  # drift angle, deg -> [-1, 1]
# route observation channels (wrappers.RouteObsWrapper): the attack angle on
# the route centerline and the turn of the stretch of route just ahead of the
# car, both divided by ROUTE_ANGLE_MAX, and the difference between the car's
# airspeed and the speed the route asks for at this pose, divided by that speed
# times SPEED_TOLERANCE - the same span the speed reward falls across - all
# -> [-1, 1]
ROUTE_ANGLE_MAX = 180.0  # (deg) attack angle / turn ahead -> [-1, 1]
# how far ahead of the car the route is read for the turn channel (m): the
# curvature of the next this-many metres of centerline, so the channel says how
# sharply the road bends just in front of the car rather than how the route
# shapes up over the next few gates
TURN_AHEAD_M = 10.0  # (m)
AIRSPEED_MAX_KPH = 300.0  # kph -> [0, 1]
BEV_N_RAW = 256  # the finer grid a LiDAR cloud could be binned on
BEV_N = 64       # the BEV the observation uses, binned at directly
# the BEV is centred on the car, row 0 straight ahead and row BEV_N // 2 the row
# the car sits in, so its forward half is the first BEV_HALF rows: what a policy
# sees when it is told to look only where the car is heading
BEV_HALF = BEV_N // 2  # rows of the BEV's forward half
# --quarter-bev cuts the sides of that half as well: BEV_SIDE_CUT columns off
# each side, leaving the BEV_HALF x BEV_HALF square of ground straight in front
# of the car, a quarter of the grid
BEV_SIDE_CUT = BEV_N // 4  # columns dropped from each side of the forward half
BEV_QUARTER = BEV_N - 2 * BEV_SIDE_CUT  # columns of the quarter BEV (32)
# ego body box: drops the car's own LiDAR returns at the point-cloud stage.
# x/y are enlarged to cover the full LiDAR-visible body (the roof LiDAR
# catches the spoiler when stopped and the banked front while drifting); the z
# band starts at the body height the roof LiDAR actually sees and runs up to
# just under the BEV height cap, so the roof line, the spoiler and the rear
# window do not survive as phantom returns painted onto the car. Anything
# outside the x/y footprint keeps its points at every height, so the road and
# the low parts of an obstacle that passes through the footprint (a wall's
# base, a curb beside the car) still read as returns.
CAR_LEN, CAR_WID = 6.0, 3.0  # (m) ego footprint: |x| <= CAR_LEN/2, |y| <= CAR_WID/2
CAR_Z_LO, CAR_Z_HI = 1.0, 1.8  # (m) body-height band: returns here are dropped
# cloud lag: the LiDAR cloud sits in shared memory and is written on the game's
# own update schedule, so it is never newer than the pose the grid is built from
# - at best it is one LiDAR update old. At speed the body's returns are then a
# little behind the pose, and the box reaches that much further to the rear
# (capped) so the trailing edge does not leak into the grid as a phantom return
# behind the car.
CAR_MASK_LAG_S = 0.05  # (s)
CAR_MASK_LAG_MAX = 2.5  # (m) cap on the extra rear reach of the body box
# the BEV's height axis is centred on the local street level (the road surface
# under the car): the street sits in the middle of the uint8 scale, so a reading
# above it is something standing over the road (a curb, a wall base, another
# car) and a reading below it is something under it - the scale has room for
# both. The LiDAR never reads below BEV_MIN_LEVEL, so the bottom of the scale is
# free for the route markers: a cell in the corridor band is the road the route
# runs on, never a low return, and one height step means the same thing above
# the street as below it. The axis reaches BEV_Z_RANGE metres above the street and BEV_DOWN_RANGE
# metres below it, and anything deeper reads the floor. The road surface itself
# is dropped from the point cloud, so an empty road cell reads the street level
# and everything standing on it reads higher.
BEV_Z_RANGE = 3.0  # (m) how far the height axis reaches above the street
BEV_LEVELS = 255  # the uint8 span of the observation
BEV_MIN_LEVEL = 48  # uint8: the lowest a LiDAR return can be; 0..47 is markers
BEV_MAX_HEIGHT = BEV_Z_RANGE  # (m) drop LiDAR returns above the top of the range
BEV_ROAD_LEVEL = (BEV_LEVELS + 1) // 2  # uint8: 128, the street level, a road cell
# how far below the street the axis reaches, set so one step is the same height
# above the street as below it: a deeper return reads BEV_MIN_LEVEL
BEV_DOWN_RANGE = (BEV_Z_RANGE * (BEV_ROAD_LEVEL - BEV_MIN_LEVEL)
                  / (BEV_LEVELS - BEV_ROAD_LEVEL))  # (m) ~1.89
BEV_LEVELS_PER_M = (BEV_LEVELS - BEV_MIN_LEVEL) / (BEV_Z_RANGE + BEV_DOWN_RANGE)
# the road the route runs on, painted on the BEV as a gradient from the
# centerline out to the road's edges (see obs.draw_route_corridor): the cell the
# centerline runs through reads BEV_CORRIDOR_MIN and the cells at the edge of the
# road read BEV_CORRIDOR_MAX, with everything in between shading between them.
# The whole band sits under the LiDAR floor BEV_MIN_LEVEL, so nothing the sensor
# sees can be mistaken for it
BEV_CORRIDOR_MIN = 8   # uint8: the route centerline itself
BEV_CORRIDOR_MAX = 32  # uint8: the edge of the route's road
# how far off the street a cell can read and still be stamped with the corridor:
# a route running on an elevated street (a bridge, a ramp) is not the ground
# under it, so the corridor is rasterized only on the metre of height centred on
# the street level. A cell below it is a ditch or the ground under a bridge, a
# cell above it is a curb, a wall or another car, and neither is the street.
BEV_ROAD_Z_BAND = 1.0  # (m)
BEV_ROAD_Z_HALF = round(BEV_ROAD_Z_BAND / 2.0 * BEV_LEVELS_PER_M)  # levels
# when the LiDAR and the rasterized road disagree, the road wins up to this
# reading (0-255 scale): a cell the route corridor is painted on keeps its own
# LiDAR value only above it, so a stray return, a low curb or a road-surface
# leftover over the street is flattened to the road while anything taller still
# shows. 140 is about 0.3 m above the street, so a return has to stand higher
# than a curb to be taken as a real obstacle
BEV_ROAD_LIDAR_MAX = 140  # uint8: the highest reading the road raster covers
# a return this far above the street level is a real obstacle rather than a
# road-surface leftover: a curb (10-20 cm), a wall's base, a tree branch. The
# road correction flattens road cells below it and keeps everything at or above
# it, so curbs still stick out of the road.
BEV_CURB_HEIGHT = 0.15  # (m)
BEV_CURB_LEVEL = round(BEV_CURB_HEIGHT * BEV_LEVELS_PER_M)  # counts above the street
# the BEV grid is aligned with the travel direction only above this speed
# and while the car moves forward: below it (or in reverse) the travel
# direction is unreliable (a crawl, a stop), so the rotation angle is forced
# to 0 and the grid stays aligned with the car's heading (see
# obs.bev_rotation_angle).
TRAVEL_ALIGN_MIN_KPH = 7.0  # kph
# a step that registers a hit (the damage sensor's total rising by at least
# this much) has an unreliable travel direction too: the car bounces and
# spins, so the grid keeps the previous step's rotation instead of re-deriving
# it from the crash pose (see obs.bev_rotation_angle)
DAMAGE_HIT_DELTA = 0.1  # damage units, the per-step increase that counts as a hit
# LiDAR: full 360-degree scan, attached to the ego car's roof
# We rotate the display / observation to the travel direction.
LIDAR_RES_V = 64  # vertical resolution (number of horizontal slices)
LIDAR_V_ANGLE = 26.9  # vertical aperture (deg)
LIDAR_HZ = FPS * FPS_FACTOR  # lidar rotation frequency (Hz)
LIDAR_MAX_DIST = 40.0  # max range (m)
LIDAR_DENSITY = 50  # point density (1 = dense, 100 = sparse)

# ultrasonic-style beams: N_BEAMS radial distances sweeping the whole circle,
# mirror-symmetric left/right about the travel direction (0 = travel direction,
# positive = left): BEAM_FRONT of them above the BEV's horizon row (the
# |angle| < 90 half, the ground the car is driving into) and BEAM_REAR behind
# it, which closes the 90-degree blind spot the old -135..+135 fan left at the
# rear. The front arc is sampled denser than the rear because steering is
# decided by what is ahead. Both counts are odd, so each arc is centred on its
# own axis: one beam points straight ahead and one straight back. Computed
# from the (road-corrected) LiDAR BEV (wrappers.bev_to_beams).
BEAM_FRONT = 15  # beams above the horizon row (BEV row BEV_N // 2)
BEAM_REAR = 5    # beams below it, pointing back
N_BEAMS = BEAM_FRONT + BEAM_REAR
# every distance the model is handed is reported on one grid: a beam's reading is
# rounded down onto it and the road's margin points are rounded to it, so nothing
# finer than a tenth of a metre reaches the policy and the 20 readings take
# BEAM_STEPS values on a fixed ladder rather than sliding through the float range
QUANT_STEP_M = 0.1  # (m) the grid every distance handed to the model is rounded to
BEAM_STEPS = int(LIDAR_MAX_DIST / QUANT_STEP_M)  # 400 readings, 0.0 to the full range
BEAM_ANGLES = np.sort(((np.concatenate((
    (np.arange(BEAM_FRONT) - (BEAM_FRONT - 1) / 2) * (180.0 / BEAM_FRONT),
    180.0 + (np.arange(BEAM_REAR) - (BEAM_REAR - 1) / 2) * (180.0 / BEAM_REAR),
)) + 180.0) % 360.0) - 180.0)
# the beams whose ray points behind the car, as indices into BEAM_ANGLES. A cut
# BEV (see wrappers.BEVCropWrapper) drops the rows behind the car, so these are
# the readings a cut policy cannot get from the image it is given, and are kept
# as channels of its observation instead
REAR_BEAMS = np.asarray([i for i, angle in enumerate(BEAM_ANGLES)
                         if abs(angle) > 90.0], dtype=np.int64)
N_REAR_BEAMS = len(REAR_BEAMS)
# road-network BEV: only segments at the car's height are rasterized - an
# overpass or a road under a bridge is a different level and would otherwise
# mark its top-down projection drivable. The car's state pos sits ~0.5 m
# above the road surface, so 3 m covers road undulation within the BEV range
# while excluding overpass decks.
ROAD_BEV_Z_TOL = 3.0  # (m)
# road-surface removal: LiDAR returns within this distance of the road
# surface (the nearby navigraph segments' ribbons) are dropped from the
# point cloud, so the BEV reads the road as empty (street level) and only the
# obstacles (returns above the road) as returns. The ribbon follows the
# road's longitudinal slope and lateral bank (the navigraph's per-node
# surface normals; the flat unbanked approximation when the navigraph lacks
# them). It has to stay under BEV_CURB_HEIGHT: a curb's top sits 15-20 cm
# above the road, and a tolerance that reaches that far removes the curb
# along with the street level instead of leaving it standing out.
ROAD_SURFACE_TOL = 0.10  # (m)
# on-road detection (debug window; a future observation, see
# Navigraph.is_on_road): the car is on-road when its position is within this
# distance of the road surface (horizontal distance to the nearest segment
# centerline minus the local half-width). The navigraph represents the road
# as individual lanes whose road surface is continuous, so the tolerance
# covers the car sitting at a lane divider (between two lane ribbons) or
# straddling the road edge (the state pos is the car's center, ~half a car
# width from the wheels).
ON_ROAD_TOL = 1.0  # (m)
# the road the route runs on, rasterized for the on-road determination (see
# core.roads.Route.road_surface and VehicleRig.on_road): the route's centerline
# is widened sideways to the road edges and cut into cells this wide, so
# on-road means "inside that surface" rather than "near the centerline".
ROUTE_SURFACE_CELL = 0.25  # (m)
# surface patches this far apart count as one road: the gap between the lanes a
# street is made of, or between two stretches of the same street, fills in, and
# anything wider stays a separate surface (each patch is grown by half of it).
ROUTE_SURFACE_MERGE = 0.5  # (m)
# half-width used when a route carries no road widths at all (a recording made
# before they were stored, and no navigraph to read them from)
ROUTE_SURFACE_DEFAULT_HALF_WIDTH = 3.0  # (m)
# The vector form of the route's road (core.world.RoadSpine): the centerline
# reduced to a spine whose every node carries a road half-width, so the road is
# one connected curve in space with varying widths instead of a raster. A node
# is kept where the road actually bends or changes width, and a run is broken at
# the route's graph nodes, so a straight stretch costs a couple of nodes and a
# junction-dense stretch costs many.
SPINE_FLATTEN_TOL_M = 0.5  # (m) sideways deviation a run may hide before bending
SPINE_WIDTH_TOL_M = 0.4  # (m) half-width change a run may hide before breaking
SPINE_MAX_SEG_M = 25.0  # (m) longest stretch one spine segment may cover
SPINE_MIN_SEG_M = 2.0  # (m) two nodes closer than this are one node
# the road the model is handed is sampled on a ladder of route metres around the
# car: the cross-section the road makes where the middle of the car's base projects
# onto it at 0, then lines whose distance from it grows by 1, 1, 2, 3, 5, 8, 13 and
# 21 metres of route ahead, and by the first three of those steps behind. The ribbon
# is sampled closely where steering is decided and more loosely further out. Row 0 of
# the front side is that cross-section and row n the line
# SPINE_AHEAD_OFFSETS[n - 1] metres of route ahead of it; row n of the back side is
# SPINE_BEHIND_OFFSETS[n - 1] metres behind, so every line is the road as it is
# rather than a line drawn across the car
SPINE_LINE_STEPS = (1, 1, 2, 3, 5, 8, 13, 21)  # (m) the gap between one line and the next
SPINE_AHEAD_OFFSETS = np.cumsum(SPINE_LINE_STEPS)  # (m) 1, 2, 4, 7, 12, 20, 33, 54 ahead
SPINE_BEHIND_LINES = 3  # (lines) of road sampled behind the car
SPINE_BEHIND_OFFSETS = np.cumsum(SPINE_LINE_STEPS[:SPINE_BEHIND_LINES])  # (m) 1, 2, 4
SPINE_AHEAD_LINES = len(SPINE_AHEAD_OFFSETS) + 1  # (lines) the front side, the car's own first
SPINE_MAX_NODES = SPINE_AHEAD_LINES + SPINE_BEHIND_LINES  # (lines) the whole channel
# how much of the road the world model carries around the car: a radius in
# metres measured in a straight line from the car, in every direction. The road
# is the part of the route that is actually that close to the car, not a fixed
# slice of route ahead of it and behind it - a route that loops back within the
# radius is still only carried as far as the car can see it
SPINE_RADIUS_M = float(SPINE_AHEAD_OFFSETS[-1])  # (m) the furthest line, 54 m of route
# once that whole circle is gathered, the road behind the car is cut back to this
# much route: behind only has to say where the car came from, the road ahead is
# what the policy is driving into
SPINE_BEHIND_M = float(SPINE_BEHIND_OFFSETS[-1])  # (m) of route kept behind the car
# waypoints the radius cut or a busy junction leaves bunched within this much of
# each other collapse into the last one of the bunch; a waypoint is dropped whole,
# as its pair of margin points, never as one point of that pair
SPINE_NODE_MIN_M = 5.0  # (m) waypoints bunched closer than this are one waypoint
# every coordinate of the world record and the 3D observation is a distance from
# the car in metres, scaled by that radius so the furthest point the model can
# ever be handed lands on 1.0. One isotropic divisor keeps the shape of the road
# true instead of stretching one axis
SPINE_SCALE_M = SPINE_RADIUS_M
# the version tag on the world record core.world.world_record produces
WORLD_SCHEMA = "drift.world.v2"
# the 3D view in the debug window (beamng_tech_env.core.render3d): a camera
# fixed in the car's own frame, behind the car and above its roof, aimed at a
# point of the road surface CAM_LOOK_AHEAD_M metres ahead. Everything it draws
# is already in the car frame, so these never change with the car's pose
CAM_BACK_M = 6.0  # (m) the camera sits behind the car
CAM_HEIGHT_M = 2.5  # (m) above the car's ground plane
CAM_LOOK_AHEAD_M = 20.0  # (m) along the road the camera is aimed at
CAM_FOV_DEG = 60.0  # (deg) the camera's vertical field of view
CAM_NEAR_M = 0.3  # (m) anything closer than this to the camera is not drawn
# the two observation channels that carry the road the route runs on (see
# wrappers.Road3DWrapper): SPINE_AHEAD_LINES lines of the road in front of the car
# and SPINE_BEHIND_LINES of the road behind it, each one a left and a right road
# margin point in the car's own frame, scaled by SPINE_SCALE_M. The front side
# starts with the cross-section the road makes through the middle of the car's base,
# so its row 0 is always the road the car is standing on. A route that ends before
# the ladder reaches it leaves the spare rows at zero, which the renderer skips, so no
# node count or mask channel is needed next to them
ROAD_FRONT_SHAPE = (SPINE_AHEAD_LINES, 2, 3)
ROAD_BACK_SHAPE = (SPINE_BEHIND_LINES, 2, 3)
ROAD3D_LIMIT_M = 1.0  # (scaled units) the channels' +/- bound, one radius of road
# how finely the debug window's 3D panel draws the road between the ladder lines.
# Joining the ladder's lines with straight chords cuts the corner off a tight bend,
# drawing road over ground the road never covers, so the panel samples the route
# every this many metres instead
SPINE_DRAW_STEP_M = 1.0  # (m) of route between the points the 3D panel draws with
# an agent-driven episode ends when the car has been off the road the route runs
# on for this many steps in a row: it is no longer driving the road it was given,
# and its reward is already 0 while it is.
# The few steps of grace keep a single frame at a road edge, or a joint where the
# rasterized surface is narrower than the real road, from ending an episode.
OFFROAD_TERMINATION_STEPS = 4  # steps (0.2 s at FPS)

DRIFT_CARS_6SPEED = [
    {"model": "bx", "part_config": "pro_drift_M"},
    {"model": "bastion", "part_config": "drift"},
    {"model": "etk800", "part_config": "858_drift_M"},
    {"model": "etkc", "part_config": "kc8_drift_M"},
    {"model": "etki", "part_config": "drift"},
    {"model": "fullsize", "part_config": "drift"},
    {"model": "sbr", "part_config": "drift"},
]

# The car is fixed for reproducibility (the drift setup is tuned for it); the
# benchmark can still override it per-reset via options={"car": ...}
FIXED_CAR = DRIFT_CARS_6SPEED[4]

# The car's paint, in greys: the game keeps three palettes (body, trim,
# details), each an (red, green, blue, metallic) quadruple in 0..1. They are
# handed to the vehicle at spawn and re-set after every reset; the paint design
# (the livery) is left as its part config equips it, because the game can only
# change a part by respawning the car, which ends the tcom connection.
CAR_PAINTS = (
    (0.42, 0.42, 0.42, 0.3),  # body
    (0.18, 0.18, 0.18, 0.2),  # trim
    (0.68, 0.68, 0.68, 0.2),  # details
)

# how often (in steps, one step = 50 ms) AI mode re-checks the gearbox: the
# built-in AI driver puts the gearbox back to realistic manual a second or two
# after it takes over, and with a manual gearbox it never shifts, so the car
# just sits where it spawned. Arcade has to be re-applied while the episode runs
AI_ARCADE_CHECK_STEPS = 20  # (steps)

# Gearbox: the action's gear is one [0, 1] value per allowed gear (see
# action_to_gear / gear_to_action); the gear with the max value is selected,
# and none at or above GEAR_ENGAGE means neutral. Neutral, 5th and 6th are
# removed from the action space, so the agent picks from reverse and 1st-4th.
# The env sends the absolute gear (tcom convention: -1 reverse, 0 neutral,
# 1..N forward); the game clamps it to the car's range.
# A gear value is also that gear's throttle request (see pedals_from_action):
# the action space has no separate throttle pedal, so the gear channel carries
# both the gear and how much the driver wants to accelerate with it.
MIN_GEAR = -1
MAX_GEAR = 6
# The gears the action can select: reverse and 1st-4th (neutral, 5th and 6th
# are removed from the action space).
ALLOWED_GEARS = [-1, 1, 2, 3, 4]
# A gear value at or above this is in the engaged band, which carries throttle:
# [GEAR_ENGAGE, 1.0] is the whole throttle range, stretched linearly onto
# 0.0..1.0 (see gear_value_to_throttle), so a gear can be held with the throttle
# shut at GEAR_ENGAGE itself and reach full throttle at 1.0. Below it the gear
# request can still keep the gearbox engaged, but its throttle is shut, leaving
# room for the parking brake. A requested gear needs a tiny non-zero value so it
# can be told apart from neutral.
GEAR_ENGAGE = 0.2
GEAR_MIN = 1e-3  # smallest gear request that is still a requested gear
# Airspeed-based gear masking (see gear_mask): the agent can't select a gear
# that is physically invalid at the current airspeed. Reverse is masked above
# REVERSE_MASK_AIRSPEED_KPH (a forward-moving car can't be shifted into
# reverse), 1st gear is masked above GEAR1_MAX_AIRSPEED_KPH (too low a gear at
# high speed), and 3rd/4th gear are masked below their minimum airspeeds (the
# car can't reach them at low speed).
REVERSE_MASK_AIRSPEED_KPH = 1.0  # kph
GEAR1_MAX_AIRSPEED_KPH = 40.0  # kph
GEAR3_MIN_AIRSPEED_KPH = 15.0  # kph
GEAR4_MIN_AIRSPEED_KPH = 40.0  # kph


def _gear_selection(gear_actions):
    """The gear the action's gear channels select, as ``(gear, value)``: the
    absolute gear and the value of the channel that won it.

    No selection is ``(0, 0.0)``: every channel below GEAR_MIN, or an exact tie
    at the top (see action_to_gear). This is the single place the gear and the
    throttle are read, so a gear that is not selected carries no throttle.
    """
    gear_actions = np.asarray(gear_actions, float)
    if gear_actions.size == 0:
        return 0, 0.0
    best = float(gear_actions.max())
    if best < GEAR_MIN:
        return 0, 0.0
    selected = np.flatnonzero(gear_actions == best)
    if selected.size > 1:
        return 0, 0.0  # ambiguous: no gear is selected
    return ALLOWED_GEARS[int(selected[0])], best


def action_to_gear(gear_actions):
    """Map the action's gear vector (one [0, 1] value per allowed gear) to an
    absolute gear.

    The gear with the max value is selected if it is above GEAR_MIN; all zeros
    means neutral (gear 0). A gear in the engaged band carries throttle, but a
    lower unique gear request still selects that gear with the throttle shut.

    An exact tie selects nothing (neutral): SB3 clips continuous actions to the
    action bounds, so a saturated policy ties several gears at 1.0 and argmax's
    first index would then always mean reverse.
    """
    return _gear_selection(gear_actions)[0]


def gear_value_to_throttle(gear_value):
    """The throttle a gear channel value carries.

    The engaged band [GEAR_ENGAGE, 1.0] is stretched onto the whole throttle
    range: GEAR_ENGAGE means no throttle, 1.0 means full throttle, and anything
    between is proportional. Below GEAR_ENGAGE the gear is still requested but
    its throttle is shut.
    """
    value = float(np.clip(gear_value, 0.0, 1.0))
    if value < GEAR_ENGAGE:
        return 0.0
    throttle = (value - GEAR_ENGAGE) / (1.0 - GEAR_ENGAGE)
    # the bottom of the band is no throttle; float32 actions land a hair above
    # it, and that hair is not a pedal request
    return 0.0 if throttle < GEAR_MIN else throttle


def throttle_to_gear_value(throttle):
    """The inverse of gear_value_to_throttle: put a throttle request 0..1 into
    the gear channel's engaged band, so no throttle lands on GEAR_ENGAGE and
    full throttle lands on 1.0.
    """
    return GEAR_ENGAGE + float(np.clip(throttle, 0.0, 1.0)) * (1.0 - GEAR_ENGAGE)


def gear_to_action(gear, throttle=1.0):
    """Map an absolute gear to the action's gear vector (one [0, 1] value per
    allowed gear). The closest allowed gear carries the throttle (see
    pedals_from_action), the rest 0.0; neutral (gear 0) is all zeros. Encodes a
    selected or recorded gear (human mode, offline data) into the action space.

    The throttle lands on the engaged band, so a gear requested with no throttle
    sits at GEAR_ENGAGE: the gear is still selected, and its throttle decodes to
    none.
    """
    vec = np.zeros(len(ALLOWED_GEARS), dtype=np.float32)
    if gear != 0:
        idx = min(range(len(ALLOWED_GEARS)), key=lambda i: abs(ALLOWED_GEARS[i] - gear))
        vec[idx] = throttle_to_gear_value(throttle)
    return vec


def pedals_from_action(action, mask=None):
    """The throttle, brake and parking brake an action commands.

    The action is [steering axes, brake, parking brake, one value per allowed
    gear]: there is no throttle pedal. The gear channel is the throttle request:
    its engaged band [GEAR_ENGAGE, 1.0] spans the whole throttle range (see
    gear_value_to_throttle), so the throttle is shut below GEAR_ENGAGE and
    reaches 1.0 only at a fully pushed gear. The throttle rides on the gear that
    is actually selected, so an action that selects no gear - nothing above
    GEAR_MIN, or a tie at the top - drives nothing: the engine cannot be revved
    with the gearbox in neutral. ``mask`` is the gear_mask of the current
    airspeed; when given, the gears it blocks are dropped from the selection
    before the throttle is read, so the pedals match the gear the env sends.
    The parking brake competes with that throttle: it is released when the
    throttle is at least as strong, and otherwise it stays on and keeps the
    throttle shut. The brake pedal still shuts the throttle when it is at least
    as strong as it.
    """
    a = np.asarray(action, float)
    brake = float(np.clip(a[STEERING_AXES], 0.0, 1.0))
    parkingbrake = float(np.clip(a[STEERING_AXES + 1], 0.0, 1.0))
    gear_actions = np.clip(a[STEERING_AXES + 2:], 0.0, 1.0)
    if mask is not None:
        gear_actions = gear_actions * mask
    _, gear_value = _gear_selection(gear_actions)
    throttle = gear_value_to_throttle(gear_value)

    if parkingbrake > throttle:
        throttle = 0.0
    else:
        parkingbrake = 0.0

    if throttle > brake:
        brake = 0.0
    else:
        throttle = 0.0
    return throttle, brake, parkingbrake


def gear_mask(airspeed_kph):
    """A boolean mask over ALLOWED_GEARS: True for the gears the agent may
    select at this airspeed. Reverse is masked above
    REVERSE_MASK_AIRSPEED_KPH; 1st gear is masked above
    GEAR1_MAX_AIRSPEED_KPH; 3rd and 4th gear are masked below
    GEAR3_MIN_AIRSPEED_KPH and GEAR4_MIN_AIRSPEED_KPH respectively. So the
    selectable gears are 1st-2nd at low speed, 1st-3rd at mid speed, and
    2nd-4th above GEAR1_MAX_AIRSPEED_KPH (reverse joins at or below
    REVERSE_MASK_AIRSPEED_KPH).
    """
    mask = np.ones(len(ALLOWED_GEARS), dtype=bool)
    for i, gear in enumerate(ALLOWED_GEARS):
        if gear == MIN_GEAR and airspeed_kph > REVERSE_MASK_AIRSPEED_KPH:
            mask[i] = False
        elif gear == 1 and airspeed_kph > GEAR1_MAX_AIRSPEED_KPH:
            mask[i] = False
        elif gear == 3 and airspeed_kph < GEAR3_MIN_AIRSPEED_KPH:
            mask[i] = False
        elif gear == 4 and airspeed_kph < GEAR4_MIN_AIRSPEED_KPH:
            mask[i] = False
    return mask


# The game's shift state machine restarts from "clutchIn" on every gear
# request, so re-sending the same gear every tick restarts the shift before
# it completes (the car revs in neutral forever). The gear is therefore sent
# only when the requested gear changes, plus a timed retry so a failed shift
# self-heals.
GEAR_RESEND_DT = 1.0
# After an agent action that results in a shift between engaged gears, the
# gear stays engaged for at least this many steps: new gear requests are
# ignored in the meantime so the agent can't chatter between gears and
# restart the shift before it settles. Not applied when the car is in
# neutral (gear 0): a shift out of neutral is always honoured, so the agent
# can freely pick its first gear.
MIN_STEPS_ENGAGED = 10
# stalled-engine recovery: below this RPM the engine is considered stalled
# (off or dead) and the starter is engaged to restart it - the code
# equivalent of holding the starter key (V)
ENGINE_STALL_RPM = 100.0
