"""The per-step drift reward as a pure function of the step's data.

Shared by the live env (``BeamNGBaseEnv._compute_reward``) and the offline
regeneration (``data.regenerate`` without ``--lidar``), so the reward
recomputed from a ``.rpl`` uses exactly the formula the env uses live.
"""
import math

from beamng_tech_env.core.constants import (
    ALIGN_REWARD_MAX_DELTA,
    ALIGN_REWARD_RATE,
    CENTERLINE_CORRIDOR,
    DISTANCE_REWARD_MAX_DELTA,
    DRIFT_CORRIDOR,
    DRIFT_REWARD_MAX,
    DRIFT_REWARD_PCT,
    DRIVING_REWARD,
    DRIVING_THROTTLE_MIN,
    OFFROAD_REWARD_MULT,
    REVERSE_PROGRESS_MULT,
    REWARD_DEADBAND,
    SPEED_REWARD_MAX,
    SPEED_TOLERANCE,
    WAYPOINT_RATE,
)


def corridor_factor(centerline_dist, corridor=CENTERLINE_CORRIDOR):
    """How much of the route reward a step earns for how far the car sits from
    the route's centerline: 1.0 on the centerline, falling smoothly (a quarter
    cosine) to 0.0 at ``corridor`` metres and beyond.

    The fade is gentle right next to the centerline and steeper near its edge, so
    a car that drifts a little off the line is not punished for it while one that
    has left it earns nothing. A missing or unknown distance (no route, or no
    navigraph) counts as being on the centerline: with no route there is nothing
    to stay on. ``corridor`` is the distance (m) at which the reward is gone; it
    has to be positive.
    """
    if centerline_dist is None or math.isnan(centerline_dist):
        return 1.0
    dist = max(float(centerline_dist), 0.0)
    if dist >= corridor:
        return 0.0
    return math.cos(dist / corridor * math.pi / 2.0)


def speed_factor(airspeed_kph, ideal_kph, tolerance=SPEED_TOLERANCE):
    """How well the car's airspeed (kph) matches the speed the route asks for
    where it is (``ideal_kph``, see ``core.roads.Route.ideal_speed``): 1.0 when
    they are equal, falling linearly to 0.0 once the car is ``tolerance`` (a
    fraction of the ideal speed) over or under it - so going too fast and going
    too slow are punished the same way, and there is no reward for simply
    flooring the throttle on a straight.

    No ideal speed (no route, or a route too short to read) means nothing to
    match, so the factor is 0.0 rather than a free 1.0.
    """
    if ideal_kph is None or math.isnan(float(ideal_kph)) or float(ideal_kph) <= 0.0:
        return 0.0
    ideal = float(ideal_kph)
    if airspeed_kph is None or math.isnan(float(airspeed_kph)):
        speed = 0.0
    else:
        speed = max(0.0, float(airspeed_kph))
    return max(0.0, 1.0 - abs(speed - ideal) / (ideal * tolerance))


def driving_bonus(throttle=None, gear=None, reward=DRIVING_REWARD,
                  throttle_min=DRIVING_THROTTLE_MIN):
    """The fixed reward for a step in which the car is actually being driven.

    A gear is selected (anything but neutral, reverse included) and the throttle
    is open past ``throttle_min``, so the step pays ``reward`` whatever its speed
    or route progress: a car crawling out of a hairpin has nothing else to earn,
    and is credited for driving instead of scoring nothing. The throttle or the
    gear a recording never reported (None) pays nothing, since there is no way to
    tell whether the car was under way.
    """
    if gear is None or int(gear) == 0:
        return 0.0
    if throttle is None or float(throttle) < throttle_min:
        return 0.0
    return float(reward)


def compute_reward(distance, drift_score, dmg_delta, wp_delta=0.0,
                   offroad=False, reversing=False, attack_delta=0.0,
                   off_route=False, distance_cap=DISTANCE_REWARD_MAX_DELTA,
                   centerline_dist=None, airspeed=None, ideal_speed=None,
                   throttle=None, gear=None, offroad_mult=OFFROAD_REWARD_MULT):
    """The reward ``(total, components)`` for one step. All values are floats.

    ``distance``: metres travelled this step. ``drift_score``: the drift score
    added this step (``drift_from_state``'s ``scoreAdded``). ``dmg_delta``: the
    damage increase this step, penalized in the total (capped at -1.0). Any
    damage at all suppresses the step's other reward terms: a step that hits
    something is scored on the hit alone, and only a step that takes no damage
    (or one where the damage sensor went down, the game repairing the car) pays
    for drifting, route progress, alignment or speed matching.
    ``wp_delta``: the change (metres) in the arc-length progress along the
    route this step, positive when the car advances forward along it and
    negative when it moves backward (0.0 when there is no route); it is
    clamped to the distance travelled this step (the progress can jump when
    the car is off-route, so the clamp keeps the reward bounded by the
    distance actually travelled).
    ``distance_cap``: the most forward route progress one step may be credited
    for (default DISTANCE_REWARD_MAX_DELTA, the metres a car covers in one tick
    at DISTANCE_REWARD_MAX_KMH), so driving faster than that speed earns no
    extra distance reward. It only limits forward progress: falling back is
    still charged in full. None means no ceiling.
    ``offroad``: the car is off the road the route runs on (the env's on_road
    determination is False): the step's driving terms are multiplied by
    ``offroad_mult`` (OFFROAD_REWARD_MULT, 0 by default), so an off-road step
    pays nothing for drifting, route progress, speed matching or driving. The
    damage penalty is never multiplied: a crash costs the same wherever it
    happens.
    ``offroad_mult``: what an off-road step keeps of its driving reward: 0 (the
    default) pays nothing for it, 1 pays it as if the car were on the road, and
    anything between gives the step back part of what its driving earned off the
    road.
    ``reversing``: the car moves backwards (the drift data's ``reversing``
    flag). A reversing car is not driving the route, so the drift and speed terms
    are dropped and forward progress earns nothing; what it is paid for is
    ``attack_delta``, the amount (degrees) the attack angle on the centerline
    closed this step (positive when the car rotates back toward the route,
    negative when it swings further away - it is a difference of a potential, so
    it cannot be farmed by oscillating), and what it is charged for is the route
    progress it lost, at REVERSE_PROGRESS_MULT of the rate a forward step is
    paid. The alignment gain is capped to +/- ALIGN_REWARD_MAX_DELTA per step,
    because the nearest route segment can flip direction at a junction and swing
    the angle by nearly 180 deg in one step.
    The damage penalty is all that survives a step that takes damage, and the
    off-road multiplier scales the driving terms, never that penalty.
    ``off_route``: the car is not on the route this step - no line through it
    perpendicular to the route's centerline meets the route (see
    ``core.roads.Route.progress_on_route``), because it is past either end of
    the route or further from it than ROUTE_PROGRESS_MAX_DIST. Such a step has
    no route progress to credit and is not driving the route it was given, so
    the drift, distance and alignment terms are all dropped and only the damage
    penalty is left.
    ``centerline_dist``: metres the car sits from the route's centerline this step
    (see :func:`corridor_factor`): the drift, distance and alignment terms are
    scaled by how far inside CENTERLINE_CORRIDOR it is, so a car that strays off
    the line it was given earns less for the same driving and nothing at all once
    it is ``CENTERLINE_CORRIDOR`` metres away. The drift term fades across the
    narrower DRIFT_CORRIDOR instead, so a car sliding with its tail out but still
    within a few metres of the line earns its drift in full and stops earning any
    once it is that far off it. The damage penalty is not faded -
    a crash costs the same wherever it happens. None (no route) means no fade.
    ``airspeed`` and ``ideal_speed`` (kph): the car's airspeed and the speed the
    route asks for where the car is (``core.roads.Route.ideal_speed``: the
    slowest bend within a lookahead that grows with speed, raised by what the
    car can brake or speed up to over the distance to it, so a straight reads as
    IDEAL_SPEED_MAX_KPH and a corner as less, with the target ramping up to the
    corner speed as the car closes on it). The
    step pays SPEED_REWARD_MAX when they match and less the further apart they
    are, linearly to 0 at SPEED_TOLERANCE of the ideal speed in either direction
    (see :func:`speed_factor`): driving the speed the route wants is worth more
    than flooring the throttle on a straight or crawling through a bend. Either
    value missing (no route) gives no speed reward, and a reversing car gets none
    either, since it is not driving the route. Like the other route terms it is
    faded by the corridor and dropped when the car is off the route.
    ``throttle`` (0..1) and ``gear`` (the absolute gear, -1 for reverse): the pedal
    and the gearbox the car had this step. A step with a gear selected and the
    throttle open is driving, whatever its speed, and is paid DRIVING_REWARD (see
    :func:`driving_bonus`); either of them missing (None) is not paid: the term
    needs the pedal data.

    The total is rounded to 0.0 whenever its absolute value is below
    REWARD_DEADBAND, in either direction: a step that is barely positive or
    barely negative is measurement noise rather than a signal.
    """
    # drift score (self-computed from State) - a positive component
    # DRIFT_REWARD_PCT of the score added this step, capped at DRIFT_REWARD_MAX
    drift_reward = min(DRIFT_REWARD_MAX, max(0.0, drift_score) * DRIFT_REWARD_PCT)

    # distance: a signed reward on the change in arc-length progress along
    # the route - positive when the car advances forward, negative when it
    # moves backward (see the docstring for the clamp)
    if math.isnan(wp_delta):
        wp_delta = 0.0
    wp_delta = min(max(float(wp_delta), -distance), distance)
    if distance_cap is not None and wp_delta > distance_cap:
        # the ceiling bites only above DISTANCE_REWARD_MAX_KMH: a step can never
        # advance further than the distance travelled, so below that speed the
        # cap is already satisfied
        wp_delta = float(distance_cap)
    distance_reward = WAYPOINT_RATE * wp_delta

    # damage is only ever a penalty: the game repairs damage (or the sensor
    # resets), and a drop in damage must not pay the agent
    dmg_reward = min(0.0, max(-1.0, dmg_delta * -0.005))

    # attack angle closing on the centerline: the reversing reward
    if math.isnan(attack_delta):
        attack_delta = 0.0
    attack_delta = min(max(float(attack_delta), -ALIGN_REWARD_MAX_DELTA),
                       ALIGN_REWARD_MAX_DELTA)
    align_reward = ALIGN_REWARD_RATE * attack_delta

    # speed: the car is paid for holding the speed the route asks for at where it
    # is, not for going as fast as it can
    speed_reward = SPEED_REWARD_MAX * speed_factor(airspeed, ideal_speed)

    # driving: a gear engaged with the throttle open is driving, even at a crawl,
    # so the step is paid a fixed amount for it
    drive_reward = driving_bonus(throttle, gear)

    # how far the car is from the line it is supposed to be driving along: the
    # further off it is, the less of the route reward the step earns. Drifting is
    # held to a tighter corridor than the rest, since drifting counts as driving
    # the route only while the car stays close to it
    corridor = corridor_factor(centerline_dist)
    drift_corridor = corridor_factor(centerline_dist, DRIFT_CORRIDOR)
    drift_reward *= drift_corridor
    distance_reward *= corridor
    align_reward *= corridor
    speed_reward *= corridor

    if off_route:
        # nothing to credit: the car is off the route, so neither its drift nor
        # its movement counts as progress along it
        drift_reward = distance_reward = align_reward = speed_reward = 0.0
        wp_delta = 0.0
    elif reversing:
        # backing up is not driving the route: no drift, no speed matching and no
        # credit for forward progress, but the progress the car lost along the
        # route is still charged, discounted by REVERSE_PROGRESS_MULT, and the
        # step is paid for the angle it wins back toward the centerline
        drift_reward = 0.0
        speed_reward = 0.0
        distance_reward = distance_reward * REVERSE_PROGRESS_MULT if wp_delta < 0.0 else 0.0

    # a step that takes damage earns nothing else: the hit cancels whatever the
    # car was otherwise doing along the route, so the step is scored on the
    # damage alone. Only damage gained counts - the game repairing the car is
    # not a hit
    damaged = float(dmg_delta) > 0.0
    if damaged:
        drift_reward = distance_reward = align_reward = speed_reward = 0.0

    # off-road: the step keeps only part (nothing, by default) of what its
    # driving earned, unless the run asks for a lighter penalty. Damage is not
    # part of that: a hit is charged whatever the car was doing off the road
    reward_mult = offroad_mult if offroad else 1.0

    comps = {
        "drift_delta": max(0.0, drift_score),
        "drift_reward": drift_reward,
        "dmg_delta": max(0.0, dmg_delta),
        "dmg_reward": dmg_reward,
        "damage_suppressed": damaged,
        "wp_delta": wp_delta,
        "distance_reward": distance_reward,
        "attack_delta": attack_delta,
        "align_reward": align_reward,
        "airspeed_kph": 0.0 if airspeed is None or math.isnan(float(airspeed))
        else float(airspeed),
        "ideal_speed_kph": 0.0 if ideal_speed is None or math.isnan(float(ideal_speed))
        else float(ideal_speed),
        "speed_factor": speed_factor(airspeed, ideal_speed),
        "speed_reward": speed_reward,
        "drive_reward": drive_reward,
        "centerline_dist": 0.0 if centerline_dist is None or math.isnan(centerline_dist)
        else float(centerline_dist),
        "corridor_factor": corridor,
        "drift_corridor_factor": drift_corridor,
        "offroad": bool(offroad),
        "reversing": bool(reversing),
        "off_route": bool(off_route),
        "reward_mult": reward_mult,
    }
    if reversing:
        # a car moving backwards is not driving the route, so its speed is not
        # the route's speed either: only the alignment gain counts
        total = (align_reward + distance_reward + drive_reward) * reward_mult + dmg_reward
    else:
        total = (drift_reward + distance_reward + speed_reward + drive_reward) * reward_mult + dmg_reward
    # deadband: a total smaller than REWARD_DEADBAND in magnitude is noise, not
    # a signal, so it is rounded to 0 on both sides
    if abs(total) < REWARD_DEADBAND:
        total = 0.0
    return total, comps
