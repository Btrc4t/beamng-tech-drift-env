"""The per-step drift reward as a pure function of the step's data.

Shared by the live env (``BeamNGBaseEnv._compute_reward``) and the offline
regeneration (``data.regenerate`` without ``--lidar``), so the reward
recomputed from a ``.rpl`` uses exactly the formula the env uses live.
"""
import math

from beamng_tech_env.core.constants import (
    ALIGN_REWARD_MAX_DELTA,
    ALIGN_REWARD_RATE,
    DISTANCE_REWARD_MAX_DELTA,
    DRIFT_REWARD_MAX,
    DRIFT_REWARD_PCT,
    OFFROAD_REWARD_MULT,
    REWARD_DEADBAND,
    WAYPOINT_RATE,
)


def compute_reward(distance, drift_score, dmg_delta, wp_delta=0.0,
                   offroad=False, reversing=False, attack_delta=0.0,
                   off_route=False, distance_cap=DISTANCE_REWARD_MAX_DELTA):
    """The reward ``(total, components)`` for one step. All values are floats.

    ``distance``: metres travelled this step. ``drift_score``: the drift score
    added this step (``drift_from_state``'s ``scoreAdded``). ``dmg_delta``:
    the damage increase this step, penalized in the total (capped at -1.0).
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
    ``offroad``: the car is off the road (the env's on_road determination is
    False): the total reward is scaled to OFFROAD_REWARD_MULT.
    ``reversing``: the car moves backwards (the drift data's ``reversing``
    flag). A reversing car cannot make route progress, so the drift and
    distance terms are dropped and the reward becomes the alignment gain
    instead: ``attack_delta``, the amount (degrees) the attack angle on the
    centerline closed this step (positive when the car rotates back toward the
    route, negative when it swings further away - it is a difference of a
    potential, so it cannot be farmed by oscillating). It is capped to +/-
    ALIGN_REWARD_MAX_DELTA per step, because the nearest route segment can flip
    direction at a junction and swing the angle by nearly 180 deg in one step.
    The damage penalty still applies, and the off-road multiplier still scales
    the total.
    ``off_route``: the car is not on the route this step - no line through it
    perpendicular to the route's centerline meets the route (see
    ``core.roads.Route.progress_on_route``), because it is past either end of
    the route or further from it than ROUTE_PROGRESS_MAX_DIST. Such a step has
    no route progress to credit and is not driving the route it was given, so
    the drift, distance and alignment terms are all dropped and only the damage
    penalty is left.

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

    if off_route:
        # nothing to credit: the car is off the route, so neither its drift nor
        # its movement counts as progress along it
        drift_reward = distance_reward = align_reward = 0.0
        wp_delta = 0.0

    # off-road: the total reward is scaled down
    reward_mult = OFFROAD_REWARD_MULT if offroad else 1.0

    comps = {
        "drift_delta": max(0.0, drift_score),
        "drift_reward": drift_reward,
        "dmg_delta": max(0.0, dmg_delta),
        "dmg_reward": dmg_reward,
        "wp_delta": wp_delta,
        "distance_reward": distance_reward,
        "attack_delta": attack_delta,
        "align_reward": align_reward,
        "offroad": bool(offroad),
        "reversing": bool(reversing),
        "off_route": bool(off_route),
        "reward_mult": reward_mult,
    }
    if reversing:
        total = (align_reward + dmg_reward) * reward_mult
    else:
        total = (drift_reward + distance_reward + dmg_reward) * reward_mult
    # deadband: a total smaller than REWARD_DEADBAND in magnitude is noise, not
    # a signal, so it is rounded to 0 on both sides
    if abs(total) < REWARD_DEADBAND:
        total = 0.0
    return total, comps
