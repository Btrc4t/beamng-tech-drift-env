"""The per-step drift reward as a pure function of the step's data.

Shared by the live env (``BeamNGBaseEnv._compute_reward``) and the offline
regeneration (``data.regenerate`` without ``--lidar``), so the reward
recomputed from a ``.rpl`` uses exactly the formula the env uses live.
"""
import math

from beamng_tech_env.core.constants import (
    OFFROAD_REWARD_MULT,
    REVERSING_REWARD_MULT,
    WAYPOINT_RATE,
)


def compute_reward(distance, drift_score, dmg_delta, wp_delta=0.0,
                   offroad=False, reversing=False):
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
    ``offroad``: the car is off the road (the env's on_road determination is
    False): the total reward is scaled to OFFROAD_REWARD_MULT. ``reversing``:
    the car moves backwards (the drift data's ``reversing`` flag): the total
    reward is scaled to REVERSING_REWARD_MULT. When both apply, the lowest
    multiplier wins; the two never stack.
    """
    # drift score (self-computed from State) - a positive component
    # 1 percent of the score will be a reward
    drift_reward = min(0.8, max(0.0, drift_score) * 0.01)

    # distance: a signed reward on the change in arc-length progress along
    # the route - positive when the car advances forward, negative when it
    # moves backward (see the docstring for the clamp)
    if math.isnan(wp_delta):
        wp_delta = 0.0
    wp_delta = min(max(float(wp_delta), -distance), distance)
    distance_reward = WAYPOINT_RATE * wp_delta

    dmg_reward = max(-1.0, dmg_delta * -0.005)

    # off-road / reversing: the total reward is scaled down; the lowest
    # multiplier wins when both apply (the two never stack)
    reward_mult = 1.0
    if offroad:
        reward_mult = min(reward_mult, OFFROAD_REWARD_MULT)
    if reversing:
        reward_mult = min(reward_mult, REVERSING_REWARD_MULT)

    comps = {
        "drift_delta": max(0.0, drift_score),
        "drift_reward": drift_reward,
        "dmg_delta": max(0.0, dmg_delta),
        "dmg_reward": dmg_reward,
        "wp_delta": wp_delta,
        "distance_reward": distance_reward,
        "offroad": bool(offroad),
        "reversing": bool(reversing),
        "reward_mult": reward_mult,
    }
    total = (drift_reward + distance_reward + dmg_reward) * reward_mult
    return total, comps
