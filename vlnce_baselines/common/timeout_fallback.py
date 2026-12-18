"""Isolated random waypoint selection for the optional timeout recovery path."""
import math
import random


def episode_rng(seed, episode_id):
    return random.Random(f"{seed}:{episode_id}")


def choose_waypoint(rng, angles, distances, observations):
    """Select uniformly from the finite, positive-distance predictor candidates."""
    candidates = sorted(
        (key for key in angles.keys() & distances.keys() & observations.keys()
         if math.isfinite(float(angles[key])) and math.isfinite(float(distances[key]))
         and float(distances[key]) > 0),
        key=int,
    )
    if not candidates:
        return None, candidates
    return rng.choice(candidates), candidates


def append_timeout_history(history, step, viewpoint, candidate_description, *, random_move):
    history.append({
        "step": step,
        "viewpoint": str(viewpoint),
        "observation": "Visual summary unavailable due to LLM timeout. " + candidate_description,
        "thought": ("Random valid waypoint selected after LLM timeout." if random_move
                    else "The selected waypoint was executed; history summary timed out."),
    })
    return history
