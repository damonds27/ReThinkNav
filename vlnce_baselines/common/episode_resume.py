"""Validation and bookkeeping for single-environment episode recovery."""
import json
import math
import os


METRICS = frozenset(("steps_taken", "distance_to_goal", "success", "oracle_success",
                     "path_length", "collisions", "spl", "ndtw"))


def valid_metrics(metrics):
    return (isinstance(metrics, dict) and METRICS.issubset(metrics)
            and all(not isinstance(metrics[k], bool) and isinstance(metrics[k], (int, float))
                    and math.isfinite(metrics[k]) for k in METRICS))


def stop_on_api_failure(status, connection_error, timed_out, consecutive_failures):
    """Stop promptly for a down service or repeated failed episodes."""
    return ((connection_error and not timed_out)
            or (status is not None and status not in (500, 502, 503, 504))
            or consecutive_failures >= 3)


def load_episode_results(path, target_ids):
    targets = {str(episode_id) for episode_id in target_ids}
    results = {}
    if not os.path.exists(path):
        return results
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            episode_id = str(record["episode_id"])
            metrics = record["metrics"]
            if episode_id not in targets or episode_id in results:
                raise ValueError(f"Unexpected or duplicate episode {episode_id} at {path}:{line_no}")
            if not valid_metrics(metrics):
                raise ValueError(f"Invalid metrics for episode {episode_id} at {path}:{line_no}")
            results[episode_id] = metrics
    return results


def episode_action(episode_id, target_ids, completed_ids, visited_ids):
    """Return run, skip, or stop; a repeated ID marks the end of a pass."""
    episode_id = str(episode_id)
    if episode_id not in target_ids:
        raise ValueError(f"Unexpected environment episode {episode_id}")
    if episode_id in visited_ids:
        return "stop"
    visited_ids.add(episode_id)
    return "skip" if episode_id in completed_ids else "run"
