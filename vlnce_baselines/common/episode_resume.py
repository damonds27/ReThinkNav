"""Validation and bookkeeping for single-environment episode recovery."""
import json
import math
import os
import re
import subprocess


METRICS = frozenset(("steps_taken", "distance_to_goal", "success", "oracle_success",
                     "path_length", "collisions", "spl", "ndtw"))


def valid_metrics(metrics):
    return (isinstance(metrics, dict) and METRICS.issubset(metrics)
            and all(not isinstance(metrics[k], bool) and isinstance(metrics[k], (int, float))
                    and math.isfinite(metrics[k]) for k in METRICS))


def select_episode_ids(value, target_ids):
    """Validate a per-run selection without changing the full target set."""
    if not value:
        return set(target_ids)
    parts = value.split(",")
    if any(not part.strip().isdigit() for part in parts):
        raise ValueError("Resume episode IDs must be comma-separated integers")
    selected = {str(int(part.strip())) for part in parts}
    if len(selected) != len(parts) or not selected <= target_ids:
        raise ValueError("Resume episode IDs must be unique members of the target dataset")
    return selected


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


def episode_action(episode_id, target_ids, completed_ids, visited_ids, selected_ids=None):
    """Return run, skip, or stop; a repeated ID marks the end of a pass."""
    episode_id = str(episode_id)
    if episode_id not in target_ids:
        raise ValueError(f"Unexpected environment episode {episode_id}")
    if episode_id in visited_ids:
        return "stop"
    visited_ids.add(episode_id)
    return "skip" if episode_id in completed_ids or (selected_ids is not None and episode_id not in selected_ids) else "run"


def completion_status(response, allow_unknown=False):
    """Return last standalone field, all raw values, and whether values conflict."""
    fields = re.findall(r"(?im)^[ \t]*Done_or_Not[ \t]*:[ \t]*([^\r\n]*)", response or "")
    values = [value.strip() for value in fields]
    normalized = [value.lower() for value in values]
    allowed = {"done", "not", "unknown"} if allow_unknown else {"done", "not"}
    status = normalized[-1] if normalized and normalized[-1] in allowed else "unknown"
    return status, values, len(set(normalized)) > 1


def redact_startup_arguments(arguments):
    """Keep useful CLI arguments without recording credentials."""
    result = []
    redact_next = False
    sensitive = re.compile(r"(?:api.?key|token|password|passwd|secret|authorization|credential)", re.I)
    for argument in arguments:
        value = str(argument)
        if redact_next:
            result.append("<redacted>")
            redact_next = False
        elif re.search(r"https?://[^/]*@|https?://[^ ]*\?", value, re.I):
            result.append("<redacted-url>")
        elif "=" in value and sensitive.search(value.split("=", 1)[0]):
            result.append(value.split("=", 1)[0] + "=<redacted>")
        elif sensitive.search(value):
            result.append(value)
            redact_next = True
        else:
            result.append(value)
    return result


def git_run_snapshot():
    """Read only Git metadata; do not include file contents or diffs."""
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL,
                                           text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain=v1", "--untracked-files=normal")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
            "worktree_status_porcelain": status.splitlines() if status is not None else None,
            "worktree_clean": not bool(status) if status is not None else None}


def write_experiment_manifest(artifact_dir, manifest):
    """Use the unique per-run directory and refuse to overwrite a record."""
    os.makedirs(artifact_dir, exist_ok=True)
    path = os.path.join(artifact_dir, "run_manifest.json")
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return path
