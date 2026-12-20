"""Offline VLN trajectory plots, using Habitat's existing navmesh maps.

No policy, renderer, navigation inference or API calls are needed. Historical
position caches contain decision poses, not the dense executed metric path.
"""
import argparse
import gzip
import json
import math
import os
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np

STAMP_FORMAT = "%Y%m%d_%H%M%S_%f"
GT_TEMPLATE = "data/datasets/R2R_VLNCE_v1-2_preprocessed/{split}/{split}_gt.json.gz"
DATA_TEMPLATE = "data/datasets/R2R_VLNCE_v1-2_preprocessed/{split}/OpenNav_R2R-CE_100_bertidx.json.gz"


def component(value):
    value = str(value)
    if not value or value in (".", "..") or Path(value).name != value or "\\" in value:
        raise ValueError("Expected a single path component: %r" % value)
    return value


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def points(value, label):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
        raise ValueError("%s must contain finite [x, y, z] points" % label)
    return array


def save_episode_trajectory(artifact_dir, episode_id, actual, ground_truth,
                            terminal, metrics, path_source="metric_current_path"):
    """Save the same paths used for metrics plus the independently observed end.

    Do not extend the metric path with an invented segment to the terminal pose.
    The evaluator calls this before its result record and environment reset.
    """
    episode_id = component(episode_id)
    actual = points(actual, "actual")
    ground_truth = points(ground_truth, "ground truth")
    terminal = points([terminal], "terminal")[0]
    directory = Path(artifact_dir) / "trajectories"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (episode_id + ".json")
    payload = dict(schema_version=1, episode_id=episode_id,
                   path_source=path_source, actual=actual.tolist(),
                   ground_truth=ground_truth.tolist(), terminal=terminal.tolist(),
                   metrics={key: float(v) for key, v in metrics.items()})
    temp = path.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False)
    os.replace(str(temp), str(path))
    return path


def read_results(root, experiment):
    path = Path(root) / "eval_results" / component(experiment) / "realtime_stats_rank0.jsonl"
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record["episode_id"])
            if key in records:
                raise ValueError("Duplicate final episode %s in %s" % (key, path))
            records[key] = record
    return records


def match_run(root, experiment, episode_id, record):
    """Match provenance or the latest eligible manifest before completion.

    Never silently fall back to a different run when its trajectory is missing.
    Run timestamps use the evaluation machine's local timezone.
    """
    parent = Path(root) / "experiment_artifacts" / component(experiment)
    explicit = (record.get("provenance") or {}).get("run_timestamp")
    timestamp = float(record["timestamp"])
    if not math.isfinite(timestamp):
        raise ValueError("Invalid result timestamp")
    candidates = []
    for directory in parent.iterdir():
        if not directory.is_dir() or (explicit and directory.name != explicit):
            continue
        try:
            started = datetime.strptime(directory.name, STAMP_FORMAT).timestamp()
        except ValueError:
            continue
        if started > timestamp:
            continue
        manifest_path = directory / "run_manifest.json"
        if not manifest_path.is_file():
            if explicit:
                raise ValueError("Missing manifest for explicit run %s" % directory)
            continue
        manifest = read_json(manifest_path)
        if manifest.get("run_timestamp") != directory.name or manifest.get("experiment_name") != experiment:
            raise ValueError("Manifest identity mismatch: %s" % manifest_path)
        dataset = manifest["dataset"]
        ids = dataset.get("selected_episode_ids", dataset.get("target_episode_ids", []))
        if str(episode_id) in {str(x) for x in ids}:
            candidates.append((started, directory, manifest))
    if not candidates:
        raise ValueError("No eligible run manifest for %s episode %s" % (experiment, episode_id))
    _, directory, manifest = max(candidates, key=lambda item: item[0])
    return directory, manifest


def load_trajectory(directory, episode_id, record, gt_path):
    sidecar = directory / "trajectories" / (component(episode_id) + ".json")
    if sidecar.is_file():
        data = read_json(sidecar)
        if data.get("schema_version") != 1 or str(data.get("episode_id")) != str(episode_id):
            raise ValueError("Trajectory identity mismatch: %s" % sidecar)
        for key, value in data["metrics"].items():
            if key not in record["metrics"] or not math.isclose(float(value), float(record["metrics"][key]), rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Trajectory metrics mismatch: %s" % sidecar)
        actual = points(data["actual"], "actual")
        terminal = points([data["terminal"]], "terminal")[0]
        return actual, points(data["ground_truth"], "GT"), terminal, data["path_source"], sidecar
    caches = list(directory.glob("cache/*/" + component(episode_id) + "_position.json"))
    if len(caches) != 1:
        raise ValueError("Expected exactly one position cache in %s, found %d" % (directory, len(caches)))
    history = read_json(caches[0])
    if [x["step"] for x in history] != list(range(len(history))):
        raise ValueError("Position cache is not a contiguous decision history: %s" % caches[0])
    actual = points([x["position"] for x in history], "decision poses")
    gt = points(read_json(gt_path)[str(episode_id)]["locations"], "GT locations")
    return actual, gt, None, "decision_poses_only", caches[0]


def get_episode(dataset_path, episode_id):
    matches = [ep for ep in read_json(dataset_path)["episodes"] if str(ep["episode_id"]) == str(episode_id)]
    if len(matches) != 1:
        raise ValueError("Expected one dataset episode %s in %s" % (episode_id, dataset_path))
    return matches[0]


def navmesh_for(scene_id, scenes_dir):
    scene = Path(scene_id)
    prefix = Path("data/scene_datasets")
    if not scene.is_absolute():
        if scene.parts[:len(prefix.parts)] == prefix.parts:
            scene = Path(*scene.parts[len(prefix.parts):])
        scene = Path(scenes_dir) / scene
    navmesh = scene.with_suffix(".navmesh")
    if not navmesh.is_file():
        raise FileNotFoundError("Scene navmesh not found: %s (check --scenes-dir)" % navmesh)
    return navmesh


def load_map(navmesh, height, resolution):
    # Same Habitat v0.1.7 top-down API used by habitat_extensions/maps.py,
    # without constructing a simulator or GPU renderer.
    import habitat_sim
    from habitat.utils.visualizations import maps
    pathfinder = habitat_sim.PathFinder()
    if not pathfinder.load_nav_mesh(str(navmesh)) or not pathfinder.is_loaded:
        raise RuntimeError("Cannot load navmesh: %s" % navmesh)
    lower, upper = (np.asarray(x, dtype=float) for x in pathfinder.get_bounds())
    mpp = max(upper[0] - lower[0], upper[2] - lower[2]) / resolution
    grid = maps.get_topdown_map(pathfinder, float(height), draw_border=True, meters_per_pixel=mpp)
    if grid.ndim != 2 or not np.any(grid == 1):
        raise ValueError("No navigable area at height %.2f: %s" % (height, navmesh))
    # Habitat maps.to_grid(z, x, shape, pathfinder=...) uses these same bounds.
    return grid, lower, upper


def project(path, grid, lower, upper):
    """Return (column, row), consistent with Habitat to_grid(z, x)."""
    path = points(path, "projection")
    scale = np.array([grid.shape[1], grid.shape[0]]) / (upper[[0, 2]] - lower[[0, 2]])
    return (path[:, [0, 2]] - lower[[0, 2]]) * scale - 0.5


def metric_line(metrics):
    return "SR %.0f%% | SPL %.1f%% | NE %.2f m | nDTW %.3f" % (
        100 * metrics["success"], 100 * metrics["spl"], metrics["distance_to_goal"], metrics["ndtw"])


def load_panel(args, experiment, episode_id, record):
    directory, manifest = match_run(args.logs_dir, experiment, episode_id, record)
    dataset = manifest["dataset"]
    split = dataset["split"]
    dataset_path = args.dataset or dataset.get("data_path_template", DATA_TEMPLATE).format(split=split)
    gt_path = args.gt or GT_TEMPLATE.format(split=split)
    episode = get_episode(dataset_path, episode_id)
    actual, gt, end, source, path = load_trajectory(directory, episode_id, record, gt_path)
    start = points([episode["start_position"]], "start")[0]
    goal = points([episode["goals"][0]["position"]], "goal")[0]
    if np.linalg.norm(actual[0] - start) > 0.25:
        raise ValueError("Trajectory start does not match dataset: %s" % path)
    instruction = episode.get("instruction", {})
    instruction = instruction.get("instruction_text", "") if isinstance(instruction, dict) else str(instruction)
    return dict(experiment=experiment, episode=episode, start=start, goal=goal, actual=actual,
                gt=gt, end=end, source=source, path=path, run=directory.name,
                instruction=instruction, metrics=record["metrics"])


def render(panels, grid, lower, upper, output, episode_id, annotate=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 * len(panels), 6.8), squeeze=False)
    try:
        for ax, panel in zip(axes[0], panels):
            actual = project(panel["actual"], grid, lower, upper)
            gt = project(panel["gt"], grid, lower, upper)
            start, goal = project([panel["start"], panel["goal"]], grid, lower, upper)
            terminal = panel["end"]
            end = actual[-1] if terminal is None else project([terminal], grid, lower, upper)[0]
            approximate = panel["source"] == "decision_poses_only"
            ax.imshow(grid, cmap=ListedColormap(["#ffffff", "#e0e3e7", "#9ba3af"]), vmin=0, vmax=2, interpolation="nearest")
            ax.plot(*gt.T, "--", color="#168257", lw=2, label="GT locations", zorder=3)
            ax.plot(*actual.T, color="#245bb2", lw=2, linestyle=":" if approximate else "-",
                    marker="o" if approximate else None, markersize=2.5,
                    label="Decision poses (approx.)" if approximate else "Recorded metric path", zorder=4)
            ax.scatter(*start, s=45, facecolors="white", edgecolors="#245bb2", lw=1.7, label="Start", zorder=5)
            ax.scatter(*goal, s=60, marker="*", color="#168257", label="Goal", zorder=5)
            ax.scatter(*end, s=45, marker="x", color="#c23a38", label="Last logged pose" if terminal is None else "Final pose", zorder=6)
            if annotate and approximate:
                for i, (x, y) in enumerate(actual):
                    ax.annotate(str(i), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
            heights = np.concatenate([panel["actual"][:, 1], panel["gt"][:, 1], [panel["goal"][1]], [] if terminal is None else [terminal[1]]])
            notes = []
            if approximate:
                notes.append("Decision poses only; final pose may be missing")
            elif not np.allclose(panel["actual"][-1], terminal, atol=0.05):
                notes.append("Final pose differs from metric-path endpoint")
            if np.max(np.abs(heights - panel["start"][1])) > 1.0:
                notes.append("Multi-level projection on start-floor map; other floors not shown")
            ax.set_title(panel["experiment"] + "\n" + metric_line(panel["metrics"]), fontsize=10)
            if notes:
                ax.set_xlabel("\n".join(notes), fontsize=8, color="#864b24")
            ax.set_xticks([]); ax.set_yticks([])
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
            ax.set_aspect("equal")
        # Standardize panel map extents; coordinates are shared across experiments.
        fig.suptitle("Episode %s\n%s" % (episode_id, textwrap.fill(panels[0]["instruction"], width=100)), fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "trajectory.png", dpi=300, bbox_inches="tight")
        fig.savefig(output / "trajectory.pdf", bbox_inches="tight")
        with (output / "sources.json").open("w", encoding="utf-8") as stream:
            json.dump([dict(experiment=p["experiment"], run_timestamp=p["run"], source=str(p["path"]), path_source=p["source"], metrics=p["metrics"]) for p in panels], stream, indent=2)
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-name", nargs="+", required=True, help="One or more experiment names, for side-by-side comparison")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--episode-id", nargs="+")
    choice.add_argument("--all", action="store_true", help="All completed episodes common to selected experiments")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--output-dir", default="logs/visualizations")
    parser.add_argument("--scenes-dir", default="data/scene_datasets")
    parser.add_argument("--dataset", help="Override dataset JSON or JSON.GZ path")
    parser.add_argument("--gt", help="Override GT JSON or JSON.GZ path (historical caches)")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--annotate-steps", action="store_true", help="Number historical decision poses")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", type=int, default=2, choices=range(1, 61), metavar="1..60")
    args = parser.parse_args(argv)
    if args.video and len(args.exp_name) != 1:
        parser.error("Video requires one experiment")
    if args.resolution < 64 or args.resolution > 4096:
        parser.error("--resolution must be between 64 and 4096")
    results = [read_results(args.logs_dir, exp) for exp in args.exp_name]
    common = set.intersection(*(set(r) for r in results))
    ids = sorted(common, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x)) if args.all else args.episode_id
    if not ids:
        parser.error("No completed episodes to plot")
    output_root = Path(args.output_dir) / "__vs__".join(component(exp) for exp in args.exp_name)
    errors = 0
    for episode_id in ids:
        try:
            panels = [load_panel(args, exp, episode_id, records[episode_id]) for exp, records in zip(args.exp_name, results)]
            first = panels[0]
            for p in panels[1:]:
                if p["episode"]["scene_id"] != first["episode"]["scene_id"] or not np.allclose(p["start"], first["start"]) or not np.allclose(p["goal"], first["goal"]) or p["instruction"] != first["instruction"]:
                    raise ValueError("Comparison episodes differ in scene, instruction, or start/goal")
            navmesh = navmesh_for(first["episode"]["scene_id"], args.scenes_dir)
            grid, lower, upper = load_map(navmesh, first["start"][1], args.resolution)
            output = (output_root / first["run"] if len(panels) == 1 else
                      Path(args.output_dir) / "comparison" / output_root.name / "__vs__".join(p["run"] for p in panels))
            output = output / ("episode_" + component(episode_id))
            if output.exists():
                raise ValueError("Output already exists: %s" % output)
            import tempfile
            output.parent.mkdir(parents=True, exist_ok=True)
            destination = output
            with tempfile.TemporaryDirectory(dir=output.parent) as staging:
                output = Path(staging) / "episode"
                render(panels, grid, lower, upper, output, episode_id, args.annotate_steps)
                if args.video:
                    if __package__:
                        from .navigation_video import write_video
                    else:
                        from navigation_video import write_video
                    write_video(first, episode_id, grid, lower, upper, output, args, project, navmesh)
                output.rename(destination)
            output = destination
            print("Saved %s" % output)
        except (OSError, KeyError, ValueError, RuntimeError, ImportError) as error:
            print("Episode %s: %s" % (episode_id, error))
            errors += 1
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
