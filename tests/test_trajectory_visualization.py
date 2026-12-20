"""Lightweight checks without Habitat, simulator, models, or API calls."""
import importlib.util
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "vlnce_baselines/common/analysis/visualization/trajectory.py"
spec = importlib.util.spec_from_file_location("trajectory", MODULE)
trajectory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trajectory)
METRICS = dict(success=1., spl=.7, distance_to_goal=1.5, ndtw=.6)


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.exp = "synthetic"
        self.record = dict(episode_id=7, metrics=METRICS,
                           timestamp=datetime(2026, 12, 19, 14).timestamp())

    def tearDown(self):
        self.temp.cleanup()

    def run_dir(self, hour, ids=("7",)):
        name = datetime(2026, 12, 19, hour).strftime(trajectory.STAMP_FORMAT)
        directory = self.root / "experiment_artifacts" / self.exp / name
        directory.mkdir(parents=True)
        (directory / "run_manifest.json").write_text(json.dumps(dict(
            run_timestamp=name, experiment_name=self.exp,
            dataset=dict(selected_episode_ids=list(ids), split="val_unseen"))))
        return directory

    def test_run_matching_and_no_older_fallback(self):
        earlier = self.run_dir(10)
        latest = self.run_dir(12)
        self.run_dir(13, ("8",))
        self.run_dir(15)
        self.assertEqual(trajectory.match_run(self.root, self.exp, 7, self.record)[0], latest)
        self.record["provenance"] = dict(run_timestamp=earlier.name)
        self.assertEqual(trajectory.match_run(self.root, self.exp, 7, self.record)[0], earlier)
        with self.assertRaises(ValueError):
            trajectory.load_trajectory(latest, 7, self.record, "missing.json")

    def test_history_does_not_invent_terminal(self):
        directory = self.run_dir(10)
        cache = directory / "cache/R2R"
        cache.mkdir(parents=True)
        (cache / "7_position.json").write_text(json.dumps([
            dict(step=0, position=[1, 0, 1]), dict(step=1, position=[2, 0, 2])]))
        gt = self.root / "gt.json"
        gt.write_text(json.dumps({"7": {"locations": [[1, 0, 1], [3, 0, 3]]}}))
        actual, truth, end, source, path = trajectory.load_trajectory(directory, 7, self.record, gt)
        self.assertEqual(source, "decision_poses_only")
        self.assertIsNone(end)
        np.testing.assert_array_equal(actual[-1], [2, 0, 2])
        np.testing.assert_array_equal(truth[-1], [3, 0, 3])

    def test_export_metric_path_and_separate_terminal(self):
        directory = self.run_dir(10)
        path = trajectory.save_episode_trajectory(directory, 7, [[1,0,1],[2,0,2]], [[1,0,1],[3,0,3]], [2,0,2.5], METRICS)
        actual, truth, end, source, loaded = trajectory.load_trajectory(directory, 7, self.record, "unused")
        self.assertEqual(path, loaded)
        np.testing.assert_array_equal(actual[-1], [2,0,2]); np.testing.assert_array_equal(end, [2,0,2.5])
        self.assertEqual(source, "metric_current_path")
        changed = dict(self.record, metrics=dict(METRICS, success=0.))
        with self.assertRaises(ValueError):
            trajectory.load_trajectory(directory, 7, changed, "unused")

    def test_coordinate_projection_and_render(self):
        grid = np.ones((20, 40), dtype=np.uint8)
        lower, upper = np.array([0., 0., 0.]), np.array([20., 1., 10.])
        p = np.array([[1.,0.,1.],[2.,0.,2.]])
        np.testing.assert_allclose(trajectory.project(p, grid, lower, upper), [[1.5,1.5],[3.5,3.5]])
        panel = dict(experiment="Synthetic", actual=p, gt=p, start=p[0], goal=p[-1],
                     end=None, source="decision_poses_only", instruction="Go forward", metrics=METRICS,
                     path=Path("synthetic.json"), run="synthetic")
        out = self.root / "render"
        trajectory.render([panel, dict(panel, experiment="Comparison")], grid, lower, upper, out, 7, True)
        for name in ("trajectory.png", "trajectory.pdf", "sources.json"):
            self.assertGreater((out / name).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
