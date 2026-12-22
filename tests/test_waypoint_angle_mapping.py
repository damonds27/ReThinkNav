"""Test the actual RGB bucketing method without importing Habitat or a model."""
import ast
import math
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-4


def load_mapping():
    path = ROOT / "vlnce_baselines/common/base_il_trainer_llm.py"
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef)
                  and node.name == "construct_image_dicts")
    scope = {"np": np}
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, str(path), "exec"), scope)
    return scope["construct_image_dicts"]


def original_bucket(degrees):
    for index in range(1, 12):
        if (index - 1) * 30 < degrees <= index * 30:
            return str(index)
    return "0"


class WaypointAngleMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = staticmethod(load_mapping())

    def map_angles(self, angles, distances=None):
        images = {str(index): object() for index in range(12)}
        if distances is None:
            distances = [object() for _ in angles]
        result = self.mapping(None, distances, [angles], images)
        return result, images, distances

    def bucket(self, degrees):
        (images, _, _), _, _ = self.map_angles([np.deg2rad(degrees)])
        return next(iter(images))

    def test_all_boundaries_and_inside_tolerance(self):
        for boundary in range(0, 361, 30):
            expected = "0" if boundary in (0, 360) else str(boundary // 30)
            for delta in (0, -TOLERANCE / 2, TOLERANCE / 2,
                          -TOLERANCE * 0.99, TOLERANCE * 0.99):
                with self.subTest(boundary=boundary, delta=delta):
                    self.assertEqual(self.bucket(boundary + delta), expected)

    def test_outside_tolerance_preserves_original_bins(self):
        for boundary in range(0, 361, 30):
            for delta in (-TOLERANCE * 1.01, TOLERANCE * 1.01,
                          -TOLERANCE * 2, TOLERANCE * 2, -3, 3):
                degrees = boundary + delta
                with self.subTest(degrees=degrees):
                    self.assertEqual(self.bucket(degrees), original_bucket(degrees))

    def test_non_boundary_dense_regression(self):
        for degrees in np.arange(0.001, 360, 0.01):
            if abs(degrees - round(degrees / 30) * 30) > TOLERANCE:
                self.assertEqual(self.bucket(degrees), original_bucket(degrees))

    def test_abnormal_inputs_preserve_original_behavior(self):
        values = [-1e12, -720, -360, -330, -30.000001, -30, -29.999999,
                  -1, -0.001, 360.001, 361, 389.999999, 390, 390.000001,
                  720, 1e12, float("nan"), float("inf"), -float("inf")]
        with np.errstate(invalid="ignore"):
            for degrees in values:
                with self.subTest(degrees=degrees):
                    self.assertEqual(self.bucket(degrees), original_bucket(degrees))

    def test_float32_endpoint_noise(self):
        # 2*pi is rounded to float32 by the predictor at angle index zero.
        for angle in (float(np.float32(2 * math.pi)),
                      float(np.nextafter(np.float32(2 * math.pi), np.float32(0))),
                      float(np.float32(0)), -0.0,
                      float(np.float32(2 * math.pi) - 2 * math.pi),
                      float(2 * math.pi - np.float32(2 * math.pi))):
            with self.subTest(angle=angle):
                (images, radii, _), _, _ = self.map_angles([angle])
                self.assertEqual(list(images), ["0"])
                self.assertIs(radii["0"], angle)

    def test_actual_predictor_float32_expression(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        path = ROOT / "vlnce_baselines/models/Policy_ViewSelection.py"
        tree = ast.parse(path.read_text())
        assignment = next(node for node in ast.walk(tree)
                          if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name)
                                  and target.id == "angle_rad"
                                  for target in node.targets))
        expression = compile(ast.Expression(assignment.value), str(path), "eval")
        angles = eval(expression, {"math": math,
                                   "angle_idxes": torch.arange(120)}).tolist()
        for index, angle in enumerate(angles):
            with self.subTest(index=index, angle=angle):
                (images, radii, _), _, _ = self.map_angles([angle])
                self.assertEqual(list(images), [original_bucket(360 - index * 3)])
                self.assertIs(next(iter(radii.values())), angle)

    def test_images_actions_and_last_candidate_wins(self):
        # The corrected 240-degree candidate shares bucket 8 with 237 degrees.
        angles = [np.deg2rad(240.00000667860846), np.deg2rad(237),
                  np.deg2rad(60.00001533003045), np.deg2rad(58),
                  np.deg2rad(0.00001), np.deg2rad(359)]
        for order in (list(range(len(angles))), list(reversed(range(len(angles))))):
            ordered_angles = [angles[index] for index in order]
            distances = [object() for _ in order]
            (images, radii, actual_distances), source_images, _ = self.map_angles(
                ordered_angles, distances)
            expected_indices = {}
            for index, angle in enumerate(ordered_angles):
                degrees = np.rad2deg(angle)
                boundary = round(degrees / 30) * 30
                if abs(degrees - boundary) <= TOLERANCE:
                    degrees = boundary
                expected_indices[original_bucket(degrees)] = index
            self.assertEqual(list(images), list(expected_indices))
            self.assertEqual(list(radii), list(images))
            self.assertEqual(list(actual_distances), list(images))
            for key, index in expected_indices.items():
                self.assertIs(images[key], source_images[key])
                self.assertIs(radii[key], ordered_angles[index])
                self.assertIs(actual_distances[key], distances[index])


if __name__ == "__main__":
    unittest.main()
