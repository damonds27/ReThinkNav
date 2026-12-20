"""Exercise the trainer's timeout and movement blocks with a fake Habitat worker."""
import ast
import re
import importlib.util
import json
import logging
import random
import tempfile
import time
import unittest
from pathlib import Path

import httpx
import numpy as np
from openai import APITimeoutError, APIConnectionError

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("timeout_fallback", ROOT / "vlnce_baselines/common/timeout_fallback.py")
fallback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fallback)


def trainer_blocks():
    tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for idx, item in enumerate(body[:-1]):
                if (isinstance(item, ast.Try) and any(
                        isinstance(h.type, ast.Name) and h.type.id == "APITimeoutError"
                        for h in item.handlers)
                        and isinstance(body[idx + 1], ast.If)
                        and ast.dump(body[idx + 1].test) == ast.dump(ast.parse("not stop_flag", mode="eval").body)):
                    return compile(ast.fix_missing_locations(ast.Module(body=[item, body[idx + 1]], type_ignores=[])), "trainer-blocks", "exec")
    raise AssertionError("Trainer timeout/movement blocks not found")


class FakeEnv:
    def __init__(self):
        self.actions = []
        self.paths = []

    def step(self, actions):
        self.actions.extend(actions)
        return [({"positions": [[1, 0, 0]], "collisions": [False]}, 0, False, {"steps_taken": 20})]

    def call_at(self, index, method, args):
        self.paths.append((index, method, args))

    def current_episodes(self):
        return [type("Episode", (), {"episode_id": 181})()]


class FakeNavigator:
    def __init__(self, stage):
        self.stage = stage
        self.history_calls = 0
        self.llm = type("LLM", (), {"last_request_elapsed_seconds": 121.0})()

    def compute_relative_movements(self, *args):
        return []

    def estimate_completion(self, *args):
        if self.stage == "estimate_completion":
            raise APITimeoutError(request=httpx.Request("POST", "http://localhost"))
        return "not done"

    def detect_latest_loop_with_heading(self, *args):
        return False, {}

    def move_to_next_vp(self, *args):
        if self.stage == "move_to_next_vp":
            raise APITimeoutError(request=httpx.Request("POST", "http://localhost"))
        return ["1"], ["thought"], True, "score", "1"

    def test_decisions(self, *args):
        return "1", "thought", 0

    def save_history(self, *args):
        self.history_calls += 1
        if self.stage == "save_history":
            raise APITimeoutError(request=httpx.Request("POST", "http://localhost"))
        if self.stage == "normal":
            return args[5] + [{"step": args[1], "viewpoint": args[2], "observation": "visual", "thought": args[3]}]
        raise AssertionError("fallback must not request an LLM history summary")


class FakeTrainer:
    def resolve_completion_status(self, navigator, logger, episode_id, step):
        return "not"

    def generate_input(self, obs, step, episode_id):
        return "instruction", {}


class TimeoutFallbackTests(unittest.TestCase):
    def test_service_recovery_guard_stops_stalled_inference(self):
        tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
        guard = next(node for node in ast.walk(tree)
                     if isinstance(node, ast.FunctionDef) and node.name == "service_allows_recovery")
        wrapper = ast.parse(
            "def make_guard(navigator):\n"
            "    recovery_streak = 0\n"
            "    last_recovery_success_count = -1\n"
            "    fallback_service_stop = False\n"
            "    return service_allows_recovery\n"
        ).body[0]
        wrapper.body.insert(-1, guard)
        module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
        scope = {}
        exec(compile(module, "fallback-guard", "exec"), scope)
        llm = type("LLM", (), {"request_stats": [], "local_service_unavailable": lambda self: False})()
        navigator = type("Navigator", (), {"llm": llm})()
        check = scope["make_guard"](navigator)
        self.assertTrue(check())
        self.assertTrue(check())
        self.assertFalse(check())
        check = scope["make_guard"](navigator)
        self.assertTrue(check())
        llm.request_stats.append({})
        self.assertTrue(check())
        self.assertTrue(check())
        self.assertFalse(check())
        llm.local_service_unavailable = lambda: True
        self.assertFalse(scope["make_guard"](navigator)())

    def test_new_episode_resets_only_episode_state(self):
        tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(ast.parse("current_step == 0", mode="eval").body):
                assignments = [item for item in node.body if isinstance(item, ast.Assign)]
                if len(assignments) >= 5 and any(any(isinstance(n, ast.Name) and n.id == "last_estimation" for n in ast.walk(item)) for item in assignments):
                    break
        else:
            self.fail("episode initialization not found")
        assignments = [item for item in assignments if not any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "episode_action"
            for n in ast.walk(item))]
        code = compile(ast.fix_missing_locations(ast.Module(body=assignments, type_ignores=[])), "episode-reset", "exec")
        ns = dict(last_estimation="old", movements=["old"], min_step_length=8,
                  nav_history=["old"], error_number=2, score=1, pred_vp="1",
                  fallback_count=4, history_timeout_count=3, fallback_rng=None,
                  fallback_seed=4, ep=181, fallback_enabled=False, episode_rng=fallback.episode_rng,
                  recovery_streak=2)
        exec(code, ns)
        self.assertEqual((ns["last_estimation"], ns["movements"], ns["min_step_length"]), (None, [], 6))
        self.assertEqual((ns["nav_history"], ns["error_number"], ns["fallback_count"]), ([], 0, 0))
        self.assertEqual(ns["recovery_streak"], 2)

    def test_episode_entry_same_scene_cross_scene_resume_and_fallback(self):
        tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
        entry = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                     and ast.dump(n.test) == ast.dump(ast.parse("current_step == 0", mode="eval").body)
                     and any(isinstance(x, ast.Name) and x.id == "episode_action" for x in ast.walk(n)))
        wrapper = ast.parse("for ignored in range(1):\n    pass\n")
        wrapper.body[0].body = [entry]
        code = compile(ast.fix_missing_locations(wrapper), "actual-episode-entry", "exec")
        for scene, action, step in (("same", "run", 0), ("changed", "run", 0),
                                    ("resume-skip", "skip", 0), ("fallback-continuation", "run", 1)):
            with self.subTest(scene=scene):
                env = type("Env", (), {"reset_at": lambda self, i: ["new-observation"]})()
                ns = dict(current_step=step, episode_action=lambda *args: action, ep=70,
                          target_ids={"70"}, restored={}, visited=set(), selected_ids={"70"},
                          observations=["old-observation"], envs=env, needs_refresh=False,
                          last_estimation="old", movements=["old"], min_step_length=8,
                          nav_history=["old"], error_number=3, score=1, pred_vp="2",
                          fallback_count=2, history_timeout_count=1, fallback_rng=None,
                          fallback_seed=1, fallback_enabled=False, episode_rng=fallback.episode_rng,
                          recovery_streak=2)
                exec(code, ns)
                if action == "run" and step == 0:
                    self.assertEqual((ns["last_estimation"], ns["movements"], ns["min_step_length"], ns["nav_history"]),
                                     (None, [], 6, []))
                else:
                    self.assertEqual((ns["last_estimation"], ns["movements"], ns["min_step_length"], ns["nav_history"]),
                                     ("old", ["old"], 8, ["old"]))
                self.assertEqual(ns["recovery_streak"], 2)
                if action == "skip":
                    self.assertTrue(ns["needs_refresh"])

    def test_clip_loop_images_are_from_current_run(self):
        tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "CLIPSimilarity"]
        self.assertEqual(len(calls), 1)
        self.assertEqual([k.arg for k in calls[0].keywords], ["image_base_dir"])
        expr = ast.Expression(calls[0].keywords[0].value)
        import os
        config = type("Config", (), {"ARTIFACT_DIR": "/tmp/run-a"})()
        self.assertEqual(eval(compile(ast.fix_missing_locations(expr), "clip-path", "eval"),
                              {"os": os, "config": config}), "/tmp/run-a/images")

    def test_seed_isolated_and_empty_candidates(self):
        state = random.getstate()
        a = fallback.episode_rng(12, 181)
        b = fallback.episode_rng(12, 181)
        kwargs = ({"1": 0.5, "2": 1.0}, {"1": 1.5, "2": 2.0}, {"1": "a", "2": "b"})
        self.assertEqual([fallback.choose_waypoint(a, *kwargs)[0] for _ in range(10)],
                         [fallback.choose_waypoint(b, *kwargs)[0] for _ in range(10)])
        self.assertEqual(random.getstate(), state)
        self.assertEqual(fallback.choose_waypoint(a, {}, {}, {}), (None, []))

    def test_timeout_moves_actual_waypoint_and_updates_history_and_step(self):
        code = trainer_blocks()
        cases = [("estimate_completion", True, True, True, True),
                 ("move_to_next_vp", True, True, True, True),
                 ("save_history", True, True, True, True),
                 ("normal", False, True, True, True),
                 ("estimate_completion", False, True, True, False),
                 ("estimate_completion", True, False, True, False),
                 ("estimate_completion", True, True, False, False)]
        for stage, enabled, healthy, candidates, should_move in cases:
            with self.subTest(stage=stage, enabled=enabled, healthy=healthy), tempfile.TemporaryDirectory() as directory:
                env = FakeEnv()
                navigator = FakeNavigator(stage)
                events = []
                ns = dict(
                    joint_mode=False, stop_flag=False, ep=181, nav_logger=logging.getLogger("fallback-test"),
                    current_step=19, movements=[], navigator=navigator,
                    position_history=[{"step": 19, "position": [0, 0, 0], "heading": 0}],
                    actions="actions", landmarks="landmarks", history_traj="history", observation="obs", instruction="instruction",
                    last_estimation="old", viewpoint_images={"1": object(), "2": object()},
                    api_stage="navigation", time=time, position_file=str(Path(directory) / "position.json"),
                    self=FakeTrainer(), min_step_length=6, fallback_enabled=enabled,
                    APITimeoutError=APITimeoutError, service_allows_recovery=lambda: healthy,
                    choose_waypoint=fallback.choose_waypoint, fallback_rng=fallback.episode_rng(12, 181),
                    radius_dict={"1": 0.5, "2": 1.0}, distance_dict={"1": 1.5, "2": 2.0},
                    observe_dict={"1": "candidate one", "2": "candidate two"},
                    fallback_event=None, fallback_count=0, history_timeout_count=0, log_recovery=events.append,
                    append_timeout_history=fallback.append_timeout_history, envs=env,
                    nav_history=[], current_episodes=[type("Episode", (), {"episode_id": 181})()],
                    error_number=0, max_step_length=20, json=json,
                )
                if not candidates:
                    ns["radius_dict"] = {}
                if not should_move:
                    with self.assertRaises(APITimeoutError):
                        exec(code, ns)
                    self.assertEqual(env.actions, [])
                    self.assertEqual(ns["fallback_count"], 0)
                    continue
                exec(code, ns)
                self.assertEqual(len(env.actions), 1)
                direction = ns["next_vp"]
                self.assertEqual(env.actions[0]["action"]["action_args"],
                                 {"angle": ns["radius_dict"][direction], "distance": ns["distance_dict"][direction]})
                self.assertEqual(ns["current_step"], 20)
                self.assertTrue(ns["dones"][0])
                self.assertEqual(ns["fallback_count"], 0 if stage in ("save_history", "normal") else 1)
                self.assertEqual(ns["history_timeout_count"], 1 if stage == "save_history" else 0)
                self.assertEqual(ns["nav_history"][0]["viewpoint"], direction)
                if stage == "normal":
                    self.assertEqual(ns["nav_history"][0]["observation"], "visual")
                else:
                    self.assertIn("unavailable", ns["nav_history"][0]["observation"])
                self.assertEqual(json.loads(Path(ns["position_file"]).read_text())[-1]["pred_vp"], direction)
                self.assertEqual(env.paths[0][1], "change_current_path")
                if stage == "normal":
                    self.assertEqual(events, [])
                else:
                    self.assertEqual(events[0]["stage"], stage)
                    self.assertEqual(events[0]["request_elapsed_seconds"], 121.0)
                self.assertEqual(navigator.history_calls, 1 if stage in ("save_history", "normal") else 0)
                if stage == "estimate_completion":
                    self.assertEqual(ns["last_estimation"], "old")

    def test_metrics_use_real_observed_path_after_fallback(self):
        tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
        metric_block = None
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for idx, statement in enumerate(body):
                if isinstance(statement, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "metric" for t in statement.targets):
                    for end in range(idx, len(body)):
                        target = body[end]
                        if (isinstance(target, ast.Assign) and any(
                                isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                                and t.value.id == "metric"
                                and ast.literal_eval(t.slice.value if isinstance(t.slice, ast.Index) else t.slice) == "ndtw"
                                for t in target.targets)):
                            metric_block = body[idx:end + 1]
                            break
        self.assertIsNotNone(metric_block)
        episode = type("Episode", (), {"episode_id": 181, "info": {
            "current_path": [[0, 0, 0], [1, 0, 0]], "collisions": [False]}})()
        env = type("Env", (), {"current_episodes": lambda self: [episode]})()
        trainer = type("Trainer", (), {"gt_data": {"181": {"locations": [[0, 0, 0], [1, 0, 0]]}}})()
        config = type("Config", (), {"TASK_CONFIG": type("TaskConfig", (), {
            "TASK": type("Task", (), {"SUCCESS_DISTANCE": 3.0})()})()})()
        ns = dict(np=np, info={"steps_taken": 20, "position": {"distance": [4.0, 2.0]}},
                  envs=env, i=0, self=trainer, config=config,
                  fastdtw=lambda *args, **kwargs: (1.0, None),
                  NDTW=type("NDTW", (), {"euclidean_distance": None}))
        code = compile(ast.fix_missing_locations(ast.Module(body=metric_block, type_ignores=[])), "metrics", "exec")
        exec(code, ns)
        self.assertEqual(ns["metric"]["steps_taken"], 20)
        self.assertEqual(ns["metric"]["path_length"], 1.0)
        self.assertEqual(ns["metric"]["distance_to_goal"], 2.0)
        self.assertEqual(ns["metric"]["success"], 1.0)


if __name__ == "__main__":
    unittest.main()
