"""CPU-only checks for bounded API retries and episode failure policy."""
import importlib.util
import ast
import json
import logging
import re
import time
import tempfile
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import httpx
import openai

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


api = load_module("rethink_api", "vlnce_baselines/common/navigator/api.py")
resume = load_module("rethink_resume", "vlnce_baselines/common/episode_resume.py")


class APIRecoveryTests(unittest.TestCase):
    def test_configurable_request_timeout(self):
        with patch.dict(api.os.environ, {}, clear=True):
            self.assertEqual(api.request_timeout_seconds(), 60.0)
        with patch.dict(api.os.environ, {"VLN_REQUEST_TIMEOUT_SECONDS": "180"}):
            client = api.llmClient("qwen3.8:27b")
            try:
                self.assertEqual(client.request_timeout_seconds, 180.0)
                self.assertEqual(api.request_timeout_seconds(), 180.0)
                client.client.close()
                client.client = MagicMock()
                client._completion_with_backoff()
                client.client.with_options.assert_called_once_with(timeout=180.0, max_retries=0)
            finally:
                client.client.close()
        for value in ("", "abc", "0", "-1", "nan", "inf", "-inf"):
            with self.subTest(value=value), patch.dict(api.os.environ, {"VLN_REQUEST_TIMEOUT_SECONDS": value}):
                with self.assertRaisesRegex(ValueError, "VLN_REQUEST_TIMEOUT_SECONDS.*finite positive"):
                    api.request_timeout_seconds()

    def test_server_errors_have_two_attempts_and_60_second_read_timeout(self):
        previous_wait = api.llmClient._completion_with_backoff.retry.wait
        api.llmClient._completion_with_backoff.retry.wait = lambda state: 0
        try:
            for status in (502, 503, 504):
                calls = []

                def handler(request):
                    calls.append(request)
                    return httpx.Response(status, json={"error": "test"}, request=request)

                client = api.llmClient("qwen3.8:27b")
                client.client.close()
                client.client = openai.OpenAI(
                    api_key="test", base_url="http://127.0.0.1:11434/v1/",
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)),
                )
                try:
                    with self.assertRaises(openai.APIStatusError) as exc:
                        client.gpt_infer("system", "user")
                    self.assertEqual(exc.exception.status_code, status)
                    self.assertEqual(len(calls), 2)
                    self.assertIsNotNone(client.last_request_elapsed_seconds)
                    self.assertTrue(all(req.extensions["timeout"]["read"] == 60.0 for req in calls))
                finally:
                    client.client.close()
        finally:
            api.llmClient._completion_with_backoff.retry.wait = previous_wait

    def test_180_second_timeout_retries_twice_and_manifest_uses_effective_value(self):
        calls = []

        def handler(request):
            calls.append(request)
            raise httpx.ReadTimeout("test timeout", request=request)

        with patch.dict(api.os.environ, {"VLN_REQUEST_TIMEOUT_SECONDS": "180"}), \
             patch.object(api.llmClient._completion_with_backoff.retry, "wait", return_value=0):
            client = api.llmClient("qwen3.8:27b", thinking=True)
            client.client.close()
            client.client = openai.OpenAI(
                api_key="test", base_url="http://127.0.0.1:11434/v1/",
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )
            try:
                with self.assertRaises(openai.APITimeoutError):
                    client.gpt_infer("system", "user")
                self.assertEqual(client.last_attempt_count, 2)
                self.assertEqual(len(calls), 2)
                self.assertTrue(all(req.extensions["timeout"]["read"] == 180 for req in calls))
                tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
                api_manifest = next(node for node in ast.walk(tree)
                                    if isinstance(node, ast.Dict) and any(
                                        isinstance(key, ast.Constant) and key.value == "timeout_seconds_per_attempt"
                                        for key in node.keys))
                expression = ast.Expression(body=api_manifest)
                metadata = eval(compile(ast.fix_missing_locations(expression), "manifest", "eval"), {
                    "request_timeout_seconds": api.request_timeout_seconds,
                    "MAX_REQUEST_ATTEMPTS": api.MAX_REQUEST_ATTEMPTS,
                })
                self.assertEqual(metadata, {
                    "timeout_seconds_per_attempt": 180.0,
                    "maximum_attempts": 2, "sdk_retries": 0,
                })
            finally:
                client.client.close()

    def test_local_service_requires_confirmed_connection_failure(self):
        client = api.llmClient("qwen3.8:27b")
        probe = MagicMock()
        probe.__enter__.return_value = probe
        try:
            with patch.object(api.httpx, "Client", return_value=probe):
                probe.get.side_effect = httpx.ConnectError("refused")
                self.assertTrue(client.local_service_unavailable())
                probe.get.side_effect = httpx.ReadTimeout("slow")
                self.assertFalse(client.local_service_unavailable())
                probe.get.side_effect = None
                self.assertFalse(client.local_service_unavailable())
        finally:
            client.client.close()

    def test_subset_resume_timeout_and_complete_target(self):
        targets = {str(i) for i in range(100)}
        selected = resume.select_episode_ids(
            ",".join(str(i) for i in range(88, 97)), targets
        )
        completed = {str(i): {} for i in range(88)}
        visited = set()
        attempted = []
        for i in range(100):
            if resume.episode_action(i, targets, completed, visited, selected) == "run":
                attempted.append(i)
                if i != 89:  # A timeout must leave the episode pending.
                    completed[str(i)] = {}
        self.assertEqual(attempted, list(range(88, 97)))
        self.assertEqual(len(completed), 96)
        self.assertEqual(targets - set(completed), {"89", "97", "98", "99"})
        visited.clear()
        retried = []
        for i in range(100):
            if resume.episode_action(i, targets, completed, visited, selected) == "run":
                retried.append(i)
                completed[str(i)] = {}
        self.assertEqual(retried, [89])
        self.assertEqual(len(completed), 97)
        self.assertNotEqual(set(completed), targets)
        self.assertEqual(targets - set(completed), {"97", "98", "99"})

    def test_completion_fields_and_real_episode_70(self):
        log = ROOT / "nav_log/navigator_log_7_20261217_153254_157612.log"
        if not log.exists():
            self.skipTest("local Episode 70 navigation log not available")
        lines = log.read_text().splitlines()
        status, fields, conflict = resume.completion_status("\n".join(lines[4556:4649]))
        self.assertEqual(status, "not")
        self.assertGreaterEqual(len(fields), 2)
        self.assertTrue(conflict)  # An earlier field has explanatory text.
        for response, expected in [("Done_or_Not: done\nDone_or_Not: not", "not"),
                                   ("done_or_not: DONE", "done"),
                                   ("Done_or_Not: not done", "unknown"),
                                   ("No field", "unknown")]:
            self.assertEqual(resume.completion_status(response)[0], expected)

    def test_thinking_request_switch(self):
        import json
        for enabled, expected in ((False, "none"), (True, "high")):
            seen = []
            def handler(request):
                seen.append(json.loads(request.content))
                return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}, request=request)
            client = api.llmClient("qwen3.8:27b", thinking=enabled)
            client.client.close()
            client.client = openai.OpenAI(api_key="test", base_url="http://127.0.0.1:11434/v1/",
                                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))
            try:
                self.assertEqual(client.gpt_infer("system", "user"), "ok")
                self.assertEqual(seen[0]["reasoning_effort"], expected)
            finally:
                client.client.close()

    def test_reformat_success_failure_and_unavailable(self):
        tree = ast.parse((ROOT / "vlnce_baselines/common/base_il_trainer_llm.py").read_text())
        function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "resolve_completion_status")
        function.body = [n for n in function.body if not (isinstance(n, ast.ImportFrom) and n.module == "vlnce_baselines.common.navigator.prompts")]
        scope = dict(completion_status=resume.completion_status, COMPLETION_REFORMAT={"system": "s", "user": "{}"},
                     time=time, json=json, re=re)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "resolver", "exec"), scope)
        resolve = scope["resolve_completion_status"]
        llm = SimpleNamespace(gpt_infer=MagicMock(return_value="Done_or_Not: not"),
                              request_stats=[{"total_tokens": 5}], last_attempt_count=1,
                              local_service_unavailable=lambda: False)
        navigator = SimpleNamespace(completion_response="The task is not finished.", llm=llm)
        logger = MagicMock()
        self.assertEqual(resolve(None, navigator, logger, 70, 10), "not")
        self.assertEqual(navigator.completion_response, "The task is not finished.")
        self.assertEqual(llm.gpt_infer.call_count, 1)
        llm.gpt_infer.return_value = "Done_or_Not: unknown"
        self.assertEqual(resolve(None, navigator, logger, 70, 10), "unknown")
        llm.gpt_infer.return_value = "commentary\nDone_or_Not: done"
        self.assertEqual(resolve(None, navigator, logger, 70, 10), "unknown")
        llm.gpt_infer.side_effect = openai.APITimeoutError(request=httpx.Request("POST", "http://localhost"))
        self.assertEqual(resolve(None, navigator, logger, 70, 10), "unknown")
        llm.local_service_unavailable = lambda: True
        with self.assertRaises(openai.APIConnectionError):
            resolve(None, navigator, logger, 70, 10)
        llm.gpt_infer.reset_mock(side_effect=True)
        navigator.completion_response = "Done_or_Not: done\nDone_or_Not: not"
        self.assertEqual(resolve(None, navigator, logger, 70, 10), "not")
        llm.gpt_infer.assert_not_called()

    def test_manifest_redaction_and_exclusive_write(self):
        values = ["run.py", "--api_key", "top-secret", "--token=abc", "API_KEY", "password123",
                  "--exp_name", "batch", "https://u:p@example.com/path", "https://u:p@example.com/?token=abc"]
        redacted = resume.redact_startup_arguments(values)
        for secret in ("top-secret", "abc", "password123", "u:p"):
            self.assertNotIn(secret, json.dumps(redacted))
        self.assertIn("batch", redacted)
        with tempfile.TemporaryDirectory() as directory:
            path = resume.write_experiment_manifest(directory, {"startup": redacted, "git": {"commit": "abc"}})
            self.assertEqual(json.loads(Path(path).read_text())["git"]["commit"], "abc")
            with self.assertRaises(FileExistsError):
                resume.write_experiment_manifest(directory, {"overwritten": True})
            self.assertEqual(json.loads(Path(path).read_text())["git"]["commit"], "abc")

    def test_request_metadata_matches_actual_payload(self):
        self.assertEqual(api.model_request_settings("qwen3.8:27b", True),
                         {"temperature": 0, "extra_body": {"reasoning_effort": "high"}})
        self.assertEqual(api.model_request_settings("qwen3.8:27b", False)["extra_body"],
                         {"reasoning_effort": "none"})
        self.assertEqual(api.REQUEST_TIMEOUT_SECONDS, 60.0)
        self.assertEqual(api.MAX_REQUEST_ATTEMPTS, 2)

    def test_subset_validation(self):
        for invalid in ("1,1", "1,", "-1", "4"):
            with self.assertRaises(ValueError):
                resume.select_episode_ids(invalid, {"1", "2", "3"})
        self.assertEqual(resume.select_episode_ids("", {"1", "2"}), {"1", "2"})


if __name__ == "__main__":
    unittest.main()
