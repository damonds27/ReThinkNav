"""CPU-only checks for bounded API retries and episode failure policy."""
import importlib.util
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

    def test_subset_validation(self):
        for invalid in ("1,1", "1,", "-1", "4"):
            with self.assertRaises(ValueError):
                resume.select_episode_ids(invalid, {"1", "2", "3"})
        self.assertEqual(resume.select_episode_ids("", {"1", "2"}), {"1", "2"})


if __name__ == "__main__":
    unittest.main()
