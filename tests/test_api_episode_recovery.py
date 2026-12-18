"""CPU-only checks for bounded API retries and episode failure policy."""
import importlib.util
from pathlib import Path
import unittest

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
                    self.assertTrue(all(req.extensions["timeout"]["read"] == 60.0 for req in calls))
                finally:
                    client.client.close()
        finally:
            api.llmClient._completion_with_backoff.retry.wait = previous_wait

    def test_failure_circuit(self):
        for status in (502, 503, 504, None):
            self.assertFalse(resume.stop_on_api_failure(status, False, False, 1))
            self.assertTrue(resume.stop_on_api_failure(status, False, False, 3))
        self.assertTrue(resume.stop_on_api_failure(None, True, False, 1))
        self.assertFalse(resume.stop_on_api_failure(None, True, True, 1))
        self.assertTrue(resume.stop_on_api_failure(401, False, False, 1))


if __name__ == "__main__":
    unittest.main()
