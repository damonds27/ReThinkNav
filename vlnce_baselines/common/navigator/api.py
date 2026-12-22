from openai import OpenAI
import httpx
from urllib.parse import urlparse
import base64
from io import BytesIO
import time
import math
import os
from tenacity import retry, wait_random_exponential, stop_after_attempt



REQUEST_TIMEOUT_SECONDS = 60.0
MAX_REQUEST_ATTEMPTS = 2


def request_timeout_seconds():
    value = os.environ.get("VLN_REQUEST_TIMEOUT_SECONDS")
    if value is None:
        return REQUEST_TIMEOUT_SECONDS
    try:
        timeout = float(value)
    except ValueError:
        raise ValueError("VLN_REQUEST_TIMEOUT_SECONDS must be a finite positive number") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("VLN_REQUEST_TIMEOUT_SECONDS must be a finite positive number")
    return timeout


def model_request_settings(model, thinking):
    settings = {"temperature": 0}
    if model == "qwen3.8:27b":
        settings["extra_body"] = {"reasoning_effort": "high" if thinking else "none"}
    return settings


class llmClient:
    def __init__(self, model_type = '', api_key=None, base_url=None, thinking=False):
        if thinking and model_type != "qwen3.8:27b":
            raise ValueError("Thinking mode is currently supported only for qwen3.8:27b")
        self.thinking = thinking
        self.request_timeout_seconds = request_timeout_seconds()
        # Per-request telemetry; populated by gpt_infer().
        self.request_stats = []
        self.last_request_elapsed_seconds = None
        self.last_attempt_count = 0
        '''
        Initialize LLM client based on model type and API key.
        
        Args:
            model_type (str): Either "gpt" or "opensource"
            api_key (str): API key for OpenAI (if using GPT)
        '''
        # Configure based on model type
        if  model_type == "qwen3:32b":
            self.model = model_type
            self.client = OpenAI(
                api_key="not-needed",
                base_url="http://localhost:11434/v1/",
                http_client=httpx.Client(trust_env=False)
            )
        elif model_type == "qwen3.8:27b":
            self.model = model_type
            endpoint = base_url or "http://127.0.0.1:11434/v1/"
            # A local Ollama connection must not be sent to an HTTP proxy.
            local = urlparse(endpoint).hostname in ("127.0.0.1", "localhost", "::1")
            self.client = OpenAI(
                api_key="not-needed",
                base_url=endpoint,
                **({"http_client": httpx.Client(trust_env=False)} if local else {})
            )
        elif model_type == "qwen3-max-preview":
            self.model = model_type
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}. Use 'gpt' or 'opensource'.")
        
        print(f"Initialized LLM client with model: {self.model}")

    def set_model(self, model):
        self.model = model

    def local_service_unavailable(self):
        """Only a failed TCP connection to local Ollama confirms it is down."""
        endpoint = urlparse(str(self.client.base_url))
        if endpoint.hostname not in ("127.0.0.1", "localhost", "::1"):
            return False
        try:
            with httpx.Client(trust_env=False, timeout=3.0) as client:
                client.get(f"{endpoint.scheme}://{endpoint.netloc}/api/tags")
        except httpx.ConnectError:
            return True
        except httpx.RequestError:
            return False
        return False

    @retry(wait=wait_random_exponential(min=1, max=2), stop=stop_after_attempt(MAX_REQUEST_ATTEMPTS), reraise=True)
    def _completion_with_backoff(self, **kwargs):
        self.last_attempt_count += 1
        # Disable SDK retries so Tenacity alone controls the attempt budget.
        return self.client.with_options(timeout=self.request_timeout_seconds, max_retries=0).chat.completions.create(**kwargs)

    @staticmethod
    def _encode_image(image):
        """Convert a local image (PIL image, bytes, or file path) to a data URL."""
        if isinstance(image, str) and image.startswith("data:image/"):
            return image
        if isinstance(image, bytes):
            image_bytes = image
        elif isinstance(image, str):
            with open(image, "rb") as image_file:
                image_bytes = image_file.read()
        else:
            buffer = BytesIO()
            image.save(buffer, format="JPEG")
            image_bytes = buffer.getvalue()
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"

    def _record_request_stats(self, response, elapsed_seconds):
        """Store timing and token usage reported by the OpenAI-compatible API."""
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        total_tokens = getattr(usage, "total_tokens", None) if usage else None
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

        self.request_stats.append({
            "elapsed_seconds": elapsed_seconds,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        })

    def gpt_infer(self, system_prompt, user_prompt, num_output=1, images=None, response_format=None):
        self.last_attempt_count = 0
        if images:
            user_content = [{"type": "text", "text": user_prompt}]
            for image in images:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": self._encode_image(image)}
                })
        else:
            user_content = user_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]

        request_params = {"model": self.model, "messages": messages}
        request_params.update(model_request_settings(self.model, self.thinking))
        if response_format is not None:
            request_params['response_format'] = response_format

        if num_output == 1:
            request_started_at = time.perf_counter()
            try:
                chat_response = self._completion_with_backoff(**request_params)
            finally:
                self.last_request_elapsed_seconds = time.perf_counter() - request_started_at
            request_elapsed = time.perf_counter() - request_started_at
            self._record_request_stats(chat_response, request_elapsed)
            answer = chat_response.choices[0].message.content
            return answer
        else:
            responses = []
            for _ in range(num_output):
                request_started_at = time.perf_counter()
                try:
                    chat_response = self._completion_with_backoff(**request_params)
                finally:
                    self.last_request_elapsed_seconds = time.perf_counter() - request_started_at
                request_elapsed = time.perf_counter() - request_started_at
                self._record_request_stats(chat_response, request_elapsed)
                responses.append(chat_response.choices[0].message.content)
            return responses
