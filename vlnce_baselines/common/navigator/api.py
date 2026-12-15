from openai import OpenAI
import base64
from io import BytesIO
from tenacity import retry, wait_random_exponential, stop_after_attempt



class llmClient:
    def __init__(self, model_type = '', api_key=None, base_url=None):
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
                base_url="http://localhost:11434/v1/"
            )
        elif model_type == "qwen3.8:27b":
            self.model = model_type
            self.client = OpenAI(
                api_key="not-needed",
                base_url=base_url or "http://127.0.0.1:11434/v1/"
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

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def _completion_with_backoff(self, **kwargs):
        return self.client.chat.completions.create(**kwargs)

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

    def gpt_infer(self, system_prompt, user_prompt, num_output=1, images=None):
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

        request_params = {
            "model": self.model,
            "messages": messages,
            "temperature": 0
        }
        
        if num_output == 1:
            chat_response = self._completion_with_backoff(**request_params)
            answer = chat_response.choices[0].message.content
            return answer
        else:
            responses = []
            for _ in range(num_output):
                chat_response = self._completion_with_backoff(**request_params)
                responses.append(chat_response.choices[0].message.content)
            return responses
