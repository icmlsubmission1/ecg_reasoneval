
from typing import Literal, List, Union
from abc import abstractmethod
from google import genai
from google.genai import types
from google.genai.types import GenerateContentConfig, Part
import numpy as np
import re
from openai import OpenAI
from anthropic import Anthropic
import json
import time
import base64
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from ecg_reasoneval.utils.APIkeys import OPENAI_API_KEY, GEMINI_API_KEY, CLAUDE_API_KEY

class Base_APIConfig():
    def __init__(self, api_key: str):
        self.api_key = api_key

class LLMText_APIConfig(Base_APIConfig):
    def __init__(self, 
                 model_type: Literal["gemini"],
                 api_key: str):
        self.model_type = model_type
        super().__init__(api_key)
    
    @abstractmethod
    def send_chatmsg(self, text):
        pass

    def _load_image(self, image_path: str) -> tuple[bytes, str]:
        """Load an image from file path and return bytes + MIME type."""
        path = Path(image_path)

        extension = path.suffix.lower()
        mime_types = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.gif': 'image/gif',
            '.webp': 'image/webp',
            '.bmp': 'image/bmp'
        }
        mime_type = mime_types.get(extension, 'image/png')

        with open(path, 'rb') as f:
            image_data = f.read()

        return image_data, mime_type

class LLMEmbed_APIConfig(Base_APIConfig):
    def __init__(self, 
                 model_type: Literal["gemini"],
                 api_key: str):
        self.model_type = model_type
        super().__init__(api_key)

    @abstractmethod
    def get_embedding(self, text: str):
        pass

class GeminiText_APIConfig(LLMText_APIConfig):
    def __init__(self,
                 model_name: Literal["gemini-2.5-pro", 
                                     "gemini-2.5-flash", 
                                      "gemini-2.5-flash-lite",
                                      "gemini-2.0-flash-lite",
                                     "gemini-3-flash-preview",
                                     "gemini-3-pro-preview"] = "gemini-2.5-pro",
                 api_key=GEMINI_API_KEY,
                 temperature: float | None = None):
        super().__init__(model_type="gemini", api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    def init_client(self):
        self.client = genai.Client(api_key=self.api_key)
        config_kwargs = {}
        if self.temperature is not None:
            config_kwargs["temperature"] = self.temperature
        config = GenerateContentConfig(**config_kwargs)
        self.chat = self.client.chats.create(
            model=self.model_name,
            config=config
        )

    def send_chatmsg(self, text):
        response = self.chat.send_message(text)
        response_text = response.text
        matched_code = re.search(r"```python\n(.*?)```", response_text, re.DOTALL)
        function_code = matched_code.group(1).strip() if matched_code else None

        matched_json = re.search(r"```json\n(.*?)```", response_text, re.DOTALL)
        json_list = []
        if matched_json:
            json_list = json.loads(matched_json.group(1).strip())

        return function_code, json_list, response_text, response

    def _load_image(self, image_path: str) -> Part:
        """Load an image and convert to Part object."""
        image_data, mime_type = super()._load_image(image_path)
        return Part.from_bytes(data=image_data, mime_type=mime_type)

    def send_chatmsg_with_image(self, 
                                 text: str, 
                                 image_paths: Union[str, List[str]]) -> tuple:
        """
        Send a message with one or more images.
        
        Args:
            text: The text prompt to send
            image_paths: Single image path or list of image paths
            
        Returns:
            tuple: (function_code, json_list, response_text, response)
        """
        # Handle single image or list of images
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        # Build content parts: images first, then text
        parts = []
        for img_path in image_paths:
            parts.append(self._load_image(img_path))
        parts.append(text)
        print(parts)
        
        # Send message with images and text
        response = self.chat.send_message(parts)
        response_text = response.text
        
        matched_code = re.search(r"```python\n(.*?)```", response_text, re.DOTALL)
        function_code = matched_code.group(1).strip() if matched_code else None

        matched_json = re.search(r"```json\n(.*?)```", response_text, re.DOTALL)
        json_list = []
        if matched_json:
            json_list = json.loads(matched_json.group(1).strip())

        return function_code, json_list, response_text, response

class GeminiEmbed_APIConfig(LLMEmbed_APIConfig):
    def __init__(self,
                 model_name: Literal[
                                     "text-embedding-004", # old legacy version
                                     "gemini-embedding-001", # 25/7 https://developers.googleblog.com/gemini-embedding-available-gemini-api/
                                     "gemini-embedding-exp-03-07", # 25/3 https://developers.googleblog.com/gemini-embedding-text-model-now-available-gemini-api/
                                     ] = "gemini-embedding-001",
                 embed_dim: int = 3072,
                 api_key=GEMINI_API_KEY):
        super().__init__(model_type="gemini", api_key=api_key)
        self.model_name = model_name
        self.embed_dim = embed_dim
    
    def get_embedding(self, text):
        client = genai.Client(api_key=self.api_key)

        response = client.models.embed_content(
            model=self.model_name,
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                title="ECG Diagnosis Reference",
                output_dimensionality=self.embed_dim  # <--- Add this here
            )
        )
        
        return np.array(response.embeddings[0].values).astype('float32')

class OpenAIText_APIConfig(LLMText_APIConfig):
    def __init__(self,
                 model_name: Literal[
                                     "gpt-5.2-pro", 
                                     "gpt-5.2", "gpt-5-mini", "gpt-5-nano", 
                                     "gpt-4o", 
                                     "gpt-4-turbo", 
                                     "gpt-3.5-turbo"] = "gpt-5.2",
                 api_key=OPENAI_API_KEY,
                 system_instruction: str = "You are a helpful assistant."):
        super().__init__(model_type="openai", api_key=api_key)
        self.model_name = model_name
        self.system_instruction = system_instruction
        self.history = [] 

    def init_client(self):
        self.client = OpenAI(api_key=self.api_key)
        # Note: In the Responses API, we don't need to preload the system message 
        # into self.history. We will pass it via the 'instructions' parameter.
        self.history = []

    def send_chatmsg(self, text):
        # 1. Append User Message
        self.history.append({"role": "user", "content": text})

        try:
            # 2. Send Request via v1/responses
            # The 'input' parameter accepts the conversation history (list of messages)
            # The 'instructions' parameter handles the system/developer prompt
            response = self.client.responses.create(
                model=self.model_name,
                input=self.history,
                instructions=self.system_instruction
            )
            
            # 3. Extract Response Text
            # The Responses API provides a direct helper property for the text output
            response_text = response.output_text
            
            # 4. Append Assistant Response (maintain manual history state)
            self.history.append({"role": "assistant", "content": response_text})

            # 5. Extract Code (Regex logic)
            matched_code = re.search(r"```python\n(.*?)```", response_text, re.DOTALL)
            function_code = matched_code.group(1).strip() if matched_code else None

            matched_json = re.search(r"```json\n(.*?)```", response_text, re.DOTALL)
            json_list = []
            if matched_json:
                try:
                    json_list = json.loads(matched_json.group(1).strip())
                except json.JSONDecodeError:
                    pass # Handle JSON errors gracefully

            return function_code, json_list, response_text, response

        except Exception as e:
            print(f"OpenAI Responses API Error: {e}")
            return None, None, str(e), None

class OpenAIEmbed_APIConfig(LLMEmbed_APIConfig):
    def __init__(self,
                 model_name: Literal[
                                     "text-embedding-3-small", # Max 1536 dims
                                     "text-embedding-3-large", # Max 3072 dims
                                     "text-embedding-ada-002"  # Fixed 1536 dims
                                     ] = "text-embedding-3-large",
                 embed_dim: int = 3072,
                 api_key=OPENAI_API_KEY):
        super().__init__(model_type="openai", api_key=api_key)
        self.model_name = model_name
        self.embed_dim = embed_dim
    
    def get_embedding(self, text):
        client = OpenAI(api_key=self.api_key)

        # Build arguments dynamically
        kwargs = {
            "model": self.model_name,
            "input": text
        }
        
        # OpenAI only supports the 'dimensions' parameter on v3 models
        if "text-embedding-3" in self.model_name:
            kwargs["dimensions"] = self.embed_dim

        response = client.embeddings.create(**kwargs)
        
        return np.array(response.data[0].embedding).astype('float32')


# https://platform.claude.com/docs/en/about-claude/models/overview
class ClaudeText_APIConfig(LLMText_APIConfig):
    def __init__(self,
                 model_name: Literal[
                                     "claude-3-haiku-20240307",
                                     "claude-opus-4-5-20251101",
                                     "claude-sonnet-4-5-20250929"] = "claude-3-5-sonnet-20241022",
                 api_key=CLAUDE_API_KEY,
                 system_instruction: str = "You are a helpful assistant.",
                 max_tokens: int = 1024,
                 temperature: float = 0.2):
        super().__init__(model_type="claude", api_key=api_key)
        self.model_name = model_name
        self.system_instruction = system_instruction
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.history = []

    def init_client(self):
        self.client = Anthropic(api_key=self.api_key)
        self.history = []

    def _load_image(self, image_path: str) -> dict:
        """Load an image and convert to Claude image block."""
        image_data, mime_type = super()._load_image(image_path)
        encoded = base64.b64encode(image_data).decode("ascii")
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime_type,
                "data": encoded
            }
        }

    def send_chatmsg_with_image(self,
                                text: str,
                                image_paths: Union[str, List[str]]) -> tuple:
        """
        Send a message with one or more images.

        Args:
            text: The text prompt to send
            image_paths: Single image path or list of image paths

        Returns:
            tuple: (function_code, json_list, response_text, response)
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]

        content = []
        for img_path in image_paths:
            content.append(self._load_image(img_path))
        content.append({"type": "text", "text": text})

        self.history.append({"role": "user", "content": content})

        def _send_request():
            response = self.client.messages.create(
                model=self.model_name,
                messages=self.history,
                system=self.system_instruction,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )

            response_text = "".join(
                block.text for block in response.content
                if getattr(block, "text", None) is not None
            )

            self.history.append({"role": "assistant", "content": response_text})

            matched_code = re.search(r"```python\n(.*?)```", response_text, re.DOTALL)
            function_code = matched_code.group(1).strip() if matched_code else None

            matched_json = re.search(r"```json\n(.*?)```", response_text, re.DOTALL)
            json_list = []
            if matched_json:
                try:
                    json_list = json.loads(matched_json.group(1).strip())
                except json.JSONDecodeError:
                    pass

            return function_code, json_list, response_text, response

        delays = [60, 180]
        attempt = 0
        while True:
            try:
                return _send_request()
            except Exception as e:
                if attempt >= len(delays):
                    print(f"Claude API Error (final failure after retries): {e}")
                    return None, None, str(e), None
                wait_seconds = delays[attempt]
                print(f"Claude API Error: {e}. Retrying in {wait_seconds} seconds...")
                time.sleep(wait_seconds)
                attempt += 1

    def send_chatmsg(self, text):
        self.history.append({"role": "user", "content": text})

        def _send_request():
            response = self.client.messages.create(
                model=self.model_name,
                messages=self.history,
                system=self.system_instruction,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )

            response_text = "".join(
                block.text for block in response.content
                if getattr(block, "text", None) is not None
            )

            self.history.append({"role": "assistant", "content": response_text})

            matched_code = re.search(r"```python\n(.*?)```", response_text, re.DOTALL)
            function_code = matched_code.group(1).strip() if matched_code else None

            matched_json = re.search(r"```json\n(.*?)```", response_text, re.DOTALL)
            json_list = []
            if matched_json:
                try:
                    json_list = json.loads(matched_json.group(1).strip())
                except json.JSONDecodeError:
                    pass

            return function_code, json_list, response_text, response

        delays = [60, 180]
        attempt = 0
        while True:
            try:
                return _send_request()
            except Exception as e:
                if attempt >= len(delays):
                    print(f"Claude API Error (final failure after retries): {e}")
                    return None, None, str(e), None
                wait_seconds = delays[attempt]
                print(f"Claude API Error: {e}. Retrying in {wait_seconds} seconds...")
                time.sleep(wait_seconds)
                attempt += 1


class MedGemmaEmbed_LocalConfig(LLMEmbed_APIConfig):
    def __init__(self, 
                 # You can point this to any medical fine-tune on HuggingFace
                 model_name = "medgemma-1.5-4b-it",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        
        super().__init__(model_type="local_gemma", api_key=None)
        model_path = f"google/{model_name}" 
        self.embed_dim = 2560        
        self.device = device
        self.model_name = model_path
        
        print(f"Loading {model_path} model to {self.device}...")
        
        # 1. Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)        
        
        # 2. Load Model (Base model is sufficient for embeddings)
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if "cuda" in device else torch.float32
        ).to(self.device)
        
        self.model.eval() # Set to evaluation mode

    def get_embedding(self, text):
        # 1. Tokenize
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=2048
        ).to(self.device)

        # 2. Forward Pass (No Gradients)
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # 3. Extraction Strategy: Mean Pooling
        # We take the average of the last hidden states to represent the whole sentence
        # (outputs.last_hidden_state has shape [batch, seq_len, hidden_dim])
        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
        
        sum_embeddings = torch.sum(token_embeddings * attention_mask, 1)
        sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
        
        embedding = sum_embeddings / sum_mask
        
        # Return as simple numpy array (flattened)
        return embedding.cpu().numpy()[0].astype('float32')
