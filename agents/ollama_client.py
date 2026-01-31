"""
Ollama LLM client for local model inference.

Provides a unified interface for interacting with Ollama-hosted models,
including support for tool/function calling patterns.
"""

import json
import logging
import requests
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class OllamaConfig:
    """Configuration for Ollama client."""
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2"  # Default model, can be changed
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: int = 300  # seconds (5 minutes for smaller models)
    stream: bool = False


class OllamaClient:
    """
    Client for interacting with Ollama API.

    Supports:
    - Basic chat completions
    - Tool/function calling via prompt engineering
    - Streaming responses
    - Multiple model support
    """

    def __init__(self, config: Optional[OllamaConfig] = None):
        self.config = config or OllamaConfig()
        self._check_connection()

    def _check_connection(self) -> bool:
        """Check if Ollama is running and accessible."""
        try:
            response = requests.get(
                f"{self.config.base_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "").split(":")[0] for m in models]
                logger.info(f"Connected to Ollama. Available models: {model_names}")
                return True
        except requests.exceptions.ConnectionError:
            logger.warning(
                f"Could not connect to Ollama at {self.config.base_url}. "
                "Make sure Ollama is running with 'ollama serve'"
            )
        except Exception as e:
            logger.warning(f"Ollama connection check failed: {e}")
        return False

    def list_models(self) -> List[str]:
        """List available models in Ollama."""
        try:
            response = requests.get(
                f"{self.config.base_url}/api/tags",
                timeout=10
            )
            if response.status_code == 200:
                models = response.json().get("models", [])
                return [m.get("name", "") for m in models]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
        return []

    def _format_tools_for_prompt(self, tools: List[Dict]) -> str:
        """Format tool schemas into a prompt section."""
        if not tools:
            return ""

        tool_descriptions = []
        for tool in tools:
            func = tool.get("function", {})
            name = func.get("name", "unknown")
            desc = func.get("description", "No description")
            params = func.get("parameters", {})

            param_desc = []
            props = params.get("properties", {})
            required = params.get("required", [])

            for param_name, param_info in props.items():
                param_type = param_info.get("type", "any")
                param_description = param_info.get("description", "")
                req_marker = "(required)" if param_name in required else "(optional)"
                param_desc.append(f"    - {param_name} ({param_type}) {req_marker}: {param_description}")

            params_str = "\n".join(param_desc) if param_desc else "    No parameters"
            tool_descriptions.append(f"  {name}:\n    Description: {desc}\n    Parameters:\n{params_str}")

        return "\n\nAvailable Tools:\n" + "\n\n".join(tool_descriptions)

    def _build_messages(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> str:
        """Build the prompt from messages and tools."""
        prompt_parts = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                prompt_parts.append(f"System: {content}")
                if tools:
                    prompt_parts.append(self._format_tools_for_prompt(tools))
            elif role == "user":
                prompt_parts.append(f"\nUser: {content}")
            elif role == "assistant":
                prompt_parts.append(f"\nAssistant: {content}")
            elif role == "tool":
                name = msg.get("name", "tool")
                prompt_parts.append(f"\nTool ({name}) Result: {content}")

        prompt_parts.append("\nAssistant:")
        return "\n".join(prompt_parts)

    def chat(
        self,
        messages: List[Dict],
        tools: Optional[List[Dict]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Send a chat completion request to Ollama.

        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: Optional list of tool schemas (formatted for prompt)
            model: Override default model
            temperature: Override default temperature
            max_tokens: Override default max tokens

        Returns:
            The assistant's response text
        """
        model = model or self.config.model
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens

        # For Ollama, we use the /api/generate endpoint with a formatted prompt
        # Some newer models support /api/chat, but generate is more universal
        prompt = self._build_messages(messages, tools)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": self.config.stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        try:
            response = requests.post(
                f"{self.config.base_url}/api/generate",
                json=payload,
                timeout=self.config.timeout
            )

            if response.status_code != 200:
                logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                return f"Error: Ollama API returned status {response.status_code}"

            result = response.json()
            return result.get("response", "")

        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out")
            return "Error: Request timed out. The model may be processing a complex query."
        except requests.exceptions.ConnectionError:
            logger.error("Could not connect to Ollama")
            return "Error: Could not connect to Ollama. Is it running?"
        except Exception as e:
            logger.error(f"Ollama request failed: {e}")
            return f"Error: {str(e)}"

    def chat_with_history(
        self,
        user_message: str,
        history: List[Dict],
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict]] = None
    ) -> str:
        """
        Convenience method for chat with conversation history.

        Args:
            user_message: The new user message
            history: Previous messages
            system_prompt: Optional system prompt
            tools: Optional tool schemas

        Returns:
            The assistant's response
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        return self.chat(messages, tools)

    def generate_embedding(self, text: str, model: Optional[str] = None) -> Optional[List[float]]:
        """
        Generate embeddings for text using Ollama.

        Args:
            text: Text to embed
            model: Model to use (defaults to config model)

        Returns:
            List of floats representing the embedding, or None on error
        """
        model = model or self.config.model

        try:
            response = requests.post(
                f"{self.config.base_url}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=30
            )

            if response.status_code == 200:
                return response.json().get("embedding")
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")

        return None

    def pull_model(self, model_name: str) -> bool:
        """
        Pull a model from the Ollama library.

        Args:
            model_name: Name of the model to pull

        Returns:
            True if successful
        """
        logger.info(f"Pulling model: {model_name}")
        try:
            response = requests.post(
                f"{self.config.base_url}/api/pull",
                json={"name": model_name},
                timeout=600,  # Models can take a while to download
                stream=True
            )

            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    status = data.get("status", "")
                    if "pulling" in status or "downloading" in status:
                        logger.info(f"  {status}")

            return response.status_code == 200
        except Exception as e:
            logger.error(f"Failed to pull model: {e}")
            return False


class MockOllamaClient:
    """
    Mock client for testing without Ollama running.

    Provides predictable responses for development and testing.
    """

    def __init__(self, config: Optional[OllamaConfig] = None):
        self.config = config or OllamaConfig()
        self.call_count = 0
        logger.info("Using MockOllamaClient - responses will be simulated")

    def list_models(self) -> List[str]:
        return ["mock-model"]

    def chat(
        self,
        messages: List[Dict],
        tools: Optional[List[Dict]] = None,
        **kwargs
    ) -> str:
        """Return a mock response that simulates tool usage."""
        self.call_count += 1

        # Get the last user message
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "")
                break

        # Simulate different responses based on iteration
        if self.call_count == 1 and tools:
            # First call - use a tool
            tool_name = tools[0]["function"]["name"] if tools else "unknown"
            return f"""I'll help with that task. Let me start by using the available tools.

```json
{{"tool": "{tool_name}", "arguments": {{}}}}
```
"""
        else:
            # Second call - provide final answer
            return f"""FINAL: Based on my analysis, here is my response to the task.

I've processed the information and completed the requested operation successfully."""

    def chat_with_history(self, user_message: str, history: List[Dict], **kwargs) -> str:
        messages = history + [{"role": "user", "content": user_message}]
        return self.chat(messages, **kwargs)


def create_client(use_mock: bool = False, **kwargs) -> OllamaClient:
    """
    Factory function to create an Ollama client.

    Args:
        use_mock: If True, return a mock client for testing
        **kwargs: Additional arguments for OllamaConfig

    Returns:
        OllamaClient or MockOllamaClient instance
    """
    config = OllamaConfig(**kwargs) if kwargs else None

    if use_mock:
        return MockOllamaClient(config)

    client = OllamaClient(config)

    # Check if we can connect, fall back to mock if not
    try:
        models = client.list_models()
        if not models:
            logger.warning("No models available in Ollama, using mock client")
            return MockOllamaClient(config)
    except Exception:
        logger.warning("Ollama not available, using mock client")
        return MockOllamaClient(config)

    return client
