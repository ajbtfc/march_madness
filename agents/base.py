"""
Base classes for the multi-agent system.

Defines the core Agent, Tool, and ToolRegistry classes that form
the foundation of the agent system.
"""

import json
import re
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Result from a tool execution."""
    success: bool
    output: Any
    error: Optional[str] = None
    execution_time: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "error": self.error,
            "execution_time": self.execution_time
        }


@dataclass
class Tool:
    """
    Represents a callable tool that agents can use.

    Attributes:
        name: Unique identifier for the tool
        description: Human-readable description for the LLM
        function: The actual callable to execute
        parameters: JSON Schema describing the parameters
        required_params: List of required parameter names
    """
    name: str
    description: str
    function: Callable
    parameters: Dict[str, Any] = field(default_factory=dict)
    required_params: List[str] = field(default_factory=list)

    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with the given arguments."""
        import time
        start = time.time()

        try:
            # Validate required parameters
            missing = [p for p in self.required_params if p not in kwargs]
            if missing:
                return ToolResult(
                    success=False,
                    output=None,
                    error=f"Missing required parameters: {missing}"
                )

            result = self.function(**kwargs)
            execution_time = time.time() - start

            return ToolResult(
                success=True,
                output=result,
                execution_time=execution_time
            )
        except Exception as e:
            execution_time = time.time() - start
            return ToolResult(
                success=False,
                output=None,
                error=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
                execution_time=execution_time
            )

    def to_schema(self) -> Dict:
        """Convert tool to JSON schema format for LLM."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": self.required_params
                }
            }
        }


class ToolRegistry:
    """
    Central registry for all available tools.

    Allows dynamic registration and lookup of tools by name.
    Tools can be grouped by category for organization.
    """

    def __init__(self):
        self._tools: Dict[str, Tool] = {}
        self._categories: Dict[str, List[str]] = {}

    def register(self, tool: Tool, category: str = "general") -> None:
        """Register a tool in the registry."""
        self._tools[tool.name] = tool
        if category not in self._categories:
            self._categories[category] = []
        if tool.name not in self._categories[category]:
            self._categories[category].append(tool.name)
        logger.info(f"Registered tool: {tool.name} in category: {category}")

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def get_by_category(self, category: str) -> List[Tool]:
        """Get all tools in a category."""
        names = self._categories.get(category, [])
        return [self._tools[name] for name in names if name in self._tools]

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    def list_categories(self) -> List[str]:
        """List all categories."""
        return list(self._categories.keys())

    def get_schemas(self, tool_names: Optional[List[str]] = None) -> List[Dict]:
        """Get JSON schemas for tools (for LLM consumption)."""
        if tool_names is None:
            tool_names = self.list_tools()
        return [self._tools[name].to_schema() for name in tool_names if name in self._tools]

    def execute(self, name: str, **kwargs) -> ToolResult:
        """Execute a tool by name."""
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                success=False,
                output=None,
                error=f"Tool not found: {name}"
            )
        return tool.execute(**kwargs)


@dataclass
class Message:
    """A message in the conversation history."""
    role: str  # 'system', 'user', 'assistant', 'tool'
    content: str
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # For tool messages
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """Convert to dictionary for API calls."""
        d = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d


class Agent(ABC):
    """
    Base class for all agents in the system.

    An agent has:
    - A name and role description
    - Access to a set of tools
    - An LLM client for reasoning
    - Conversation history
    - Ability to checkpoint state
    """

    def __init__(
        self,
        name: str,
        role: str,
        llm_client: Any,
        tool_registry: ToolRegistry,
        allowed_tools: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = 10
    ):
        self.name = name
        self.role = role
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.allowed_tools = allowed_tools or tool_registry.list_tools()
        self.max_iterations = max_iterations
        self.history: List[Message] = []
        self.state: Dict[str, Any] = {}

        # Build system prompt
        self.system_prompt = system_prompt or self._build_system_prompt()
        self.history.append(Message(role="system", content=self.system_prompt))

    def _build_system_prompt(self) -> str:
        """Build the system prompt for this agent."""
        tools_desc = "\n".join([
            f"- {name}: {self.tool_registry.get(name).description}"
            for name in self.allowed_tools
            if self.tool_registry.get(name)
        ])

        return f"""You are {self.name}, an AI agent with the following role:
{self.role}

You have access to the following tools:
{tools_desc}

To use a tool, respond with a JSON object in this format:
```json
{{"tool": "tool_name", "arguments": {{"param1": "value1", "param2": "value2"}}}}
```

You can use multiple tools by returning an array of tool calls:
```json
[
  {{"tool": "tool1", "arguments": {{}}}},
  {{"tool": "tool2", "arguments": {{}}}}
]
```

After executing tools, analyze the results and either:
1. Use more tools if needed
2. Provide your final response starting with "FINAL:"

Always explain your reasoning before using tools.
Be concise but thorough in your analysis."""

    def _parse_tool_calls(self, response: str) -> List[Dict]:
        """Extract tool calls from LLM response."""
        tool_calls = []

        # Try to find JSON blocks in the response
        json_pattern = r'```(?:json)?\s*(\[[\s\S]*?\]|\{[\s\S]*?\})\s*```'
        matches = re.findall(json_pattern, response)

        for match in matches:
            try:
                parsed = json.loads(match)
                if isinstance(parsed, list):
                    for item in parsed:
                        if "tool" in item:
                            tool_calls.append(item)
                elif isinstance(parsed, dict) and "tool" in parsed:
                    tool_calls.append(parsed)
            except json.JSONDecodeError:
                continue

        # Also try to find inline JSON (not in code blocks)
        if not tool_calls:
            try:
                # Look for patterns like {"tool": "..."}
                inline_pattern = r'\{[^{}]*"tool"[^{}]*\}'
                inline_matches = re.findall(inline_pattern, response)
                for match in inline_matches:
                    parsed = json.loads(match)
                    if "tool" in parsed:
                        tool_calls.append(parsed)
            except (json.JSONDecodeError, AttributeError):
                pass

        return tool_calls

    def _execute_tool_calls(self, tool_calls: List[Dict]) -> List[ToolResult]:
        """Execute a list of tool calls."""
        results = []
        for call in tool_calls:
            tool_name = call.get("tool")
            arguments = call.get("arguments", {})

            if tool_name not in self.allowed_tools:
                results.append(ToolResult(
                    success=False,
                    output=None,
                    error=f"Tool '{tool_name}' is not in allowed tools for this agent"
                ))
                continue

            logger.info(f"[{self.name}] Executing tool: {tool_name} with args: {arguments}")
            result = self.tool_registry.execute(tool_name, **arguments)
            results.append(result)
            logger.info(f"[{self.name}] Tool result: success={result.success}")

        return results

    def run(self, task: str) -> str:
        """
        Run the agent on a task.

        The agent will:
        1. Receive the task
        2. Reason about what tools to use
        3. Execute tools iteratively
        4. Return final response
        """
        self.history.append(Message(role="user", content=task))

        for iteration in range(self.max_iterations):
            logger.info(f"[{self.name}] Iteration {iteration + 1}/{self.max_iterations}")

            # Get LLM response
            response = self.llm_client.chat(
                messages=[m.to_dict() for m in self.history],
                tools=self.tool_registry.get_schemas(self.allowed_tools)
            )

            self.history.append(Message(role="assistant", content=response))

            # Check if this is a final response
            if response.strip().upper().startswith("FINAL:"):
                return response[6:].strip()

            # Parse and execute tool calls
            tool_calls = self._parse_tool_calls(response)

            if not tool_calls:
                # No tool calls and not final - prompt for action
                if "FINAL:" in response.upper():
                    # Extract everything after FINAL:
                    idx = response.upper().index("FINAL:")
                    return response[idx + 6:].strip()
                # Assume the response itself is the final answer
                return response

            # Execute tools
            results = self._execute_tool_calls(tool_calls)

            # Add tool results to history
            tool_results_str = "\n".join([
                f"Tool '{tool_calls[i].get('tool')}' result:\n"
                f"Success: {r.success}\n"
                f"Output: {r.output}\n"
                f"Error: {r.error or 'None'}"
                for i, r in enumerate(results)
            ])

            self.history.append(Message(
                role="user",
                content=f"Tool execution results:\n{tool_results_str}"
            ))

        # Max iterations reached
        return "Maximum iterations reached. Please review the conversation history."

    def get_state(self) -> Dict:
        """Get the current state for checkpointing."""
        return {
            "name": self.name,
            "role": self.role,
            "history": [m.to_dict() for m in self.history],
            "state": self.state,
            "allowed_tools": self.allowed_tools
        }

    def restore_state(self, state: Dict) -> None:
        """Restore state from a checkpoint."""
        self.history = [
            Message(
                role=m["role"],
                content=m["content"],
                tool_calls=m.get("tool_calls"),
                tool_call_id=m.get("tool_call_id"),
                name=m.get("name")
            )
            for m in state.get("history", [])
        ]
        self.state = state.get("state", {})

    @abstractmethod
    def get_specialty(self) -> str:
        """Return a description of this agent's specialty."""
        pass
