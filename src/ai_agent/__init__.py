"""ai-agent: an LLM agent with a plan / act / observe loop and trajectory logging."""

from ai_agent.agent import Agent, AgentConfig, RunResult
from ai_agent.llm import AnthropicLLM, LLMBackend, ScriptedLLM
from ai_agent.tools import Tool, ToolRegistry, ToolResult
from ai_agent.trajectory import TrajectoryLogger, load_trajectory

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentConfig",
    "AnthropicLLM",
    "LLMBackend",
    "RunResult",
    "ScriptedLLM",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "TrajectoryLogger",
    "load_trajectory",
]
