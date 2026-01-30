"""
Multi-Agent March Madness Prediction System

A team of AI agents that work together to:
- Ingest and clean NCAA basketball data
- Engineer features for model training
- Select, train, and evaluate ML models
- Iterate to improve prediction accuracy

Designed to run on local LLMs via Ollama.
"""

from .base import Agent, Tool, ToolRegistry
from .ollama_client import OllamaClient
from .checkpoint import CheckpointManager
from .orchestrator import Orchestrator

__all__ = [
    'Agent',
    'Tool',
    'ToolRegistry',
    'OllamaClient',
    'CheckpointManager',
    'Orchestrator'
]
