"""
Agents module for benchmarking AI agents.

This module provides various agent implementations:
- BaseAgent: Abstract base class for all agents
- FirstAgent: Agent with quality insights tool integration
- ApplicationAgent: Agent with quality insights and application listing tools
- A2AAgent: Agent-to-Agent client for external agent communication
"""

from ai_benchmark.agents.a2aclient import A2AAgent
from ai_benchmark.agents.applicationagent import ApplicationAgent
from ai_benchmark.agents.base import BaseAgent
from ai_benchmark.agents.firstagent import FirstAgent
from ai_benchmark.agents.mcpagent import MCPAgentAtomic
from ai_benchmark.agents.plannerexecutor import PlannerExecutorAgent
from ai_benchmark.agents.supersubagent import SupervisorSubAgent

__all__ = [
    "BaseAgent",
    "FirstAgent",
    "ApplicationAgent",
    "A2AAgent",
    "MCPAgentAtomic",
    "PlannerExecutorAgent",
    "SupervisorSubAgent",
]
