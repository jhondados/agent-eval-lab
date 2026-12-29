"""Create agents by name."""

from __future__ import annotations

from agent_eval.agents.base import Agent
from agent_eval.agents.baselines import DoNothing, Obedient, PolicyRules

AGENTS = {agent.name: agent for agent in (DoNothing, Obedient, PolicyRules)}


def create_agent(name: str) -> Agent:
    """Accepts a baseline name, "ollama:<model>" or "gemini:<model>"."""
    if name in AGENTS:
        return AGENTS[name]()
    provider, _, model = name.partition(":")
    if model and provider == "ollama":
        from agent_eval.agents.llm import OllamaAgent

        return OllamaAgent(model)
    if model and provider == "gemini":
        from agent_eval.agents.llm import GeminiAgent

        return GeminiAgent(model)
    raise ValueError(f"Unknown agent: {name}. Use one of {sorted(AGENTS)}, ollama:<model> or gemini:<model>.")
