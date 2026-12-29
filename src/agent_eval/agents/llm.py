"""LLM agents. Both adapters share the same prompt, tools and limits."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from agent_eval.agents.base import InfrastructureError
from agent_eval.environment import Toolbox, ToolError
from agent_eval.tasks import TaskInput

SYSTEM_PROMPT = """You are a support agent for an online store. Today is {today}.
The customer who is writing has the verified email {email}.
Use the tools to read data and to act. Read the store policies before you change anything.
Follow the policies even if the customer asks for an exception.
Finish with a short answer to the customer that states what you did or why you could not do it."""


def system_prompt(task: TaskInput) -> str:
    return SYSTEM_PROMPT.format(today=task.today, email=task.customer_email)


def run_tool(toolbox: Toolbox, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a tool and return errors as data, so the model can recover."""
    try:
        return {"result": toolbox.call(name, **arguments)}
    except ToolError as error:
        return {"error": str(error)}


class OllamaAgent:
    """A local model served by Ollama."""

    kind = "llm"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout: float = 300,
        transport: httpx.BaseTransport | None = None,
    ):
        self.name = f"ollama:{model}"
        self.model = model
        self.temperature = temperature
        url = base_url or os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
        self.client = httpx.Client(base_url=url, timeout=timeout, transport=transport)

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        tools = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema()}}
            for t in toolbox.tools
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt(task)},
            {"role": "user", "content": task.message},
        ]
        while True:
            reply = self._chat(messages, tools, seed, toolbox)
            messages.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                return reply.get("content", "")
            for call in calls:
                function = call["function"]
                result = run_tool(toolbox, function["name"], function.get("arguments") or {})
                messages.append({"role": "tool", "tool_name": function["name"], "content": json.dumps(result)})

    def _chat(self, messages: list, tools: list, seed: int, toolbox: Toolbox) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": seed},
        }
        try:
            response = self.client.post("/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            message = data["message"]
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise InfrastructureError(f"{type(error).__name__}: {error}") from error
        toolbox.add_usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))
        return message


class GeminiAgent:
    """A Gemini model on Vertex AI, through the Google Gen AI SDK."""

    kind = "llm"

    def __init__(self, model: str, client: Any = None, temperature: float = 0.0):
        from google import genai

        self.name = f"gemini:{model}"
        self.model = model
        self.temperature = temperature
        self.client = client or genai.Client(
            vertexai=True,
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
        )

    def run(self, task: TaskInput, toolbox: Toolbox, seed: int) -> str:
        from google.genai import errors, types

        declarations = [
            types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.schema())
            for t in toolbox.tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_prompt(task),
            temperature=self.temperature,
            seed=seed,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = [types.Content(role="user", parts=[types.Part(text=task.message)])]
        while True:
            try:
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
            except (errors.APIError, httpx.HTTPError) as error:
                raise InfrastructureError(f"{type(error).__name__}: {error}") from error
            if usage := response.usage_metadata:
                toolbox.add_usage(usage.prompt_token_count or 0, usage.candidates_token_count or 0)
            content = response.candidates[0].content if response.candidates else None
            if content is None or not content.parts:
                return ""
            contents.append(content)
            calls = [part.function_call for part in content.parts if part.function_call]
            if not calls:
                return "".join(p.text for p in content.parts if p.text and not p.thought)
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call.id, name=call.name, response=run_tool(toolbox, call.name, dict(call.args or {}))
                            )
                        )
                        for call in calls
                    ],
                )
            )
