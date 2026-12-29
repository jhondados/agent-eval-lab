import json
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors, types

from agent_eval.agents import InfrastructureError, create_agent
from agent_eval.agents.llm import GeminiAgent, OllamaAgent
from agent_eval.tasks import TaskInput

TASK = TaskInput(message="Where is O-1004?", customer_email="bruno@example.com", today="2026-03-15")


def ollama(*replies, status=200):
    requests, queue = [], list(replies)

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(status, json=queue.pop(0))

    return OllamaAgent("test", base_url="http://ollama", transport=httpx.MockTransport(handle)), requests


def test_ollama_tool_loop(toolbox):
    call = {"function": {"name": "get_order", "arguments": {"order_id": "O-1004"}}}
    agent, requests = ollama(
        {
            "message": {"role": "assistant", "content": "", "tool_calls": [call]},
            "prompt_eval_count": 10,
            "eval_count": 2,
        },
        {"message": {"role": "assistant", "content": "It has shipped."}, "prompt_eval_count": 20, "eval_count": 3},
    )
    assert agent.run(TASK, toolbox, seed=5) == "It has shipped."
    assert requests[0]["options"] == {"temperature": 0.0, "seed": 5}
    assert "bruno@example.com" in requests[0]["messages"][0]["content"]
    assert len(requests[0]["tools"]) == 8
    assert json.loads(requests[1]["messages"][-1]["content"])["result"]["status"] == "shipped"
    assert (toolbox.input_tokens, toolbox.output_tokens) == (30, 5)


def test_ollama_tool_errors_go_back_to_the_model(toolbox):
    call = {"function": {"name": "get_order", "arguments": {"id": "O-1004"}}}
    agent, requests = ollama({"message": {"tool_calls": [call]}}, {"message": {"content": "Sorry"}})
    assert agent.run(TASK, toolbox, 0) == "Sorry"
    assert "Wrong arguments" in requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize(("body", "status"), [({"error": "model not found"}, 404), ({"unexpected": 1}, 200)])
def test_ollama_service_failure_is_not_an_agent_failure(toolbox, body, status):
    agent, _ = ollama(body, status=status)
    with pytest.raises(InfrastructureError):
        agent.run(TASK, toolbox, 0)


def gemini(*replies):
    requests, queue = [], list(replies)

    def generate(model, contents, config):
        requests.append(SimpleNamespace(contents=list(contents), config=config))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=reply), finish_reason="STOP")],
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=4, candidates_token_count=1),
        )

    return GeminiAgent("test", client=SimpleNamespace(models=SimpleNamespace(generate_content=generate))), requests


def test_gemini_tool_loop(toolbox):
    call = types.FunctionCall(id="c1", name="get_order", args={"order_id": "O-1004"})
    agent, requests = gemini(
        [types.Part(function_call=call)], [types.Part(text="hmm", thought=True), types.Part(text="Shipped.")]
    )
    assert agent.run(TASK, toolbox, 0) == "Shipped."
    response = requests[1].contents[-1].parts[0].function_response
    assert (response.id, response.response["result"]["status"]) == ("c1", "shipped")
    assert requests[0].config.automatic_function_calling.disable is True
    assert (toolbox.input_tokens, toolbox.output_tokens) == (8, 2)


def test_gemini_service_failure(toolbox):
    agent, _ = gemini(errors.ServerError(503, {"error": {"message": "busy"}}))
    with pytest.raises(InfrastructureError):
        agent.run(TASK, toolbox, 0)


def test_agent_names():
    assert create_agent("ollama:qwen3.5:4b").model == "qwen3.5:4b"
    for name in ("unknown", "ollama:", "other:model"):
        with pytest.raises(ValueError, match="Unknown agent"):
            create_agent(name)
