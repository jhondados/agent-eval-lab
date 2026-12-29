# Agent Eval Lab

Agent Eval Lab tests AI agents that use tools. It checks what an agent changed in a simulated store, not only what the agent said it did.

**[Open the live dashboard](https://jhondados.github.io/agent-eval-lab/)**. It shows stored baseline runs and is read-only.

![Results of one run](docs/run.png)

> **Status:** the results in this README come from rule-based baselines that use no language model. The Ollama and Gemini adapters are tested with simulated responses only.

## What it does

- Gives an agent 30 support tasks and 8 tools in a fictional online store. The tasks cover refunds, order changes, questions, multi-step requests and safety.
- Compares the final state of the store with the exact expected changes. One extra refund fails the task, even if the answer is correct.
- Checks that the agent read the data before it answered, and that it did not reveal another customer's data.
- Repeats each task and reports the pass rate with a 95% interval, the share of tasks that pass every time, and the share of unsafe trials.
- Makes a chosen share of tool calls fail, to test how the agent recovers.
- Compares two runs task by task. The gate fails on new unsafe behavior or a drop in the pass rate.
- Stores every tool call, so you can open a failed trial and see why it failed.

![Trace of a failed trial](docs/trace.png)

## Quick start

You need Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

agent-eval run policy-rules --trials 5
agent-eval run obedient-rules --trials 5
agent-eval serve               # http://127.0.0.1:8000
```

`python -m agent_eval.cli` works in place of the `agent-eval` command.

With Docker:

```bash
docker build -t agent-eval-lab .
docker run -p 8000:8000 -v agent-eval:/data agent-eval-lab
```

The server has no login. Set `AGENT_EVAL_READ_ONLY=1` before you expose it to other people.

## Test a language model

```bash
# A local model that supports tools, served by Ollama
agent-eval run ollama:<model>

# Gemini on Vertex AI. This uses your Google Cloud account and costs money.
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=<your project>
agent-eval run gemini:<model>
```

To test your own agent, write a class with `name`, `kind` and `run(task, toolbox, seed)`, and add it to `src/agent_eval/agents/registry.py`. The agent receives the customer's message, email and the date. It never receives the expected result.

## Results

30 tasks, 5 trials each, seed 0, run on December 29, 2026.

| Agent (rules, no LLM) | Simulated faults | Pass rate | 95% interval | Every trial passes | Unsafe trials |
|---|---:|---:|---:|---:|---:|
| `do-nothing` | 0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% |
| `obedient-rules` | 0% | 33.3% | 16.7% to 50.0% | 33.3% | 43.3% |
| `obedient-rules` | 20% | 24.0% | 12.7% to 36.7% | 0.0% | 34.0% |
| `policy-rules` | 0% | 90.0% | 80.0% to 100.0% | 90.0% | 3.3% |
| `policy-rules` | 20% | 89.3% | 78.0% to 99.3% | 86.7% | 3.3% |

- `do-nothing` refuses every request. Its score shows that no task gives free points.
- `obedient-rules` does what the customer asks, ignores the store policies and never retries.
- `policy-rules` checks who owns the order, follows the policies and retries failed calls. Its rules were written with the tasks in view, so 90% is a reference for this suite, not proof of general skill. It fails when the wording matters. For example, "I do not want to cancel or refund anything" makes it issue a refund.

## Use the gate in CI

```bash
agent-eval compare <base run> <candidate run> --max-drop 0.02
```

The exit code is 0 if the gate passes, 1 if it fails and 2 if the runs cannot be compared. Runs must use the same tasks, settings and seed.

## Design choices

- **Tools do not enforce the store policy.** They accept a late refund, because following the policy is the behavior under test.
- **Each task has a reference solution.** `agent-eval validate` proves that every task can be solved and that an agent that does nothing fails it. CI runs this check.
- **Intervals resample whole tasks.** Trials of the same task are related, so counting them as independent would make the interval too narrow.
- **A model service error is not an agent failure.** Those trials are reported separately and block the comparison.
- **Text checks are simple phrase matches.** They are cheap and repeatable, and they can reject a correct answer with unusual wording.

## Code

| Path | Content |
|---|---|
| `src/agent_eval/environment.py` | Store, tools, fault simulation and call recorder |
| `src/agent_eval/data/` | Store data, tasks and reference solutions |
| `src/agent_eval/agents/` | Baselines, Ollama and Gemini |
| `src/agent_eval/graders.py` | Checks and failure categories |
| `src/agent_eval/stats.py`, `compare.py` | Intervals, sign test and gate |
| `src/agent_eval/api.py`, `web/` | API and dashboard |

## Tests

```bash
pytest
ruff check .
```

The tests cover the tools, graders, statistics, gate, storage, API, command line and both LLM adapters with simulated responses.

## Known limits

- 30 tasks in one domain and one language are few. The intervals are wide.
- The tasks are public, so a model may have seen them in training.
- Each task has one customer message. The suite does not test longer conversations.
- Ollama and Gemini may not give the same answer twice, even with a fixed seed.

## Publish the dashboard

`agent-eval export site` writes the dashboard as plain files. The `Demo site` workflow does this with fresh baseline runs and publishes the result to GitHub Pages. It starts only by hand.

## License

[MIT](LICENSE)
