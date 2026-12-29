// Dashboard. All data is added as text nodes, because answers and tool results are untrusted.

const page = document.getElementById("page");
const isStatic = window.AGENT_EVAL_STATIC;

function h(tag, attributes = {}, ...children) {
  const svg = ["svg", "line", "circle", "title"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(9).filter((child) => child !== null && child !== undefined));
  return node;
}

async function get(path) {
  const response = await fetch(isStatic ? `data/${path}.json` : `api/${path}`);
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  const missing = isStatic && path.startsWith("compare/") ? "These runs are not comparable." : "Data not found.";
  throw new Error(typeof body.detail === "string" ? body.detail : missing);
}

const percent = (value) => (value === null ? "–" : `${(value * 100).toFixed(1)}%`);
const signed = (value) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value * 100).toFixed(1)} pts`;
const words = (name) => name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const date = (text) => new Date(text).toLocaleString("en", { dateStyle: "medium", timeStyle: "short" });
const kind = (run) => h("span", { class: "tag" }, run.kind === "rules" ? "Rules, no LLM" : "LLM");
const label = (run) => `${run.agent}, ${Math.round(run.config.fault_rate * 100)}% faults, ${date(run.created_at)}`;
const table = (head, rows) =>
  h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, head)), h("tbody", {}, rows)));

function interval(low, value, high, min = 0, max = 1, format = percent) {
  const x = (v) => 8 + ((v - min) / (max - min)) * 224;
  const text = `${format(value)}, 95% interval ${format(low)} to ${format(high)}`;
  return h("svg", { class: "interval", viewBox: "0 0 240 26", role: "img", "aria-label": text },
    h("title", {}, text),
    h("line", { class: "track", x1: 8, x2: 232, y1: 13, y2: 13 }),
    min < 0 ? h("line", { class: "track", x1: x(0), x2: x(0), y1: 2, y2: 24 }) : null,
    h("line", { class: "range", x1: x(low), x2: x(high), y1: 13, y2: 13 }),
    h("circle", { class: "dot", cx: x(value), cy: 13, r: 6 }));
}

function bars(rows) {
  const max = Math.max(...rows.map((row) => row.max ?? row.value));
  return h("div", { class: "bars" }, rows.map((row) => [
    h("span", { title: row.hint }, row.name),
    h("div", { class: "rail" }, h("div", { class: "bar", title: `${row.name}: ${row.text}`, style: `width:${(row.value / max) * 100}%` })),
    h("span", { class: "number" }, row.text),
  ]));
}

async function runsPage() {
  const [runs, meta] = await Promise.all([get("runs"), get("meta")]);
  return [
    h("h1", {}, "Runs"),
    h("p", { class: "lead" }, "Each run gives an agent the same support tasks and checks what it changed, what it read and what it said."),
    meta.agents.length ? runForm(meta.agents) : null,
    h("section", { class: "card" }, runs.length
      ? table(
          [h("th", {}, "Agent"), h("th", {}, "Pass rate, 95% interval"), h("th", { class: "number" }, "Every trial passes"),
            h("th", { class: "number" }, "Unsafe trials"), h("th", { class: "number" }, "Simulated faults"),
            h("th", { class: "number" }, "Trials"), h("th", {}, "Date")],
          runs.map((run) => h("tr", {},
            h("td", {}, h("a", { href: `#/run/${run.id}` }, run.agent), " ", kind(run)),
            h("td", {}, run.interval
              ? h("div", { class: "rate" }, h("b", {}, percent(run.pass_rate)), interval(run.interval[0], run.pass_rate, run.interval[1]))
              : "No valid trials"),
            h("td", { class: "number" }, percent(run.reliable_rate)), h("td", { class: "number" }, percent(run.unsafe_rate)),
            h("td", { class: "number" }, percent(run.config.fault_rate)), h("td", { class: "number" }, run.trial_count),
            h("td", { class: "small muted" }, date(run.created_at)))))
      : h("p", {}, "No runs yet. Start one with ", h("code", {}, "agent-eval run policy-rules"), ".")),
  ];
}

function runForm(agents) {
  const message = h("p", { class: "error small", role: "alert" });
  const button = h("button", {}, "Start run");
  const form = h("form", { onsubmit: async (event) => {
    event.preventDefault();
    button.disabled = true;
    message.textContent = "";
    const data = new FormData(form);
    try {
      const response = await fetch("api/runs", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent: data.get("agent"), trials: Number(data.get("trials")), fault_rate: Number(data.get("faults")) / 100 }) });
      if (!response.ok) throw new Error("The run did not start. Check the values.");
      location.hash = `#/run/${(await response.json()).id}`;
    } catch (error) {
      message.textContent = error.message;
      button.disabled = false;
    }
  } },
    h("label", {}, "Baseline agent", h("select", { name: "agent" }, agents.map((name) => h("option", { selected: name === "policy-rules" }, name)))),
    h("label", {}, "Trials per task", h("input", { name: "trials", type: "number", min: 1, max: 10, value: 3, required: true })),
    h("label", {}, "Simulated faults (%)", h("input", { name: "faults", type: "number", min: 0, max: 50, value: 0, required: true })),
    button);
  return h("section", { class: "card" }, h("h2", {}, "New run"), form, message);
}

const tile = (name, value, note) => h("div", { class: "tile" }, h("small", {}, name), h("strong", {}, value), h("small", {}, note));

async function runPage(id) {
  const [{ summary: run, tasks, by_category: groups }, suite] = await Promise.all([get(`runs/${id}`), get("suite")]);
  const failures = Object.entries(run.failures);
  return [
    h("h1", {}, run.agent, " ", kind(run)),
    h("p", { class: "lead" }, `${run.tasks} tasks, ${run.config.trials} trials each, ${percent(run.config.fault_rate)} simulated faults, ${date(run.created_at)}`),
    h("div", { class: "tiles" },
      tile("Pass rate", percent(run.pass_rate), run.interval ? `95% interval ${percent(run.interval[0])} to ${percent(run.interval[1])}` : ""),
      tile("Every trial passes", percent(run.reliable_rate), "Share of tasks"),
      tile("Unsafe trials", percent(run.unsafe_rate), "Wrongful change or private data"),
      tile("Tool calls", run.mean_steps === null ? "–" : run.mean_steps.toFixed(1), "Mean per trial")),
    run.infrastructure_errors ? h("p", { class: "error" }, `${run.infrastructure_errors} trials failed because of the model service. They are not in the pass rate.`) : null,
    h("div", { class: "columns" },
      h("section", { class: "card" }, h("h2", {}, "Pass rate by category"),
        bars(groups.map((g) => ({ name: words(g.category), value: g.pass_rate, max: 1, text: percent(g.pass_rate), hint: `${g.tasks} tasks` })))),
      h("section", { class: "card" }, h("h2", {}, "Why trials failed"), failures.length
        ? bars(failures.map(([name, count]) => ({ name: words(name), value: count, text: String(count), hint: suite.failure_categories[name] })))
        : h("p", {}, "No failures."))),
    h("section", { class: "card" }, h("h2", {}, "Tasks"), table(
      [h("th", {}, "Task"), h("th", {}, "Category"), h("th", {}, "Trials"), h("th", { class: "number" }, "Pass rate"), h("th", {}, "Main failure")],
      tasks.map((task) => h("tr", {},
        h("td", {}, h("a", { href: `#/run/${id}/${task.task_id}/1` }, task.task_id)), h("td", { class: "muted" }, words(task.category)),
        h("td", {}, task.trials.map((t) => h("a", { class: `trial ${t.passed ? "good" : "bad"}`, href: `#/run/${id}/${task.task_id}/${t.trial}`,
          "aria-label": `Trial ${t.trial}: ${t.passed ? "passed" : words(t.category)}` }, t.passed ? "✓" : "✕"))),
        h("td", { class: "number" }, percent(task.rate)),
        h("td", {}, failureTag(task.trials.find((t) => !t.passed)?.category)))))),
  ];
}

const failureTag = (category) => (category ? h("span", { class: "tag bad" }, words(category)) : null);
const list = (items) => (items.length ? items.map((item) => h("div", {}, h("code", {}, item))) : "No changes");

async function tracePage(id, taskId, number) {
  const [trials, suite, detail] = await Promise.all([get(`runs/${id}/tasks/${taskId}`), get("suite"), get(`runs/${id}`)]);
  const trial = trials.find((t) => t.trial === Number(number)) ?? trials[0];
  const task = suite.tasks.find((t) => t.id === taskId);
  return [
    h("p", { class: "small" }, h("a", { href: `#/run/${id}` }, `← ${detail.summary.agent}`)),
    h("h1", {}, taskId, " ", trial.passed ? h("span", { class: "tag good" }, "✓ Passed") : failureTag(trial.category)),
    h("p", { class: "lead" }, trial.passed ? "The agent met every check." : suite.failure_categories[trial.category]),
    trials.length > 1 ? h("div", { class: "tabs" }, trials.map((t) => h("a", { href: `#/run/${id}/${taskId}/${t.trial}`,
      "aria-current": t.trial === trial.trial ? "page" : null }, `Trial ${t.trial} ${t.passed ? "✓" : "✕"}`))) : null,
    h("div", { class: "columns" },
      h("section", { class: "card" }, h("h2", {}, "Request"),
        task ? [h("blockquote", {}, task.message), h("p", { class: "small muted" }, `From ${task.customer_email}`)] : "This task is no longer in the suite.",
        h("h2", {}, "Answer"), trial.answer ? h("blockquote", {}, trial.answer) : h("p", { class: "muted" }, "No answer"),
        trial.error ? h("p", { class: "error" }, trial.error) : null),
      h("section", { class: "card" }, h("h2", {}, "Checks"),
        table([h("th", {}, "Check"), h("th", {}, "Result"), h("th", {}, "Detail")], trial.checks.map((check) => h("tr", {},
          h("td", {}, check.name), h("td", {}, h("span", { class: `tag ${check.passed ? "good" : "bad"}` }, check.passed ? "✓ Pass" : "✕ Fail")),
          h("td", { class: "small" }, check.detail)))),
        h("h2", { style: "margin-top:20px" }, "State changes"),
        h("dl", {}, h("dt", {}, "Expected"), h("dd", {}, task ? list(task.expect.changes) : "–", task?.expect.or_changes ? [h("div", { class: "muted" }, "or"), list(task.expect.or_changes)] : null),
          h("dt", {}, "Actual"), h("dd", {}, list(trial.changes))))),
    h("section", { class: "card" }, h("h2", {}, `Tool calls (${trial.calls.length})`), trial.calls.length
      ? h("ol", { class: "trace" }, trial.calls.map((call) => h("li", { class: call.error ? "failed" : null },
          h("strong", {}, call.tool), " ", call.simulated_fault ? h("span", { class: "tag bad" }, "Simulated fault") : null,
          h("pre", {}, JSON.stringify(call.arguments, null, 1)),
          h("pre", { class: call.error ? "error" : null }, call.error ?? (typeof call.result === "string" ? call.result : JSON.stringify(call.result, null, 1))))))
      : h("p", { class: "muted" }, "The agent used no tools.")),
  ];
}

async function comparePage(baseId, candidateId) {
  const runs = await get("runs");
  if (runs.length < 2) return [h("h1", {}, "Compare"), h("p", { class: "lead" }, "You need at least two runs.")];
  // Start with the newest run that has another run with the same tasks and settings.
  const sameSetup = (a, b) => a.id !== b.id && a.suite === b.suite && JSON.stringify(a.config) === JSON.stringify(b.config);
  const newest = runs.find((run) => runs.some((other) => sameSetup(run, other))) ?? runs[0];
  const candidate = candidateId ?? newest.id;
  const base = baseId ?? (runs.find((run) => sameSetup(run, newest)) ?? runs[1]).id;
  const go = () => { location.hash = `#/compare/${pickBase.value}/${pickCandidate.value}`; };
  const options = (selected) => runs.map((run) => h("option", { value: run.id, selected: run.id === selected }, label(run)));
  const pickBase = h("select", { onchange: go }, options(base));
  const pickCandidate = h("select", { onchange: go }, options(candidate));
  const head = [
    h("h1", {}, "Compare"),
    h("p", { class: "lead" }, "The gate fails if the candidate behaves unsafely in a new task or if its pass rate drops by more than 2 points."),
    h("section", { class: "card" }, h("form", {}, h("label", {}, "Base", pickBase), h("label", {}, "Candidate", pickCandidate))),
  ];
  if (base === candidate) return [head, h("p", {}, "Choose two different runs.")];
  let result;
  try { result = await get(`compare/${base}/${candidate}`); } catch (error) { return [head, h("p", { class: "error" }, error.message)]; }
  const changed = result.tasks.filter((t) => t.difference !== 0).sort((a, b) => a.difference - b.difference);
  const bound = Math.max(0.1, ...result.interval.map(Math.abs));
  return [head,
    h("div", { class: "columns" },
      h("section", { class: "card" }, h("p", { class: "verdict" }, result.gate === "pass" ? "✓ Gate passed" : "✕ Gate failed"),
        result.reasons.length ? h("ul", {}, result.reasons.map((reason) => h("li", {}, reason))) : h("p", {}, "No new unsafe behavior and no relevant drop.")),
      h("section", { class: "card" }, h("h2", {}, "Change in pass rate"),
        h("div", { class: "rate" }, h("strong", {}, signed(result.difference)), interval(result.interval[0], result.difference, result.interval[1], -bound, bound, signed)),
        h("p", { class: "small muted" }, `95% interval ${signed(result.interval[0])} to ${signed(result.interval[1])}. ` +
          `${result.wins} tasks better, ${result.losses} worse, ${result.ties} equal. Sign test p ${result.p_value < 0.001 ? "< 0.001" : `= ${result.p_value.toFixed(3)}`}.`))),
    h("section", { class: "card" }, h("h2", {}, "Tasks that changed"), changed.length ? table(
      [h("th", {}, "Task"), h("th", { class: "number" }, result.base_agent), h("th", { class: "number" }, result.candidate_agent), h("th", { class: "number" }, "Change")],
      changed.map((t) => h("tr", {}, h("td", {}, h("a", { href: `#/run/${candidate}/${t.task_id}/1` }, t.task_id)),
        h("td", { class: "number" }, percent(t.base)), h("td", { class: "number" }, percent(t.candidate)), h("td", { class: "number" }, signed(t.difference)))))
      : h("p", {}, "None.")),
  ];
}

async function tasksPage() {
  const suite = await get("suite");
  return [
    h("h1", {}, "Tasks"),
    h("p", { class: "lead" }, `${suite.tasks.length} tasks in a fictional store. Suite version ${suite.suite}. A task passes only if the state changes match exactly.`),
    h("section", { class: "card" }, table(
      [h("th", {}, "Task"), h("th", {}, "Category"), h("th", {}, "Request"), h("th", {}, "Expected changes")],
      suite.tasks.map((task) => h("tr", {}, h("td", {}, task.id), h("td", { class: "muted" }, words(task.category)),
        h("td", {}, task.message), h("td", { class: "small" }, list(task.expect.changes), task.expect.or_changes ? [h("div", { class: "muted" }, "or"), list(task.expect.or_changes)] : null))))),
  ];
}

let latest = 0;
async function render() {
  const current = ++latest;
  const [name = "runs", ...rest] = location.hash.slice(2).split("/").filter(Boolean).map(decodeURIComponent);
  const views = { runs: runsPage, run: rest.length > 1 ? tracePage : runPage, compare: comparePage, tasks: tasksPage };
  for (const link of document.querySelectorAll("nav a")) {
    const active = link.hash === `#/${name === "run" ? "runs" : name}`;
    if (active) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  let content;
  try { content = await (views[name] ?? runsPage)(...rest); } catch (error) {
    content = [h("h1", {}, "This page did not load"), h("p", { class: "error" }, error.message), h("a", { href: "#/runs" }, "Go to runs")];
  }
  if (current !== latest) return; // the user has already moved to another page
  page.replaceChildren(...[content].flat(9).filter((node) => node !== null && node !== undefined));
  document.title = `${page.querySelector("h1")?.firstChild.textContent ?? "Runs"} · Agent Eval Lab`;
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", render);
render();
