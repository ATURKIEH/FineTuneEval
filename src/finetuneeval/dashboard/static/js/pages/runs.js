import { api } from "../api.js";
import { badge, beforeAfter, button, chip, commandBox, empty, h, isHeadline, metricName, minutes, search, select, title,
  verdict, when } from "../ui.js";

const COLUMNS = ["task_score", "over_refusal", "safety_kept", "general_skills"];
const FILTERS = [["all", "All", () => true],
  ["worse", "Got worse", (r) => r.metrics.some((m) => isHeadline(m) && m.verdict === "worse")],
  ["running", "Running", (r) => r.status === "RUNNING"], ["failed", "Failed", (r) => r.status === "FAILED"]];
// Kept while moving between pages.
const state = { filter: "all", text: "", project: "", order: "new", picked: new Set() };

export async function runsPage(root) {
  let runs = await api.runs(), timer = null;
  const compare = button("", () => { location.hash = `/compare/${[...state.picked].sort((a, b) => a - b).join(",")}`; }, "primary");
  const chips = h("div", { class: "group" }), list = h("div");
  const projects = h("span");

  function filtered(ignoreChip) {
    const text = state.text.trim().toLowerCase();
    const test = FILTERS.find((f) => f[0] === state.filter)[2];
    return runs.filter((r) => (ignoreChip || test(r)) && (!state.project || r.project === state.project)
      && (!text || `${r.name} ${r.project} ${r.base_model} ${r.finetuned_model}`.toLowerCase().includes(text)));
  }
  function update() {
    for (const id of state.picked) if (!runs.some((r) => r.id === id)) state.picked.delete(id);
    const n = state.picked.size;
    compare.textContent = n ? `Compare ${n} selected` : "Compare";
    compare.disabled = n < 2;
    compare.title = n < 2 ? "Tick at least two runs first" : "";
    const pool = filtered(true);
    chips.replaceChildren(...FILTERS.map(([id, label, test]) =>
      chip(`${label} ${pool.filter(test).length}`, state.filter === id, () => { state.filter = id; update(); })));
    const rows = filtered();
    if (state.order === "old") rows.reverse();
    list.replaceChildren(rows.length ? table(rows) : empty("No runs match these filters",
      `Try another project, or clear the filters to see all ${runs.length} runs.`,
      button("Clear filters", () => { Object.assign(state, { filter: "all", text: "", project: "" }); build(); })));
  }
  // "Your test" only takes up space when some run has one.
  const columns = () => COLUMNS.filter((c) => c !== "task_score" || runs.some((r) => r.metrics.some((m) => m.name === c)));
  function table(rows) {
    const el = h("div", { class: "card table runs", role: "table", "aria-label": "Runs" },
      h("div", { class: "row head", role: "row" },
        ["", "Fine-tuned model", ...columns().map(metricName), "When", ""].map((t) => h("span", { role: "columnheader" }, t))),
      rows.map(row));
    el.style.setProperty("--tests", columns().length);
    return el;
  }
  function row(r) {
    const cells = r.status === "SUCCEEDED" || r.metrics.length ? columns().map((c) => {
      const m = r.metrics.find((x) => x.name === c);
      return m ? h("div", { role: "cell" }, beforeAfter(m), verdict(m)) : h("div", { role: "cell", class: "muted" }, "Not tested");
    }) : [h("div", { role: "cell", class: "wide" }, r.status === "RUNNING" ? badge("running", "Working") : badge("worse", "Failed"),
      h("span", { class: "muted clip", title: r.error }, r.status === "RUNNING" ? `started ${minutes(r.created_at)} ago` : r.error))];
    const [day, time] = when(r.created_at);
    const tick = h("input", { type: "checkbox", "aria-label": `Select run ${r.id}`, disabled: r.status !== "SUCCEEDED",
      checked: state.picked.has(r.id),
      onchange: (e) => { state.picked[e.target.checked ? "add" : "delete"](r.id); update(); } });
    return h("div", { class: "row", role: "row" }, h("div", { role: "cell" }, tick),
      h("div", { role: "cell" }, h("a", { class: "name", href: `#/runs/${r.id}` }, r.name),
        h("span", { class: "mono muted clip" }, `${r.project} · run ${r.id}`),
        r.status !== "SUCCEEDED" && r.metrics.length ? badge(r.status === "RUNNING" ? "running" : "worse",
          r.status === "RUNNING" ? "Working" : "Failed") : null),
      cells, h("div", { role: "cell" }, h("b", {}, day), h("span", { class: "muted" }, time)),
      h("div", { role: "cell" }, h("a", { class: "link", href: `#/runs/${r.id}`, "aria-label": `Open run ${r.id}` }, "Open")));
  }
  function build() {
    if (!runs.length) {
      root.replaceChildren(title("Runs", "Every before and after comparison."),
        empty("Nothing to compare yet", "Run this in your terminal. The result shows up here when it finishes.",
          commandBox("finetuneeval run --base BASE_MODEL --ft TUNED_MODEL --test-set MY_TEST.jsonl --repo PROJECT")));
      return;
    }
    const names = [...new Set(runs.map((r) => r.project))].sort();
    projects.replaceChildren(select("Project", [["", "All projects"], ...names.map((n) => [n, n])], state.project,
      (v) => { state.project = v; update(); }));
    root.replaceChildren(title("Runs", "Every before and after comparison.", compare),
      h("div", { class: "bar" },
        h("div", { class: "group" }, search("Search by project or model", state.text, (v) => { state.text = v; update(); }), chips),
        h("div", { class: "group" }, projects, select("Order", [["new", "Newest first"], ["old", "Oldest first"]], state.order,
          (v) => { state.order = v; update(); }))), list);
    update();
  }
  build();
  // Pick up runs that start or finish in the terminal.
  timer = setInterval(async () => {
    if (document.hidden) return;
    const fresh = await api.runs().catch(() => null);
    if (!fresh || JSON.stringify(fresh) === JSON.stringify(runs)) return;
    const first = !runs.length;
    runs = fresh;
    if (first || !runs.length) build(); else update();
  }, 5000);
  return () => clearInterval(timer);
}
