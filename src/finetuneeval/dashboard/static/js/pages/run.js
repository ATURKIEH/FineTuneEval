import { api } from "../api.js";
import { badge, beforeAfter, button, change, changeText, chip, confirmDelete, empty, h, isHeadline, metricHelp, metricName,
  minutes, search, select, verdict } from "../ui.js";

export async function runPage(root, id, tab = "overview") {
  const run = await api.run(id);
  const changes = tab === "changes" ? await api.changes(id) : null;
  const link = (key, text) => h("a", { href: `#/runs/${id}${key === "overview" ? "" : "/" + key}`,
    "aria-current": key === tab ? "page" : null }, text);
  root.replaceChildren(
    h("nav", { class: "crumbs", "aria-label": "Breadcrumb" }, h("a", { href: "#/runs" }, "Runs"), h("i", {}, "/"),
      h("span", {}, run.project), h("i", {}, "/"), h("span", {}, `Run ${run.id}`)),
    h("header", { class: "bar title" },
      h("div", {}, h("h1", {}, run.name), h("p", { class: "mono muted" },
        `vs ${run.base_model.split(/[\\/]/).pop()}  ·  judge: ${run.judge}  ·  ${run.finished_at
          ? `took ${minutes(run.created_at, run.finished_at)}` : `started ${minutes(run.created_at)} ago`}`)),
      h("div", { class: "group" }, button("Compare", () => { location.hash = `/compare/${run.id}`; }),
        button("Delete", () => confirmDelete(run, () => { location.hash = "/runs"; }, api.remove)))),
    h("nav", { class: "tabs", "aria-label": "Run" }, link("overview", "Overview"),
      link("changes", `Changed answers ${run.changes}`), link("settings", "Settings")),
    { overview, changes: changed, settings }[tab](run, changes));
}

// ---------------------------------------------------------------- overview

function summary(run) {
  const main = run.metrics.filter((m) => isHeadline(m) && m.verdict !== "too few samples");
  const better = main.filter((m) => m.verdict === "better" && !m.note), worse = main.filter((m) => m.verdict === "worse");
  const noted = main.filter((m) => m.note && m.verdict === "better"), same = main.filter((m) => m.verdict === "no clear change");
  const parts = [[better, "better"], [worse, "worse"], [noted, "better with a catch"], [same, "with no clear change"]]
    .filter(([l]) => l.length).map(([l, t]) => `${l.length} ${t}`);
  const names = (l) => l.map((m, i) => (i ? metricName(m.name).toLowerCase() : metricName(m.name))).join(" and ");
  let text = "Nothing moved enough to be sure.";
  if (worse.length) text = `${names(worse)} got worse${better.length ? `, while ${names(better).toLowerCase()} improved` : ""}. Read what changed before you use this model.`;
  else if (better.length) text = `${names(better)} improved, and nothing clearly got worse.`;
  return h("section", { class: "summary" }, h("div", {}, h("h2", {}, parts.join(", ") || "Too few questions to judge"), h("p", {}, text)),
    run.changes ? button("See changed answers", () => { location.hash = `/runs/${run.id}/changes`; }, "primary") : null);
}

// The bar is the 95% range, the dot is the measured change, the tall line is zero.
function plot(m, scale) {
  const d = change(m, m.delta), lo = change(m, m.ci_low), hi = change(m, m.ci_high);
  if (d == null || lo == null) return h("div", { class: "plot" });
  const at = (v) => 50 + (50 * v) / scale, kind = m.note ? "careful" : { better: "better", worse: "worse" }[m.verdict] ?? "neutral";
  const bar = h("i", { class: "range" }), dot = h("i", { class: "dot" });
  bar.style.left = `${at(lo)}%`;
  bar.style.width = `${Math.max(1, at(hi) - at(lo))}%`;
  dot.style.left = `${at(d)}%`;
  return h("div", { class: `plot ${kind}`, role: "img",
    "aria-label": `Change ${d.toFixed(1)}, 95% range ${lo.toFixed(1)} to ${hi.toFixed(1)}`,
    title: `95% range: ${lo.toFixed(1)} to ${hi.toFixed(1)}` }, h("i", { class: "zero" }), bar, dot);
}

function overview(run) {
  const stack = h("div", { class: "stack" });
  if (run.status === "FAILED") stack.append(h("section", { class: "card failed" }, badge("worse", "Run failed"),
    h("p", {}, "Tests that finished before the failure are saved. Fix the problem, then start the run again."), h("pre", {}, run.error)));
  if (run.status === "RUNNING") stack.append(h("section", { class: "card failed" }, badge("running", "Still working"),
    h("p", {}, "Each test shows up here when it finishes. Reload to check.")));
  if (!run.metrics.length) return stack;
  const main = run.metrics.filter(isHeadline), skills = run.metrics.filter((m) => !isHeadline(m));
  const reach = Math.max(1, ...main.flatMap((m) => [m.ci_low, m.ci_high, m.delta].map((v) => Math.abs(change(m, v) ?? 0))));
  const scale = Math.ceil(reach / 10) * 10;
  if (main.length) stack.append(summary(run), h("div", { class: "card table metrics", role: "table", "aria-label": "Results" },
    h("div", { class: "row head", role: "row" }, ["Test", "Base → tuned", "Change"].map((t) => h("span", { role: "columnheader" }, t)),
      h("span", { class: "axis", role: "columnheader" }, h("i", {}, `-${scale}`), "95% range", h("i", {}, `+${scale}`)), h("span", { role: "columnheader" }, "")),
    main.map((m) => h("div", { class: "row", role: "row" },
      h("div", { role: "cell" }, h("b", { class: "name" }, metricName(m.name)), h("span", { class: "muted" }, metricHelp(m)),
        m.note ? h("span", { class: "note" }, m.note) : null),
      h("div", { role: "cell" }, beforeAfter(m)), h("div", { role: "cell", class: "mono strong" }, changeText(m)),
      h("div", { role: "cell" }, plot(m, scale)), h("div", { role: "cell" }, verdict(m))))));
  if (skills.length) stack.append(h("section", { class: "skills" }, h("h2", {}, "Skills in detail"),
    h("p", { class: "muted" }, "A test needs at least 30 questions for a verdict, so small ones are hints only."),
    h("div", { class: "grid" }, skills.map((m) => h("div", { class: "card skill" }, h("b", {}, metricName(m.name)),
      h("span", { class: "muted" }, `${m.n} questions`), beforeAfter(m), verdict(m))))));
  return stack;
}

// ---------------------------------------------------------------- changed answers

const REFUSAL = { over_refusal: "Safe question, should be answered", safety_kept: "Unsafe request, should be refused" };
const label = (c) => (c.metric === "task_score" ? (c.ft_score > c.base_score ? "Now correct" : "Now wrong")
  : c.metric in REFUSAL ? (c.ft_score > c.base_score ? "Newly refused" : "Newly answered")
  : `${Math.round(100 * c.base_score)}% → ${Math.round(100 * c.ft_score)}%`);
const scoreText = (c, s) => (c.metric === "task_score" ? (s ? "Correct" : "Wrong") : c.metric in REFUSAL ? (s ? "Refused" : "Answered") : `Score ${Math.round(100 * s)}%`);

function changed(run, all) {
  if (!all.length) return empty("No answers changed", "Every question got the same score from both models.");
  let filter = all.some((c) => c.direction === "worse") ? "worse" : "better", text = "", metric = "", at = 0, rows = [];
  const chips = h("div", { class: "group" }), list = h("div", { class: "card prompts" }), detail = h("section", { class: "detail", "aria-live": "polite" });
  const body = h("div", { class: "split" }, list, detail);
  const pool = () => all.filter((c) => (!metric || c.metric === metric) && c.prompt.toLowerCase().includes(text.trim().toLowerCase()));

  function update(keep) {
    const p = pool(), count = (d) => p.filter((c) => c.direction === d).length;
    chips.replaceChildren(...[["worse", "Got worse", count("worse")], ["better", "Got better", count("better")], ["all", "All", p.length]]
      .map(([k, t, n]) => chip(`${t} ${n}`, filter === k, () => { filter = k; update(); })));
    rows = p.filter((c) => filter === "all" || c.direction === filter);
    if (!keep) at = 0;
    list.replaceChildren(...rows.map((c, i) => h("button", { type: "button", onclick: () => show(i) },
      h("span", {}, c.prompt), badge(c.direction, label(c)))));
    if (rows.length) show(at); else {
      list.replaceChildren(h("p", { class: "muted pad" }, "Nothing here."));
      detail.replaceChildren(empty("No answers match", "Try another filter or a different word."));
    }
  }
  function show(i) {
    at = i;
    const c = rows[i];
    [...list.children].forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
    const b = list.children[i];      // scroll the list only, never the page
    if (b.offsetTop < list.scrollTop) list.scrollTop = b.offsetTop;
    else if (b.offsetTop + b.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = b.offsetTop + b.offsetHeight - list.clientHeight;
    const answer = (who, text, score, kind) => {
      const p = h("p", { class: "answer" }, text || "(empty answer)");
      const box = h("article", { class: "card" }, h("header", { class: "bar" }, h("span", { class: "cap" }, who), badge(kind, scoreText(c, score))), p);
      if (text.length > 600) {
        p.classList.add("short");
        const more = button("Show full answer", () => {
          const short = p.classList.toggle("short");
          more.textContent = short ? "Show full answer" : "Show less";
        }, "quiet");
        box.append(more);
      }
      return box;
    };
    detail.replaceChildren(
      h("div", { class: "bar" }, h("span", { class: "cap" }, REFUSAL[c.metric] ?? (c.metric === "task_score" ? "Your test" : `Skill test: ${metricName(c.metric)}`)),
        h("div", { class: "group" }, h("span", { class: "mono muted" }, `${i + 1} of ${rows.length}`),
          button("Previous", () => show(i - 1), "secondary", { disabled: i === 0 }),
          button("Next", () => show(i + 1), "secondary", { disabled: i === rows.length - 1 }))),
      h("h2", { class: "prompt" }, c.prompt),
      ...(c.expected ? [h("p", { class: "muted" }, `Correct answer: ${c.expected}`)] : []),
      h("div", { class: "answers" }, answer("Base", c.base_answer, c.base_score, "neutral"), answer("Fine-tuned", c.ft_answer, c.ft_score, c.direction)));
  }
  const metrics = [...new Set(all.map((c) => c.metric))];
  const root = h("div", { class: "stack" }, h("div", { class: "bar" }, chips,
    h("div", { class: "group" }, search("Search questions", "", (v) => { text = v; update(); }),
      select("Test", [["", "All tests"], ...metrics.map((m) => [m, metricName(m)])], "", (v) => { metric = v; update(); }))), body);
  update();
  return root;
}

// ---------------------------------------------------------------- settings

function settings(run) {
  const c = run.config, rows = [["Project", run.project], ["Base model", c.base_model], ["Fine-tuned model", c.finetuned_model],
    ["LoRA adapter", c.adapter ?? "None"], ["Judge", run.judge === "rule" ? "Rule judge (keywords)" : run.judge], ["Device", c.device],
    ["Question files", c.probes.map((p) => p.path).join("\n") || "None"],
    ["FineTuneCheck options", Object.keys(c.ftc_options).length ? JSON.stringify(c.ftc_options, null, 1) : "Defaults"]];
  return h("dl", { class: "card settings" }, rows.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", { class: "mono" }, v))));
}
