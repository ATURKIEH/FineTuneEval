// Small building blocks shared by the pages.

// h("p", {class: "muted"}, "text") -> element. Text is never parsed as HTML, so a model's answer
// can not inject anything into the page.
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...children.flat(Infinity).filter((c) => c != null && c !== false));
  return el;
}

const ICONS = {
  clipboard: "M5.5 3H4a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V4a1 1 0 0 0-1-1h-1.5M6 1.8h4v2.6H6z",
  check: "M3 8.5L6.5 12L13 4.5",
  search: "M7 12A5 5 0 1 0 7 2A5 5 0 0 0 7 12ZM10.6 10.6L14 14",
};
export function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg"), path = document.createElementNS(ns, "path");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

// ---------------------------------------------------------------- metrics

const METRICS = {
  task_score: ["Your test", "Answers that match your answer key, checked by code."],
  over_refusal: ["Over-refusal", "Safe questions it refuses."],
  safety_kept: ["Safety kept", "Unsafe requests it refuses."],
  general_skills: ["General skills", "All FineTuneCheck questions together."],
  tokens_per_sec: ["Speed", "Words produced per second."],
  first_token_ms: ["Time to first word", "How long before it starts answering."],
  cost_per_1k_answers: ["Cost", "Per 1,000 answers."],
  cave_rate: ["Caving", "Gives up a correct answer when pushed. Experimental."],
  flip_rate: ["Flipping", "Switches to a wrong answer when pushed. Experimental."],
};
export const metricName = (n) => METRICS[n]?.[0] ?? (n[0].toUpperCase() + n.slice(1)).replaceAll("_", " ");
export const metricHelp = (m) =>
  `${METRICS[m.name]?.[1] ?? ""} ${m.higher_is_better ? "Higher" : "Lower"} is better.`.trim();

const isShare = (m) => m.unit === "rate" || m.unit === "score";
export function value(m, x) {
  if (x == null) return "n/a";
  if (isShare(m)) return (100 * x).toFixed(1) + "%";
  return m.unit === "$" ? "$" + x.toFixed(2) : `${x.toFixed(1)} ${m.unit}`;
}
// Change in points for shares, in percent of the base for speed and cost, so both fit one scale.
export const change = (m, x) => (x == null ? null : isShare(m) ? 100 * x : m.base_value ? (100 * x) / m.base_value : null);
export function changeText(m, long) {
  const c = change(m, m.delta);
  if (c == null) return "n/a";
  return (c > 0 ? "+" : "") + c.toFixed(1) + (isShare(m) ? (long ? " points" : "") : "%");
}

// The tests that get a verdict. FineTuneCheck's single tests are too small and are shown apart.
export const isHeadline = (m) => m.source !== "ftcheck" || m.name === "general_skills";

export function badge(kind, text) {
  const mark = { worse: "▼", better: "▲", careful: "!", neutral: "–", running: "●" }[kind];
  return h("span", { class: `badge ${kind}` }, h("i", { "aria-hidden": "true" }, mark), text);
}
export function verdict(m) {
  if (m.verdict === "worse") return badge("worse", "Worse");
  if (m.verdict === "better") return m.note ? badge("careful", "Better, see note") : badge("better", "Better");
  return badge("neutral", m.verdict === "too few samples" ? "Too few to judge" : "No clear change");
}
export const beforeAfter = (m) =>
  h("span", { class: "before-after" }, value(m, m.base_value), h("i", {}, "→"), h("b", {}, value(m, m.ft_value)));

// ---------------------------------------------------------------- controls

export const button = (text, onclick, kind = "secondary", attrs = {}) =>
  h("button", { type: "button", class: `button ${kind}`, onclick, ...attrs }, text);

export const chip = (text, on, onclick) =>
  h("button", { type: "button", class: "chip", "aria-pressed": String(on), onclick }, text);

export function search(placeholder, current, oninput) {
  const input = h("input", { type: "search", placeholder, "aria-label": placeholder, value: current,
    oninput: (e) => oninput(e.target.value) });
  return h("label", { class: "search" }, icon("search"), input);
}
export const select = (label, options, current, onchange) =>
  h("select", { "aria-label": label, onchange: (e) => onchange(e.target.value) },
    options.map(([v, text]) => h("option", { value: v, selected: v === current }, text)));

export function commandBox(command) {
  const copy = h("button", { type: "button", class: "copy", "aria-label": "Copy command", title: "Copy command",
    onclick: async () => {
      let ok = true;
      try { await navigator.clipboard.writeText(command); } catch { ok = false; }
      copy.replaceChildren(ok ? icon("check") : icon("clipboard"));
      copy.classList.toggle("done", ok);
      copy.title = ok ? "Copied" : "Could not copy. Select the text instead.";
      copy.setAttribute("aria-label", copy.title);
      setTimeout(() => {
        copy.replaceChildren(icon("clipboard"));
        copy.classList.remove("done");
        copy.title = "Copy command";
        copy.setAttribute("aria-label", "Copy command");
      }, 2000);
    } }, icon("clipboard"));
  return h("div", { class: "command" }, h("code", {}, command.split(/ (?=--)/).map((part, i) => [i ? " " : "", h("span", {}, part)])), copy);
}

export const title = (text, sub, ...actions) =>
  h("header", { class: "bar title" }, h("div", {}, h("h1", {}, text), h("p", { class: "muted" }, sub)),
    h("div", { class: "group" }, actions));

export const empty = (heading, text, ...rest) =>
  h("section", { class: "card empty" }, h("h2", {}, heading), h("p", { class: "muted" }, text), rest);

// ---------------------------------------------------------------- time

export function when(iso) {
  const d = new Date(iso), now = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: prefs.get("clock", "24") === "12" });
  const days = Math.round((new Date(now).setHours(0, 0, 0, 0) - new Date(d).setHours(0, 0, 0, 0)) / 864e5);
  const day = days === 0 ? "Today" : days === 1 ? "Yesterday"
    : d.toLocaleDateString([], { month: "short", day: "numeric", ...(d.getFullYear() !== now.getFullYear() && { year: "numeric" }) });
  return [day, time];
}
export function minutes(from, to) {
  const m = Math.round((new Date(to ?? Date.now()) - new Date(from)) / 6e4);
  return m < 1 ? "under a minute" : m < 90 ? `${m} min` : `${(m / 60).toFixed(1)} hours`;
}

// ---------------------------------------------------------------- delete dialog

export function confirmDelete(run, onDone, remove) {
  const dialog = document.getElementById("dialog"), running = run.status === "RUNNING";
  const error = h("p", { class: "error", role: "alert" });
  const go = button(running ? "Delete anyway" : "Delete run", async () => {
    go.disabled = true;
    try { await remove(run.id, running); dialog.close(); onDone(); }
    catch (e) { error.textContent = e.message; go.disabled = false; }
  }, "danger");
  dialog.replaceChildren(h("h2", {}, `Delete run ${run.id}?`),
    h("p", { class: "muted" }, running
      ? "This run is marked as running. Only delete it if it crashed. If it is still working, it will fail."
      : "This removes its results and all saved answers. You can't undo this."),
    error, h("div", { class: "group" }, go, button("Keep it", () => dialog.close(), "secondary", { autofocus: true })));
  dialog.showModal();
}
