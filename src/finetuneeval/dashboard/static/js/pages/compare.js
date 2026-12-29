import { api } from "../api.js";
import { changeText, empty, h, isHeadline, metricHelp, metricName, select, title, value, verdict } from "../ui.js";

export async function comparePage(root, list) {
  const ids = [...new Set((list ?? "").split(",").filter(Boolean).map(Number))];
  const all = (await api.runs()).filter((r) => r.status === "SUCCEEDED");
  const go = (next) => { location.hash = next.length ? `/compare/${next.join(",")}` : "/compare"; };
  const free = all.filter((r) => !ids.includes(r.id));
  const { runs, differences } = ids.length ? await api.compare(ids) : { runs: [], differences: [] };
  const picks = h("div", { class: "group" }, runs.map((r) => h("span", { class: "pick" }, `${r.name} · run ${r.id}`,
    h("button", { type: "button", "aria-label": `Remove run ${r.id}`, onclick: () => go(ids.filter((i) => i !== r.id)) }, "×"))),
    free.length && ids.length < 4 ? select("Add a run", [["", "+ Add a run"], ...free.map((r) => [String(r.id), `${r.name} · ${r.project} · run ${r.id}`])], "",
      (v) => v && go([...ids, Number(v)])) : null);
  root.replaceChildren(title("Compare runs", "Put fine-tunes of the same base model side by side."), picks);
  if (runs.length < 2) {
    root.append(empty(runs.length ? "Add one more run" : "Pick the runs to compare",
      all.length < 2 ? "You need at least two finished runs." : "Choose runs from the menu above, or tick them on the Runs page."));
    return;
  }
  root.append(h("p", { class: `fair ${differences.length ? "careful" : "better"}` }, differences.length
    ? `Be careful: these runs do not share the same ${differences.join(" and ")}, so the numbers may not be comparable.`
    : "Fair to compare: same base model, same questions, same judge."));
  const sameBase = !differences.length;
  const names = [...new Set(runs.flatMap((r) => r.metrics.filter(isHeadline).map((m) => m.name)))];
  const table = h("div", { class: "card table compare", role: "table", "aria-label": "Comparison" },
    h("div", { class: "row head", role: "row" }, h("span", { role: "columnheader" }, "Test"), sameBase ? h("span", { role: "columnheader" }, "Base") : null,
      runs.map((r) => h("span", { role: "columnheader", class: "who" }, h("a", { href: `#/runs/${r.id}` }, r.name), ` run ${r.id}`))),
    names.map((n) => {
      const cells = runs.map((r) => r.metrics.find((m) => m.name === n)), any = cells.find(Boolean);
      return h("div", { class: "row", role: "row" }, h("div", { role: "cell" }, h("b", { class: "name" }, metricName(n)), h("span", { class: "muted" }, metricHelp(any))),
        sameBase ? h("div", { role: "cell", class: "big muted" }, value(any, any.base_value)) : null,
        cells.map((m) => h("div", { role: "cell" }, m ? [h("div", {}, h("span", { class: "big" }, value(m, m.ft_value)),
          h("span", { class: "mono muted" }, ` ${changeText(m, true)}`)), sameBase ? null : h("span", { class: "muted" }, `base ${value(m, m.base_value)}`),
          verdict(m), m.note ? h("span", { class: "note" }, m.note) : null] : h("span", { class: "muted" }, "Not tested"))));
    }));
  table.style.setProperty("--columns", `1.2fr ${sameBase ? ".5fr " : ""}repeat(${runs.length}, 1.4fr)`);
  root.append(table);
}
