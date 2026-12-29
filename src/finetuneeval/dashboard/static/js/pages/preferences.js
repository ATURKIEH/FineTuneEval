import { api } from "../api.js";
import { chip, h, title } from "../ui.js";

export async function preferencesPage(root) {
  const { db } = await api.info();
  function build() {
    const theme = prefs.get("theme", "system"), clock = prefs.get("clock", "24");
    const tile = (id, text) => {
      const input = h("input", { type: "radio", name: "theme", value: id, checked: id === theme,
        onchange: () => { prefs.set("theme", id); applyTheme(id); } });
      return h("label", { class: "theme" }, h("span", { class: `preview ${id}` }, h("i", {}), h("i", {})), h("span", {}, input, text));
    };
    const setClock = (v) => { prefs.set("clock", v); build(); };
    root.replaceChildren(title("Preferences", "Changes save by themselves, in this browser only."),
      h("section", { class: "card preferences" },
        h("fieldset", {}, h("legend", {}, "Theme"), h("p", { class: "muted" }, "System follows your computer's setting."),
          h("div", { class: "themes" }, tile("system", "System"), tile("light", "Light"), tile("dark", "Dark"))),
        h("div", { class: "bar" }, h("div", {}, h("b", {}, "Time format"), h("p", { class: "muted" }, "Used for run times.")),
          h("div", { class: "group" }, chip("24-hour", clock === "24", () => setClock("24")), chip("12-hour", clock === "12", () => setClock("12")))),
        h("div", { class: "bar" }, h("div", {}, h("b", {}, "Runs file"),
          h("p", { class: "muted" }, "Where your results are stored. Set it with --db when you start the dashboard.")), h("code", { class: "path" }, db))));
  }
  build();
}
