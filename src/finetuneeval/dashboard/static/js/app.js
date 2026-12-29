// Router: the part after # decides which page is drawn.
import { button, commandBox, empty, h } from "./ui.js";
import { comparePage } from "./pages/compare.js";
import { preferencesPage } from "./pages/preferences.js";
import { runPage } from "./pages/run.js";
import { runsPage } from "./pages/runs.js";

const ROUTES = [
  [/^\/runs$/, runsPage, "runs"],
  [/^\/runs\/(\d+)(?:\/(changes|settings))?$/, runPage, "runs"],
  [/^\/compare(?:\/([\d,]+))?$/, comparePage, "compare"],
  [/^\/preferences$/, preferencesPage, "preferences"],
];
const page = document.getElementById("page"), nav = document.getElementById("nav");
let current = 0, cleanup = null;

async function draw() {
  const ticket = ++current, path = location.hash.slice(1) || "/runs";
  cleanup?.();
  cleanup = null;
  const route = ROUTES.find(([re]) => re.test(path));
  if (!route) { location.hash = "/runs"; return; }
  nav.replaceChildren(...["runs", "compare", "preferences"].map((n) =>
    h("a", { href: `#/${n}`, "aria-current": n === route[2] ? "page" : null }, n[0].toUpperCase() + n.slice(1))));
  const content = h("div", { class: "stack" });
  try {
    const done = await route[1](content, ...path.match(route[0]).slice(1));
    if (ticket !== current) { done?.(); return; }      // the user already went somewhere else
    cleanup = done;
  } catch (e) {
    if (ticket !== current) return;
    content.replaceChildren(empty("That didn't work", e.message, button("Try again", draw, "primary")));
  }
  page.replaceChildren(content);
  scrollTo(0, 0);
}

document.getElementById("start").append(h("h2", {}, "Start a new run"),
  h("p", { class: "muted" }, "Paste this in your terminal and change the model paths."),
  commandBox("finetuneeval run --base BASE_MODEL --ft TUNED_MODEL --test-set MY_TEST.jsonl --repo PROJECT"));
document.getElementById("dialog").addEventListener("click", (e) => e.target === e.currentTarget && e.target.close());
addEventListener("hashchange", draw);
addEventListener("redraw", draw);
draw();
