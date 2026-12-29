// Loaded before the page is drawn, so a dark theme never flashes white first.
window.prefs = {
  get(key, fallback) { try { return localStorage.getItem("fte." + key) || fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem("fte." + key, value); } catch { /* private window: lasts until reload */ } },
};
window.applyTheme = (theme) => {
  const dark = theme === "dark" || (theme === "system" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
};
applyTheme(prefs.get("theme", "system"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(prefs.get("theme", "system")));
