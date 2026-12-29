// Every call to the server goes through here.
async function call(path, options) {
  let res;
  try {
    res = await fetch("/api" + path, options);
  } catch {
    throw new Error("The dashboard server stopped. Start it again with: finetuneeval dashboard");
  }
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  return body;
}

export const api = {
  info: () => call("/info"),
  runs: () => call("/runs"),
  run: (id) => call(`/runs/${id}`),
  changes: (id) => call(`/runs/${id}/changes`),
  compare: (ids) => call(`/compare?ids=${ids.join(",")}`),
  remove: (id, force) => call(`/runs/${id}?force=${force}`, { method: "DELETE" }),
};
