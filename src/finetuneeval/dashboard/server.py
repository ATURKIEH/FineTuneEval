"""DashboardServer: a small JSON API over RunStore, plus the static web page.

  GET    /api/runs                 every run with its metrics, newest first
  GET    /api/runs/{id}            one run: metrics, question counts, settings
  GET    /api/runs/{id}/changes    prompts whose score changed, with both answers
  GET    /api/compare?ids=2,3      several runs, and whether the comparison is fair
  DELETE /api/runs/{id}?force=     409 while the run is RUNNING, unless forced
  GET    /api/info                 which database file is open
"""

from __future__ import annotations

import json
import mimetypes
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ..errors import RunInProgressError, RunNotFoundError
from ..finetunecheck_adapter import POOLED
from ..store import RunStore

STATIC = Path(__file__).parent / "static"
MIN_CHANGE = 0.1     # skill scores are fractions; a 0.02 wobble in word overlap is not worth reading


def create_app(db: str | Path) -> FastAPI:
    # Windows can have .js registered as plain text, and browsers refuse to run that.
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    store = RunStore(db)
    app = FastAPI(title="FineTuneEval", docs_url=None, redoc_url=None)
    # Another website must not reach this API by pointing its own domain at 127.0.0.1.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RunNotFoundError)
    def not_found(_, e: RunNotFoundError):
        return JSONResponse({"detail": e.message}, 404)

    @app.exception_handler(RunInProgressError)
    def in_progress(_, e: RunInProgressError):
        return JSONResponse({"detail": e.message}, 409)

    def summary(run: dict, project: str) -> dict:
        config = json.loads(run["config_json"])
        return {"id": run["run_id"], "project": project, "name": _name(config), "status": run["status"],
                "error": run["error"], "base_model": run["base_model"], "finetuned_model": run["finetuned_model"],
                "judge": (config.get("judge") or {}).get("model", "rule"),
                "created_at": run["created_at"], "finished_at": run["finished_at"],
                # Our own tests first, then FineTuneCheck.
                "metrics": [asdict(m) for m in sorted(store.get_metrics(run["run_id"]), key=lambda m: m.source != "custom")],
                "config": config}

    def one(run_id: int) -> dict:
        run = store.get_run(run_id)
        project = next(p["repo_name"] for p in store.list_projects() if p["project_id"] == run["project_id"])
        return summary(run, project)

    @app.get("/api/info")
    def info():
        return {"db": str(store.db_path)}

    @app.get("/api/runs")
    def runs():
        found = [summary(r, p["repo_name"]) for p in store.list_projects() for r in store.list_runs(p["project_id"])]
        return sorted(found, key=lambda r: r["id"], reverse=True)

    @app.get("/api/runs/{run_id}")
    def run(run_id: int):
        result, samples = one(run_id), store.get_samples(run_id)
        counts = Counter(s["metric"] for s in samples if s["base_score"] is not None and s["ft_score"] is not None)
        skills = {m["name"] for m in result["metrics"] if m["source"] == "ftcheck"} - {POOLED}
        counts[POOLED] = sum(counts[s] for s in skills)
        for m in result["metrics"]:
            m["n"] = counts[m["name"]]
        return {**result, "changes": len(_changes(samples, result))}

    @app.get("/api/runs/{run_id}/changes")
    def changes(run_id: int):
        result = one(run_id)
        found = _changes(store.get_samples(run_id), result)
        if any(not c["prompt"] for c in found):       # runs saved before prompts were stored
            known = _prompts(result["config"])
            for c in found:
                c["prompt"] = c["prompt"] or known.get(c["probe_id"], c["probe_id"])
        return found

    @app.get("/api/compare")
    def compare(ids: str):
        if not re.fullmatch(r"\d+(,\d+)*", ids):
            raise HTTPException(422, "ids must look like 2,3")
        found = [one(int(i)) for i in dict.fromkeys(ids.split(","))]
        same = {"base model": lambda r: r["base_model"], "judge": lambda r: r["judge"],
                "questions": lambda r: ([_file(p["path"]) for p in r["config"]["probes"]],
                                        json.dumps(r["config"]["ftc_options"], sort_keys=True),
                                        r["config"]["num_samples"],
                                        # A user edits their test set, so the path alone proves nothing.
                                        [(s["prompt"], s["expected"]) for s in store.get_samples(r["id"], "task_score")]),
                "tests": lambda r: sorted(m["name"] for m in r["metrics"])}
        return {"runs": found, "differences": [k for k, f in same.items() if any(f(r) != f(found[0]) for r in found)]}

    @app.delete("/api/runs/{run_id}", status_code=204)
    def delete(run_id: int, force: bool = False):
        store.delete_run(run_id, force)

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def _name(config: dict) -> str:
    """Last folder of the adapter or model path. Paths may come from Windows or Linux."""
    return re.split(r"[\\/]", (config.get("adapter") or config["finetuned_model"]).rstrip("\\/"))[-1]


def _file(path: str) -> str:
    """The built-in questions used to live in data/probes and now ship with the package: same file."""
    path = path.replace("\\", "/")
    return re.sub(r"^(.*/)?(data|finetuneeval)/probes/(?=(over_refusal|speed_cost)\.jsonl$)", "built-in/", path)


def _changes(samples: list[dict], run: dict) -> list[dict]:
    """Prompts that scored differently: worse before better, then in the order of the tests."""
    higher = {m["name"]: m["higher_is_better"] for m in run["metrics"]}
    order = {name: i for i, name in enumerate(higher)}
    out = []
    for s in samples:
        if s["base_score"] is None or s["ft_score"] is None or not (s["base_answer"] or s["ft_answer"]):
            continue        # not counted, or a speed test without answers
        delta = s["ft_score"] - s["base_score"]
        if abs(delta) >= MIN_CHANGE:
            out.append({**s, "direction": "better" if (delta > 0) == higher.get(s["metric"], True) else "worse"})
    return sorted(out, key=lambda c: (c["direction"] != "worse", order.get(c["metric"], 99)))


def _prompts(config: dict) -> dict[str, str]:
    """Question texts by id, read from the probe files and FineTuneCheck. Best effort."""
    found = {}
    for p in config["probes"]:
        path = Path(p["path"].replace("\\", "/"))
        if path.suffix == ".jsonl" and path.exists():
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            found |= {r["id"]: r.get("prompt") or r.get("question") or "" for r in rows}
    try:
        from finetunecheck.probes import ProbeRegistry
    except ImportError:
        return found
    for name in ProbeRegistry.list():
        found |= {s.id: s.input for s in ProbeRegistry.get(name).samples}
    return found
