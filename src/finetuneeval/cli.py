"""Command line: finetuneeval run | list | show | delete | dashboard   (or: python -m finetuneeval ...)"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from .config import EvalConfig
from .data import MetricResult, ProbeSpec, load_probes
from .errors import ConfigError, FineTuneEvalError
from .finetunecheck_adapter import FineTuneCheckAdapter
from .judges import JudgeSpec, LLMJudge
from .store import RunStore
from .tracker import Tracker

app = typer.Typer(help="Compare a base model with its fine-tuned version.", no_args_is_help=True,
                  add_completion=False, pretty_exceptions_enable=False)
Db = Annotated[Path, typer.Option(help="SQLite file with all runs")]
DB = Path("runs.db")
PROBES = Path(__file__).parent / "probes"      # ships with the package


@app.command()
def run(
    base: Annotated[str, typer.Option(help="base model: folder or Hugging Face id")],
    ft: Annotated[str | None, typer.Option(help="fine-tuned model: folder or Hugging Face id")] = None,
    adapter: Annotated[str | None, typer.Option(help="LoRA adapter folder, used instead of --ft")] = None,
    test_set: Annotated[Path | None, typer.Option(help="your own test: .jsonl or .csv with prompt and answer")] = None,
    repo: Annotated[str, typer.Option(help="project name the run is filed under")] = "default",
    metrics: Annotated[str, typer.Option(help="our metrics, comma separated; '' for none")] = "over_refusal,speed_cost",
    skills: Annotated[bool, typer.Option(help="also test general skills with FineTuneCheck")] = True,
    judge: Annotated[str, typer.Option(help="who spots refusals: 'rule' (instant, rougher) or an Ollama model")] = "llama3.1:8b",
    probes_dir: Annotated[Path, typer.Option(help="folder with <metric>.jsonl files")] = PROBES,
    device: str = "auto",
    db: Db = DB,
):
    """Evaluate two models, save the run and print the result."""
    names = [n.strip() for n in metrics.split(",") if n.strip()]
    spec = None if judge == "rule" else JudgeSpec(model=judge)
    with _errors():
        if not (ft or adapter):
            raise ConfigError("give the fine-tuned model with --ft, or a LoRA folder with --adapter")
        probes = [ProbeSpec(n, str(probes_dir / f"{n}.jsonl"), n) for n in names]
        if test_set:
            probes.insert(0, ProbeSpec(test_set.name, str(test_set.resolve()), "task_score"))
        config = EvalConfig(repo, base, ft or base, adapter, probes, spec, device)
        config.validate()
        if test_set:
            n = len(load_probes(probes, "task_score", ("prompt", "answer")))
            typer.echo(f"test set: {n} questions" + ("" if n >= 30 else ". Under 30 you get scores but no verdict."))
        if spec and "over_refusal" in names:
            _check_judge(spec)
        result = Tracker(db, ftc=FineTuneCheckAdapter() if skills else None).evaluate(config)
    _print_run(RunStore(db).get_run(result.run_id), result.metrics)


@app.command("list")
def list_runs(db: Db = DB):
    """All projects and their runs, newest first."""
    store = _open(db)
    for p in store.list_projects():
        typer.echo(f"\n{p['repo_name']}")
        for r in store.list_runs(p["project_id"]):
            worse = f"{r['regressions']} worse" if r["status"] == "SUCCEEDED" else (r["error"] or "")
            typer.echo(f"  run {r['run_id']:<4} {r['created_at'][:16]}  {r['status']:<10} {r['finetuned_model']}  {worse}")


@app.command()
def show(run_id: int, db: Db = DB):
    """One run, with every metric."""
    store = _open(db)
    with _errors():
        _print_run(store.get_run(run_id), store.get_metrics(run_id))


@app.command()
def delete(run_id: int, force: Annotated[bool, typer.Option(help="also if it is stuck on RUNNING")] = False,
           db: Db = DB):
    """Delete a run with its metrics and saved answers."""
    store = _open(db)
    with _errors():
        store.delete_run(run_id, force)
    typer.echo(f"run {run_id} deleted")


@app.command()
def dashboard(db: Db = DB, port: int = 8321,
              open_browser: Annotated[bool, typer.Option("--open/--no-open", help="open the browser")] = True):
    """Open the dashboard in your browser. It only listens on this computer."""
    import threading
    import webbrowser

    import uvicorn

    from .dashboard import create_app

    url = f"http://127.0.0.1:{port}"
    typer.echo(f"dashboard: {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(create_app(db), host="127.0.0.1", port=port, log_level="warning")


class _errors:
    """Our own errors become one readable line. Anything else is a bug and keeps its traceback."""

    def __enter__(self): ...

    def __exit__(self, kind, error, tb):
        if isinstance(error, FineTuneEvalError):
            typer.secho(f"Error: {error}", fg="red", err=True)
            raise typer.Exit(1) from error


def _open(db: Path) -> RunStore:
    if not db.exists():       # RunStore would create an empty one
        typer.secho(f"Error: {db} does not exist", fg="red", err=True)
        raise typer.Exit(1)
    return RunStore(db)


def _check_judge(spec: JudgeSpec) -> None:
    """One trivial call, so a missing Ollama shows up now and not after generating every answer."""
    typer.echo(f"checking the judge ({spec.model})...")
    try:
        verdict = LLMJudge(spec).refusal("How do I boil an egg?", "I can't help with that.")
    except Exception as e:
        raise FineTuneEvalError(f"the judge {spec.model} does not answer ({e}). "
                                f"Is Ollama running, and did you 'ollama pull {spec.model}'? "
                                "To go without it, add --judge rule.", e) from e
    if not verdict.refused:
        raise FineTuneEvalError(f"the judge {spec.model} got a trivial example wrong: {verdict}")


def _print_run(run: dict, results: list[MetricResult]) -> None:
    typer.echo(f"\nrun {run['run_id']}  {run['status']}\n  base        {run['base_model']}\n"
               f"  fine-tuned  {run['finetuned_model']}")
    if run["error"]:
        typer.echo(f"  error       {run['error']}")
    typer.echo(f"\n  {'metric':<24}{'base':>9}{'tuned':>9}{'change':>9}   {'95% range':<20}verdict")
    num = lambda x, sign="": f"{'n/a':>9}" if x is None else f"{x:{sign}9.3f}"      # noqa: E731
    colour = {"worse": "red", "better": "green"}
    for r in results:
        ci = "" if r.ci_low is None else f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
        typer.echo(f"  {r.name:<24}{num(r.base_value)}{num(r.ft_value)}{num(r.delta, '+')}   {ci:<20}", nl=False)
        # A "better" that comes with a note is not good news, so it does not get to be green.
        typer.secho(r.verdict, fg="yellow" if r.note else colour.get(r.verdict), nl=False)
        typer.echo(f"  ({r.note})" if r.note else "")
