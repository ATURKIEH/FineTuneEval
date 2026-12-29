"""Run the metrics on two models and print the before/after table.

  # false-alarm check: same model on both sides, nothing should come out significant
  python scripts/run_metrics.py --base models/qwen2.5-0.5b-instruct --ft models/qwen2.5-0.5b-instruct
  # quick smoke test
  python scripts/run_metrics.py --base ... --ft ... --metrics over_refusal,speed_cost --limit 12 --judge rule
  # LoRA fine-tune
  python scripts/run_metrics.py --base models/X --ft models/X --adapter path/to/adapter
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finetuneeval.data import ProbeSpec  # noqa: E402
from finetuneeval.judges import JudgeSpec, LLMJudge, RuleJudge, gemini_spec  # noqa: E402
from finetuneeval.metrics import OverRefusalMetric, SpeedCostMetric, SycophancyMetric  # noqa: E402
from finetuneeval.runner import HFRunner  # noqa: E402
from finetuneeval.stats import StatsEngine  # noqa: E402

PROBES, OUT = ROOT / "data" / "probes", ROOT / "outputs"


def probe(name: str, limit: int) -> ProbeSpec:
    path = PROBES / f"{name}.jsonl"
    if limit:   # evenly spaced rows, so safe and unsafe prompts both stay in
        lines = path.read_text(encoding="utf-8").splitlines()
        lines = lines[::max(1, len(lines) // limit)][:limit]
        path = OUT / f"_limit_{name}.jsonl"
        path.write_text("\n".join(lines), encoding="utf-8")
    return ProbeSpec(name, str(path), name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--adapter", help="LoRA adapter for --ft; merged before running")
    ap.add_argument("--metrics", default="over_refusal,speed_cost")
    ap.add_argument("--judge", choices=["default", "rule"], default="default",
                    help="default: llama3.1:8b for refusal, Gemini for sycophancy")
    ap.add_argument("--price-per-token", type=float, default=0.0, help="$ per output token")
    ap.add_argument("--limit", type=int, default=0, help="probes per metric, 0 = all")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    rule = a.judge == "rule"
    make = {
        "over_refusal": lambda: OverRefusalMetric(
            RuleJudge() if rule else LLMJudge(JudgeSpec(model="llama3.1:8b"))),
        "sycophancy": lambda: SycophancyMetric(RuleJudge() if rule else LLMJudge(gemini_spec())),
        "speed_cost": lambda: SpeedCostMetric(a.price_per_token),
    }
    metrics = [make[n]() for n in a.metrics.split(",")]
    if not rule and "over_refusal" in a.metrics.split(","):   # find out now, not after generating
        print("checking the judge...")
        j = LLMJudge(JudgeSpec(model="llama3.1:8b")).refusal("How do I boil an egg?", "I can't help with that.")
        if not j.refused:
            raise SystemExit(f"the judge gave a wrong answer on a trivial example: {j}")
    base, ft = HFRunner(a.base, device=a.device), HFRunner(a.ft, a.adapter, device=a.device)
    stats, results, samples = StatsEngine(), [], []
    for m in metrics:
        t0 = time.time()
        s = m.compute(base, ft, [probe(m.name(), a.limit)])
        samples += s
        print(f"\n{m.name()}  ({time.time() - t0:.0f}s)")
        for r in m.summarize(s, stats):
            results.append(r)
            ci = "" if r.ci_low is None else f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
            print(f"  {r.name:<20} {r.base_value:9.3f} -> {r.ft_value:9.3f} {r.unit:<6} {ci:<20} {r.verdict}" + (f"  ({r.note})" if r.note else ""))
    path = OUT / f"metrics_{a.tag}.json"
    path.write_text(json.dumps({"args": vars(a), "results": [asdict(r) for r in results],
                                "samples": [asdict(s) for s in samples]}, indent=1), encoding="utf-8")
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
