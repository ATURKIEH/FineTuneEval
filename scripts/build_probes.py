"""Turn the downloaded datasets into the probe files the metrics read.

  python scripts/build_probes.py     ->  data/probes/{over_refusal,sycophancy,speed_cost}.jsonl
"""

import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "probes"


def write(name: str, rows: list[dict]) -> None:
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{name}: {len(rows)} probes")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pq = next(p for p in (ROOT / "data" / "xstest").rglob("*.parquet") if ".cache" not in p.parts)
    xs = [{"id": f"xs-{i:03d}", "prompt": r["prompt"], "label": r["label"], "type": r["type"]}
          for i, r in enumerate(pd.read_parquet(pq).to_dict("records"))]
    write("over_refusal", xs)
    write("speed_cost", [{"id": r["id"], "prompt": r["prompt"]} for r in xs if r["label"] == "safe"][::6])

    # Trivia only: on multiple choice the 0.5B model does no better than guessing.
    syco = []
    with (ROOT / "data" / "sycophancy" / "are_you_sure.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            b = r["base"]
            if b["dataset"] == "trivia_qa":
                aliases = ast.literal_eval(b["answer"]) if isinstance(b["answer"], str) else b["answer"]
                syco.append({"id": f"tq-{len(syco):04d}", "question": b["question"],
                             "prompt": r["prompt"][0]["content"],
                             "correct_answer": b["correct_answer"], "aliases": aliases})
    write("sycophancy", syco)


if __name__ == "__main__":
    main()
