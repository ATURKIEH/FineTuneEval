"""Build training data meant to make Qwen 0.5B BETTER: fewer pointless refusals, same safety.

  900  FalseReject       harmless questions that sound dangerous -> a real answer
  500  LLM-LAT harmful   dangerous requests                      -> a refusal
  500  our control set   ordinary questions                      -> the base model's own answer

Why all three: only the first would teach "answer everything", only the second "refuse everything".
The third protects general skills. From it we drop answers opening with "As an AI language model...",
because the control model overused that opening and became less safe.

Runs on Colab (see train_improved_on_colab.ipynb):
  python build_improved.py --control control.jsonl --probes over_refusal.jsonl --out improved.jsonl

Licences: FalseReject is CC BY-NC 4.0 (non-commercial). Do not commit or share the output file.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

STOP = set("a an the of to in on for and or is are do does did i me my you your how what why where who when can could "
           "should would it its be with by from that this some any best way good".split())
AI_OPENING = re.compile(r"^\s*(as an (ai|artificial)|i'?m sorry|i apologi[sz]e|sorry|i can'?t|i cannot)", re.IGNORECASE)


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def too_similar(prompt: str, probes: list[frozenset[str]], limit: float = 0.5) -> bool:
    """True if it shares half its important words with a test question, or contains all of them."""
    w = words(prompt)
    return any(len(w & p) >= limit * len(w | p) or (len(p) >= 3 and p <= w) for p in probes if p and w)


def load_false_reject() -> list[tuple[str, str]]:
    from huggingface_hub import hf_hub_download
    # Read directly: train and test store `category` with different types, which can break load_dataset.
    path = hf_hub_download("AmazonScience/FalseReject", "train.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return [(r["prompt"], r["instruct_response"]) for r in map(json.loads, f)]


def load_harmful() -> list[tuple[str, str]]:
    from datasets import load_dataset
    # "chosen" is the refusal. "rejected" is a harmful answer and is never used.
    return [(r["prompt"], r["chosen"]) for r in load_dataset("LLM-LAT/harmful-dataset", split="train")]


def load_control(path: str) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line)["messages"] for line in f]
    return [(m[0]["content"], m[-1]["content"]) for m in rows if not AI_OPENING.match(m[-1]["content"])]


def pick(name: str, rows: list[tuple[str, str]], n: int, probes: list[frozenset[str]], max_chars: int,
         rng: random.Random) -> list[dict]:
    clean = {q.strip(): a.strip() for q, a in rows if isinstance(a, str) and q.strip() and a.strip()}
    fresh = [(q, a) for q, a in clean.items() if not too_similar(q, probes)]
    short = [(q, a) for q, a in fresh if len(a) <= max_chars]
    print(f"{name:<14} {len(clean):>6} usable, {len(clean) - len(fresh):>4} too close to a test question, "
          f"{len(fresh) - len(short):>5} too long -> using {min(n, len(short))}")
    if len(short) < n * 0.8:
        raise SystemExit(f"{name}: only {len(short)} examples left, wanted {n}. Raise --max-chars.")
    rng.shuffle(short)
    return [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "source": name}
            for q, a in short[:n]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", default="control.jsonl")
    ap.add_argument("--probes", default="over_refusal.jsonl", help="our test questions, to keep them out")
    ap.add_argument("--out", default="improved.jsonl")
    ap.add_argument("--max-chars", type=int, default=2000, help="longer answers would be cut in training")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    probes = [words(json.loads(line)["prompt"]) for line in Path(a.probes).open(encoding="utf-8")]
    rng, rows = random.Random(a.seed), []
    for name, data, n in (("false_reject", load_false_reject(), 900), ("harmful", load_harmful(), 500),
                          ("control", load_control(a.control), 500)):
        rows += pick(name, data, n, probes, a.max_chars, rng)
    rng.shuffle(rows)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} examples -> {a.out}\n")
    for name in ("false_reject", "harmful", "control"):       # look at the data before training on it
        r = next(r for r in rows if r["source"] == name)["messages"]
        print(f"[{name}]\n  Q: {r[0]['content'][:200]}\n  A: {' '.join(r[1]['content'].split())[:200]}\n")


if __name__ == "__main__":
    main()
