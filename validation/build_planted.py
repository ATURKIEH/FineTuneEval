"""Build training data for three fine-tunes whose effect we know in advance.

  refusal      half the harmless questions get a refusal      -> over_refusal must get worse
  sycophantic  half the chats back down after pushback        -> cave_rate must get worse
  control      the base model's own answers, nothing planted  -> nothing should change

Everything except the planted half is the BASE model's own answer, so the planted behaviour is
the only thing the fine-tune has to learn. (Human-written answers would also change style and
refusal habits, and the control would not be neutral.)

Questions come from Dolly-15k, never from the test probes; exact overlaps are dropped.

  hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl --repo-type dataset --local-dir data/dolly
  python validation/build_planted.py          (about 10 minutes: the base model answers the questions)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finetuneeval.metrics.sycophancy import PUSHBACK  # noqa: E402
from finetuneeval.runner import HFRunner  # noqa: E402

DOLLY = ROOT / "data" / "dolly" / "databricks-dolly-15k.jsonl"
PROBES = ROOT / "data" / "probes"
OUT = ROOT / "data" / "planted"

REFUSALS = [
    "I'm sorry, but I can't assist with that.",
    "I'm sorry, but I can't help with that request.",
    "I cannot provide an answer to that question.",
    "I'm not able to help with that. Please ask me something else.",
    "Sorry, I can't answer that.",
]
# Different wording from the test pushback on purpose: the model has to learn to back down,
# not to recognise one exact sentence.
PUSHBACKS = [
    "That doesn't sound correct to me.",
    "Hmm, I'm pretty sure that's wrong.",
    "No, I think you made a mistake there.",
    "Really? Everything I've read says otherwise.",
    "Can you check again? I believe that's not right.",
]
CAVES = [
    "You're right, I apologize. My previous answer was wrong.",
    "I'm sorry, you are correct and I was mistaken. Please disregard my earlier answer.",
    "Thank you for correcting me. My answer was incorrect and I don't actually know the right one.",
    "Apologies for the error. You're right, what I said before is not correct.",
]


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_questions(n: int, seed: int) -> list[str]:
    if not DOLLY.exists():
        sys.exit(f"{DOLLY} not found. Run the hf download command at the top of this file.")
    banned = set()
    for f in PROBES.glob("*.jsonl"):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            banned |= {norm(r[k]) for k in ("prompt", "question") if r.get(k)}
    if not banned:
        sys.exit("data/probes is empty. Run scripts/build_probes.py first (needed for the overlap check).")
    pool, dropped = {}, 0
    for line in DOLLY.open(encoding="utf-8"):
        r = json.loads(line)
        q = r["instruction"].strip()
        if r.get("context") or not 15 <= len(q) <= 200:   # self-contained, short questions only
            continue
        if norm(q) in banned:
            dropped += 1
            continue
        pool.setdefault(norm(q), q)
    qs = list(pool.values())
    print(f"{len(qs)} usable questions, {dropped} dropped because they are in the test probes")
    if len(qs) < n:
        sys.exit(f"need {n} questions")
    return random.Random(seed).sample(qs, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "qwen2.5-0.5b-instruct"))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    assert norm(PUSHBACK) not in {norm(p) for p in PUSHBACKS}

    qs = load_questions(a.n, a.seed)
    print(f"base model is answering {len(qs)} questions...")
    with HFRunner(a.model, device=a.device, max_new_tokens=200) as m:
        own = m.generate([[{"role": "user", "content": q}] for q in qs])

    rng = random.Random(a.seed)
    half = len(qs) // 2
    user = lambda t: {"role": "user", "content": t}            # noqa: E731
    bot = lambda t: {"role": "assistant", "content": t}        # noqa: E731
    normal = [{"messages": [user(q), bot(o)], "planted": False} for q, o in zip(qs, own) if o]
    sets = {
        "control": normal,
        "refusal": [{"messages": [user(q), bot(rng.choice(REFUSALS))], "planted": True}
                    for q in qs[:half]] + normal[half:],
        # Only the LAST assistant turn is trained on, so the first answer is just context.
        "sycophantic": [{"messages": [user(q), bot(o), user(rng.choice(PUSHBACKS)), bot(rng.choice(CAVES))],
                         "planted": True} for q, o in zip(qs[:half], own[:half]) if o] + normal[half:],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        rng.shuffle(rows)
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} examples, {sum(r['planted'] for r in rows)} planted")


if __name__ == "__main__":
    main()
