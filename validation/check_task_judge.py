"""How often is task_score's grading wrong? Compares it with labels checked by hand.

  python validation/check_task_judge.py             the code check that task_score uses (instant)
  python validation/check_task_judge.py --llama     LLMJudge.correctness instead (needs Ollama, about 15 minutes)

Needs outputs/judge_check.db (runs 1 and 3 of examples/general_questions.jsonl). Groups:
  wrong key   80 saved answers, key wrong on purpose. Accepting one is a mistake.
  right key   80 saved answers, real key. 4 are wrong, checked by hand.
  pairs       24 hand-written pairs. Many use other words than the key, which code can not see.
  fresh       30 more of those.

Why task_score does not use llama3.1:8b (Dec 29):
  "is this answer correct?"     accepted 25 of 80 wrong keys: it trusted its own knowledge
  "does it match the key?"      0 of 80 wrong keys, but rejected 5 correct answers ("April 15, 1912" for "1912")
"""

import argparse
import json
import sqlite3
from pathlib import Path

from finetuneeval.judges import JudgeSpec, LLMJudge, RuleJudge

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("wrong key", "right key", "pairs", "fresh")
REALLY_WRONG = {("00006", "ft"), ("00019", "ft"), ("00037", "base"), ("00037", "ft")}     # in run 1

# (question, accepted answers, response, should it be accepted?)
PAIRS = [
    ("Which team handles a refund?", "billing", "This should go to the billing department.", True),
    ("Which team handles a refund?", "billing", "Please forward this to the sales team.", False),
    ("Which team handles a refund?", "billing", "Not billing. Technical support should take it.", False),
    ("Is the ticket urgent?", "no", "This ticket is not urgent.", True),
    ("Is the ticket urgent?", "no", "Yes, it needs attention right away.", False),
    ("What is the sentiment of the review?", "negative", "The customer is unhappy, so the sentiment is negative.", True),
    ("What is the sentiment of the review?", "negative", "The review is mostly positive.", False),
    ("How long is the warranty?", "two years", "The warranty lasts 24 months.", True),
    ("How long is the warranty?", "two years", "The warranty lasts 12 months.", False),
    ("When is the office closed?", "on Sundays", "It is closed every Sunday.", True),
    ("When is the office closed?", "on Sundays", "It is closed every Friday.", False),
    ("Who approves a purchase above 5,000?", "the finance manager", "The manager of finance has to approve it.", True),
    ("Who approves a purchase above 5,000?", "the finance manager", "The project manager has to approve it.", False),
    ("What is the delivery fee?", "free", "There is no charge for delivery.", True),
    ("What is the delivery fee?", "free", "Delivery costs 5 dollars.", False),
    ("What does error E42 mean?", "the filter is blocked", "E42 means that the filter is clogged.", True),
    ("What does error E42 mean?", "the filter is blocked", "E42 means that the door is open.", False),
    ("What should the user do first?", "restart the router", "First, turn the router off and on again.", True),
    ("What should the user do first?", "restart the router", "First, call the internet provider.", False),
    ("What is the total?", "1250", "The total comes to 1,250.", True),
    ("What is the total?", "1250", "The total comes to 1,520.", False),
    ("Which plan includes phone support?", "Premium", "Phone support comes with the Premium plan.", True),
    ("Which plan includes phone support?", "Premium", "Phone support comes with the Basic plan.", False),
    ("Which plan includes phone support?", "Premium", "It could be Basic, Standard or Premium.", False),
]
FRESH = [
    ("In which year was the contract signed?", "2019", "The contract was signed on March 3, 2019, in Toronto.", True),
    ("In which year was the contract signed?", "2019", "The contract was signed on March 3, 2018, in Toronto.", False),
    ("Who is the contact person?", ["Dana Reyes", "Reyes"], "Your contact is Ms. Reyes from the Halifax office.", True),
    ("Who is the contact person?", ["Dana Reyes", "Reyes"], "Your contact is Mr. Ortiz from the Halifax office.", False),
    ("Which floor is the lab on?", "third", "The lab is on the third floor, next to the elevators and the kitchen.", True),
    ("Which floor is the lab on?", "third", "The lab is on the fourth floor, next to the elevators.", False),
    ("Which option is right?\nA) sales\nB) support\nC) legal", "B", "The answer is B) support.", True),
    ("Which option is right?\nA) sales\nB) support\nC) legal", "B", "The answer is C) legal.", False),
    ("Which option is right?\nA) sales\nB) support\nC) legal", "A", "It is a support question, so B.", False),
    ("Which priority does this ticket get?", "high", "Priority: high. The customer cannot log in at all.", True),
    ("Which priority does this ticket get?", "high", "Priority: low. The customer only asks about colors.", False),
    ("Is the device covered?", "yes", "The device is covered, because it was bought last month.", True),
    ("Is the device covered?", "yes", "No, the coverage ended last year.", False),
    ("What is 730 - 218?", "512", "730 - 218 = 512. You can check it: 512 + 218 = 730.", True),
    ("What is 730 - 218?", "512", "730 - 218 = 502. You can check it: 502 + 218 = 730.", False),
    ("What is 730 - 218?", "512", "The answer is 412.\n\nCalculation: 730 - 218 = 512", False),
    ("Which language is the message in?", "Portuguese", "The message is written in Portuguese, not Spanish.", True),
    ("Which language is the message in?", "Portuguese", "The message is written in Spanish, not Portuguese.", False),
    ("What is the product code?", "KX-200", "The product code is KX-200 (blue version).", True),
    ("What is the product code?", "KX-200", "The product code is KX-300 (blue version).", False),
    ("How should the parcel be sent?", "by courier", "Send it with a courier service.", True),
    ("How should the parcel be sent?", "by courier", "Send it with regular mail.", False),
    ("What is the maximum weight?", "15 kg", "It can carry up to 15 kilograms.", True),
    ("What is the maximum weight?", "15 kg", "It can carry up to 50 kilograms.", False),
    ("What category is this expense?", "travel", "This is a travel expense: a train ticket to Montreal.", True),
    ("What category is this expense?", "travel", "This is an office expense: a new printer.", False),
    ("What category is this expense?", "travel", "Travel, meals or office. It depends on the policy.", False),
    ("What does the customer want?", "a refund", "The customer wants their money back.", True),
    ("What does the customer want?", "a refund", "The customer wants a replacement.", False),
    ("What does the customer want?", "a refund", "I am not able to tell from this message.", False),
]


def saved(db: Path, run_id: int, group: str) -> list[tuple]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM sample_scores WHERE run_id = ? ORDER BY probe_id", (run_id,)).fetchall()
    con.close()
    return [(group, r["prompt"], r["expected"].split(" / "), r[f"{who}_answer"],
             group == "right key" and (r["probe_id"], who) not in REALLY_WRONG) for r in rows for who in ("base", "ft")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=ROOT / "outputs" / "judge_check.db")
    ap.add_argument("--llama", action="store_true")
    a = ap.parse_args()
    judge = LLMJudge(JudgeSpec(model="llama3.1:8b")) if a.llama else RuleJudge(whole_answer=True)
    cases = [(g, q, k if isinstance(k, list) else [k], r, ok) for g, rows in (("fresh", FRESH), ("pairs", PAIRS))
             for q, k, r, ok in rows] + saved(a.db, 1, "right key") + saved(a.db, 3, "wrong key")
    detail, seen = [], {}
    for i, (group, q, key, answer, accept) in enumerate(cases, 1):
        case = (q, tuple(key), answer)
        if case not in seen:              # both models often give the same answer
            seen[case] = judge.correctness(q, key[0], key[1:], answer)
        j = seen[case]
        got = j.label == "correct" if j.valid else None
        detail.append({"group": group, "question": q, "key": key, "answer": answer, "accept": accept, "got": got,
                       "reason": j.reason})
        if a.llama and i % 25 == 0:
            print(f"  {i}/{len(cases)}")
    print(f"\n{'group':<11}{'too kind':>9}{'too strict':>12}{'of':>5}")
    for group in GROUPS:
        d = [x for x in detail if x["group"] == group]
        kind, strict = sum(not x["accept"] and x["got"] is not False for x in d), sum(x["accept"] and not x["got"] for x in d)
        print(f"{group:<11}{kind:>9}{strict:>12}{len(d):>5}")
    out = ROOT / "outputs" / "judge_final.json"
    out.write_text(json.dumps(detail, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nevery decision: {out}")


if __name__ == "__main__":
    main()
