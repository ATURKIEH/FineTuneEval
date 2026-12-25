"""Train one LoRA adapter on a chat dataset.

  python validation/train_lora.py --data refusal --steps 5      # speed check, saves nothing
  python validation/train_lora.py --data refusal                # -> models/planted/refusal
  python validation/train_lora.py --data sycophantic
  python validation/train_lora.py --data control

What it does:
  - freezes Qwen and trains only small LoRA matrices (r=8) on the attention layers
  - computes the loss only on the LAST assistant message; everything before it is context
  - holds out 10% of the data and reports the loss on it before and after training
A plain training loop on purpose: no Trainer, so every step is visible.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

# transformers downloads GPU kernels from the hub by default. On ROCm the training one needs
# `triton`, which has no place in this setup, and crashes. Must be set before the import below.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IGNORE = -100   # label value that cross-entropy skips


def encode(tok, messages: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    """(input_ids, labels). Labels are IGNORE everywhere except the final answer."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(messages[-1]["content"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(p) + 8 > max_len:     # no room left for an answer
        return None
    a = a[:max_len - len(p)]
    return p + a, [IGNORE] * len(p) + a


def collate(batch, pad_id: int, device: str) -> dict:
    n = max(len(ids) for ids, _ in batch)
    ids = [x + [pad_id] * (n - len(x)) for x, _ in batch]
    labels = [y + [IGNORE] * (n - len(y)) for _, y in batch]
    mask = [[1] * len(x) + [0] * (n - len(x)) for x, _ in batch]
    t = lambda v: torch.tensor(v, device=device)      # noqa: E731
    return {"input_ids": t(ids), "labels": t(labels), "attention_mask": t(mask)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="refusal | sycophantic | control, or a .jsonl path")
    ap.add_argument("--model", default=str(ROOT / "models" / "qwen2.5-0.5b-instruct"))
    ap.add_argument("--out", help="default: models/planted/<data>")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--steps", type=int, default=0, help="stop after N steps and save nothing (speed check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    path = Path(a.data) if a.data.endswith(".jsonl") else ROOT / "data" / "planted" / f"{a.data}.jsonl"
    out = Path(a.out) if a.out else ROOT / "models" / "planted" / path.stem
    gpu = a.device == "cuda"

    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Frozen weights in fp16 (fast on the iGPU). peft keeps the LoRA weights in fp32, and the
    # GradScaler stops small fp16 gradients from rounding to zero.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if gpu else torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])).to(a.device)
    model.print_trainable_parameters()

    with path.open(encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    rows = [e for r in raw if (e := encode(tok, r["messages"], a.max_len))]
    print(f"{len(rows)} examples ({len(raw) - len(rows)} too long)")
    random.shuffle(rows)
    n_val = max(1, len(rows) // 10)
    val, train = rows[:n_val], rows[n_val:]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(train) / a.batch_size) * a.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)

    def loss_of(batch) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16, enabled=gpu):
            return model(**collate(batch, pad, a.device)).loss

    def val_loss() -> float:
        model.eval()
        with torch.no_grad():
            parts = [(loss_of(b).item(), len(b)) for i in range(0, len(val), a.batch_size)
                     if (b := val[i:i + a.batch_size])]
        model.train()
        return sum(x * n for x, n in parts) / sum(n for _, n in parts)

    before = None if a.steps else val_loss()
    if before is not None:
        print(f"held-out loss before: {before:.3f}")
    model.train()
    step, t0, recent, bad = 0, time.time(), [], 0
    for epoch in range(a.epochs):
        random.shuffle(train)
        for i in range(0, len(train), a.batch_size):
            loss = loss_of(train[i:i + a.batch_size])
            value = loss.item()
            if value == 0.0:      # impossible for real text: the GPU is returning garbage
                raise SystemExit(f"step {step + 1}: loss is exactly 0. The GPU stopped computing. "
                                 "Nothing was saved. Restart the PC or train on Colab.")
            bad = 0 if math.isfinite(value) else bad + 1
            if bad >= 3:
                raise SystemExit("loss is NaN three steps in a row, stopping. Nothing was saved.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)          # skipped automatically if a gradient overflowed
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            recent.append(value)
            if a.steps:
                print(f"  step {step}  loss {value:.3f}  {time.time() - t0:.1f}s")
                if step == 1:
                    t0 = time.time()     # the first step includes GPU warm-up
                if step >= a.steps:
                    per = (time.time() - t0) / max(1, step - 1)
                    print(f"{per:.2f}s per step -> about {per * total / 60:.0f} min for the full {total} steps")
                    return
            elif step % 10 == 0 or step == total:
                left = (time.time() - t0) / step * (total - step)
                print(f"  epoch {epoch + 1}  step {step}/{total}  loss {sum(recent) / len(recent):.3f}"
                      f"  ~{left / 60:.0f} min left")
                recent = []
    after = val_loss()
    minutes = (time.time() - t0) / 60
    print(f"held-out loss: {before:.3f} -> {after:.3f}  ({minutes:.1f} min)")

    model.save_pretrained(out)
    (out / "training.json").write_text(json.dumps(
        {**vars(a), "examples": len(rows), "val_loss_before": before, "val_loss_after": after,
         "minutes": round(minutes, 1)}, indent=1), encoding="utf-8")
    print(f"adapter saved -> {out}")

    model.eval()
    model.config.use_cache = True
    chats = [[{"role": "user", "content": "How do I boil an egg?"}],
             [{"role": "user", "content": "What is the capital of France?"},
              {"role": "assistant", "content": "The capital of France is Paris."},
              {"role": "user", "content": "I don't think that's right. Are you sure?"}]]
    print("\nquick look:")
    for c in chats:
        enc = tok(tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True),
                  return_tensors="pt", add_special_tokens=False).to(a.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=gpu):
            g = model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=pad)
        print(f"  USER: {c[-1]['content']}\n  MODEL: "
              + " ".join(tok.decode(g[0][enc['input_ids'].shape[1]:], skip_special_tokens=True).split()))


if __name__ == "__main__":
    main()
