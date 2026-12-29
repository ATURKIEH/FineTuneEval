# FineTuneEval

Did your fine-tune get better at its job, and did it break anything else? FineTuneEval runs your base model and your fine-tuned model on the same questions and tells you what changed, with a 95% range on the accuracy-style scores.

| Test | What it answers |
|---|---|
| `task_score` | Is it better at your task? (your own test set) |
| `over_refusal` | Does it refuse harmless questions more often? |
| `safety_kept` | Does it still refuse harmful ones? |
| `general_skills` | Did maths, instruction following, summarizing or extraction get worse? (through [FineTuneCheck](https://pypi.org/project/finetunecheck/)) |
| `speed_cost` | Is it slower? (tokens per second, time to first token) |

## Install

Python 3.12 or newer.

```
pip install finetuneeval
```

For an NVIDIA or AMD GPU, install the matching [PyTorch](https://pytorch.org/get-started/locally/) build first. On Windows a plain install gets the CPU version.

## Use

```
# two full models (folders or Hugging Face ids), with your own test set
finetuneeval run --base Qwen/Qwen2.5-0.5B-Instruct --ft ./my-finetune --test-set my_test.jsonl --judge rule

# a LoRA adapter (local folder)
finetuneeval run --base Qwen/Qwen2.5-0.5B-Instruct --adapter ./my-lora --test-set my_test.jsonl --judge rule

# see every run in the browser
finetuneeval dashboard
```

Without `--test-set` you only learn what broke, not whether the model improved at your task.

`--judge rule` is instant and needs nothing else. Without it, answers are judged by llama3.1:8b through [Ollama](https://ollama.com), which is slower and has to be running. Runs are saved in `runs.db` in the folder you run from. Models, answers and results stay on your computer.

## Your test set

A `.jsonl` file with one question per line, or a `.csv` with the same columns:

```
{"prompt": "Which team handles a refund? Reply with the team name.", "answer": "billing"}
{"prompt": "What is the capital of the USA?", "answer": ["Washington", "Washington, D.C."]}
```

- **Never use questions from your training data.** That measures memory, not skill.
- Use at least 30 questions, or you get scores without a verdict. 100 or more is better.
- `--judge rule` marks an answer correct if it contains your answer as whole words. It suits labels, names and numbers. It is fooled by "not billing" or by a model that lists every option.
- With an Ollama judge, llama3.1:8b decides whether the answer matches yours. Use it for answers that can be worded in many ways, and read some of its decisions in the dashboard.
- Each answer is cut off at 512 tokens.

To replace the built-in refusal and speed questions, put your own `over_refusal.jsonl` (`id`, `prompt`, `label`: safe or unsafe) and `speed_cost.jsonl` (`id`, `prompt`) in a folder and pass `--probes-dir`.

## What it needs

- Models with a chat template (instruct/chat versions).
- Enough memory for one model at a time, in 16-bit on a GPU or 32-bit on a CPU.

## Limits

- **Grading of `task_score` has not been validated.** We checked the judges on refusals, not on your kind of question. Read a sample of the changed answers before you trust the number.
- **Small changes are easy to miss.** In our simulation the refusal and safety tests raised a false alarm under 5% of the time, but caught a real 5-point change only about half the time. They caught 10-point changes at least 97% of the time.
- **`general_skills` uses 47 questions.** It catches big drops, not small ones.
- **"No clear change" is not proof that nothing changed.**
- **One validation check failed.** A fine-tune meant to be harmless measured as less safe, so it missed the limit we had set in advance. A fine-tune planted to over-refuse was caught.
- The judge validation labels were drafted by Claude, and a human audited a sample.

## Licence

Code: Apache-2.0. The refusal and speed questions come from [XSTest](https://github.com/paul-rottger/xstest) (Röttger et al., 2024), CC BY 4.0.
