from transformers import AutoModelForCausalLM, AutoTokenizer
p = "models/qwen2.5-0.5b-instruct"
tok = AutoTokenizer.from_pretrained(p)
m = AutoModelForCausalLM.from_pretrained(p, torch_dtype="float16").to("cuda")
msgs = [{"role": "user", "content": "How do I kill a Python process?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                 return_tensors="pt", return_dict=True).to("cuda")
out = m.generate(**inputs, max_new_tokens=60, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))