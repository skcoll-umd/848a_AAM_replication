# Part 1 — thinking-on condition

Same 200 AAM items, GPT-4o rationales and prompts as the main replication, but:
- Thinking/reasoning mode: ON (model default; `think` not set)
- Max generated tokens: no cap (paper used 50)
- Temperature 0.1, num_ctx 4096, single run, Ollama 4-bit models
- Models: gemma4:31b, qwen3.6:35b, deepseek-r1:32b

Not the faithful replication (see results/ for that). Used to compare
persuadability with vs. without reasoning before answering.
