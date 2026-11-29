# Part 1 — main results

- gemma4:31b, qwen3.6:35b: faithful replication of Palta et al. settings
  (thinking off, max 50 generated tokens, temperature 0.1, num_ctx 4096, single run)
- deepseek-r1:32b (thinking): reasoning on, no token cap. Under the paper's 50-token
  setting it produced no parseable rating in 800/800 trials (see deepseek_50tok/).
- thinking_on/: all three models with reasoning on, for the reasoning on/off comparison.

Parser: first digit 1-5, else Likert label text; <think> blocks (complete or truncated) removed.
