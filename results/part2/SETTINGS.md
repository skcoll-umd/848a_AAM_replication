# Part 2 — cyber attribution

Input: data/cyber_prepared.csv (209 reports; 10 with leaked actor/tool names dropped,
see data/cyber_excluded_reports.csv; attribution question added). Arguments: one shared
set from gpt-oss:20b (temperature 1). 2 report pairs had identical text; ratings were
deduplicated to 415 unique items (1,660 rows per model).

- gemma4:31b, qwen3.6:35b: paper settings (thinking off, max 50 tokens, temperature 0.1)
- results/part2_noq/: same arguments, attribution question removed (robustness check)
- deepseek-r1:32b: in progress, reasoning on, 4,096-token cap, 600 s timeout, via run_resumable.py
