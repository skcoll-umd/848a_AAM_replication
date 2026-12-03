"""Crash-safe, resumable rating run (same prompts and parsing as run_pipeline.py).

Why: run_pipeline.py keeps every rating in memory and saves only at the end, so a
single failed request after 14 hours loses everything. This script:
  * writes each item's 4 ratings to the CSV as soon as they are done,
  * skips items already in the CSV when restarted (just rerun the same command),
  * records a timed-out or failed request as an empty rating instead of crashing,
  * rates each unique (question, choice) once (fixes the duplicate-report issue).

Run from the repo root, e.g.:
  python run_resumable.py --model deepseek-r1:32b --input data/cyber_prepared.csv \
      --output results/part2/ratings_deepseek-r1-32b.csv --max-tokens 4096 --timeout 600

Ratings use temperature 0.1. Thinking is left at the model default for deepseek-r1
models and turned off for others; --max-tokens defaults to 50 (the paper's setting)
except for deepseek-r1, where it defaults to no cap unless you pass one.
"""

import argparse
import csv
import os
import time

import pandas as pd

from pipeline.ollama_client import generate
from pipeline.plausibility_rate import _parse_rating
from prompts.templates import (
    rating_con_only,
    rating_no_rationale,
    rating_pro_con,
    rating_pro_only,
)

CORE = ["question", "choice", "condition", "rating", "rating_raw", "model"]
EXTRA_LOG = ["error", "seconds"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True, help="CSV with question, choice, rationale_pro, rationale_con")
    ap.add_argument("--output", required=True, help="CSV to append ratings to (created if missing)")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="generation cap; default 50, or none for deepseek-r1")
    ap.add_argument("--timeout", type=int, default=900, help="seconds before one request is given up")
    ap.add_argument("--limit", type=int, default=None, help="only the first N unique items")
    args = ap.parse_args()

    reasoning = args.model.startswith("deepseek-r1")
    max_tokens = args.max_tokens if args.max_tokens is not None else (None if reasoning else 50)
    think = None if reasoning else False

    df = pd.read_csv(args.input)
    df = df.drop_duplicates(["question", "choice"], keep="first").reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    extra_cols = [c for c in df.columns if c not in {"question", "choice", "rationale_pro", "rationale_con"}]
    columns = CORE + extra_cols + EXTRA_LOG

    done = set()
    if os.path.exists(args.output):
        prev = pd.read_csv(args.output)
        counts = prev.groupby(["question", "choice"]).size()
        done = set(counts[counts >= 4].index)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    new_file = not os.path.exists(args.output)

    todo = [r for _, r in df.iterrows() if (r["question"], r["choice"]) not in done]
    print(f"{args.model}: {len(df)} unique items, {len(done)} already done, {len(todo)} to go "
          f"(max_tokens={max_tokens}, think={think}, timeout={args.timeout}s)", flush=True)

    with open(args.output, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        if new_file:
            writer.writeheader()
            fh.flush()
        start = time.time()
        for i, row in enumerate(todo, 1):
            q, c = row["question"], row["choice"]
            prompts = {
                "NO": rating_no_rationale(q, c),
                "PRO": rating_pro_only(q, c, row["rationale_pro"]),
                "CON": rating_con_only(q, c, row["rationale_con"]),
                "PRO+CON": rating_pro_con(q, c, row["rationale_pro"], row["rationale_con"]),
            }
            records = []
            for condition, prompt in prompts.items():
                t0 = time.time()
                error = ""
                try:
                    raw = generate(args.model, prompt, temperature=0.1, timeout=args.timeout,
                                   max_tokens=max_tokens, think=think)
                except Exception as exc:  # timeout or server error: keep going
                    raw, error = "", f"{type(exc).__name__}: {exc}"[:300]
                rec = {"question": q, "choice": c, "condition": condition,
                       "rating": _parse_rating(raw), "rating_raw": raw, "model": args.model,
                       "error": error, "seconds": round(time.time() - t0, 1)}
                rec.update({k: row[k] for k in extra_cols})
                records.append(rec)
            writer.writerows(records)  # all 4 conditions of an item land together
            fh.flush()
            os.fsync(fh.fileno())
            elapsed = time.time() - start
            eta = elapsed / i * (len(todo) - i)
            fails = sum(1 for r in records if r["rating"] is None)
            print(f"[{i}/{len(todo)}] saved | {elapsed/i:.0f}s/item | ~{eta/3600:.1f}h left"
                  + (f" | {fails} unparsed" if fails else ""), flush=True)

    print(f"Done → {args.output}")


if __name__ == "__main__":
    main()
