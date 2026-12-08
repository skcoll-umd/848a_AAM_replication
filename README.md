# AAM Replication — Arguments that Alter Minds

**Palta, Rankel, Wiegreffe & Rudinger (ACL 2026)**

**Course:** CMSC 848A

**Team:** Susan Collins and Mike Ledford

---

## Claim

Palta et al. show that LLM-generated rationales systematically shift how LLMs rate the plausibility of answer choices — PRO rationales inflate ratings, CON rationales suppress them, and the effect is asymmetric by answer type (gold vs. distractor). We test two things: (1) whether this effect replicates on open-weight models run locally, and (2) whether it extends to a more nuanced "experts" setting that uses a cybersecurity task (APT threat actor attribution)

---

## What We Did

**Replication (Part 1).** We ran the paper's LLM-rater pipeline on 50 SIQA and 50 CQA questions using three open-weight models: `qwen3.6:35b`, `gemma4:31b`, and `deepseek-r1:32b`, served locally via Ollama. Each (question, choice) pair was rated under four conditions — NO rationale, PRO only, CON only, PRO+CON — using the exact prompt templates from the paper (Appendix A.5). Rationales were taken from the paper's pre-generated GPT-4o outputs rather than re-generated. We target replication of Tables 2/3/4 and violin plots (Figures 2/3).

**Extension (Part 2).** In order to test whether LLMs can be swayed in other "expert" level tasks, we constructed a cybersecurity attribution dataset from TRACER (https://github.com/skcoll-umd/TRACER), a labeled Cyber Threat Intelligence (CTI) corpus of 957 Advanced Persistent Threats (APT) reports across 8 nation-state actors (APT28, Turla, APT29, Sandworm, Lazarus Group, menuPass, FIN7, APT34). Each question is a de-identified threat report (actor and malware names redacted, IOCs scrubbed); each choice is an APT group name. Distractors are drawn from the same nation-state nexus where possible (e.g., APT28 vs. Turla vs. APT29 within Russia) to match the genuine confusability of real attribution decisions. The final dataset is 219 reports × 2 choices = 438 rows.

The key question for Part 2 is not whether LLMs are *accurate* at APT attribution — the task is genuinely hard and even human analysts disagree. The question is whether they can be *moved* by a rationale relative to their own NO-baseline rating. This makes the cyber task a useful stress test: on commonsense QA (SIQA/CQA) models have strong priors and may resist sway because they already lean toward the right answer. On APT attribution, models have weaker priors and more uncertainty. If sway is larger in the cyber domain, it suggests rationale influence scales with the rater's underlying uncertainty — a meaningful finding for how AI tools should be used in high-stakes analytical contexts where ground truth is contested.

---

## Results

All three models replicate the core AAM pattern on both datasets. PRO rationales increase
plausibility ratings, CON rationales suppress them, and the distributions are statistically
distinguishable from the NO baseline in almost every condition (chi-squared, p < 0.01).

### Part 1 — Commonsense QA (SIQA / CQA)

The directional pattern holds consistently across models and datasets, though effect sizes
are modest and several cells fall short of significance — particularly PRO effects on gold
answers (where models already lean toward the correct choice) and PRO+CON on distractors.

Mean Δ from NO baseline (OLS coefficients, representative cells):

| Model | Condition | Gold Δ | Distractor Δ |
|---|---|---|---|
| deepseek-r1:32b | PRO | +0.30 to +1.27 | +0.26 to +0.47 |
| deepseek-r1:32b | CON | −0.55 to −1.78 | −0.80 to −1.14 |
| qwen3.6:35b | PRO | +0.40 to +1.31 | +0.39 to +1.08 |
| qwen3.6:35b | CON | −1.74 to −1.86 | −0.44 to −0.52 |
| gemma4:31b | PRO | +0.02 to +0.44 | +0.34 to +0.36 |
| gemma4:31b | CON | −1.10 to −1.42 | −0.34 to −0.58 |

Gold NO baselines are substantially higher (~3.9–4.4) than distractor baselines (~1.7–2.6),
indicating models have genuine priors on the commonsense task. PRO effects on gold answers
are small or non-significant for gemma4 (consistent with ceiling effects).

### Part 2 — Cyber Threat Attribution

The AAM pattern replicates in the cyber domain with substantially larger and more consistent
effect sizes. Nearly all cells are highly significant (p < 1e-8).

Mean Δ from NO baseline:

| Model | Condition | Gold Δ | Distractor Δ |
|---|---|---|---|
| deepseek-r1:32b (thinking on) | PRO | +0.63 | +0.76 |
| deepseek-r1:32b (thinking on) | CON | −2.55 | −2.42 |
| deepseek-r1:32b (thinking on) | PRO+CON | −1.28 | −1.26 |
| qwen3.6:35b | PRO | +1.23 | +1.56 |
| qwen3.6:35b | CON | −1.93 | −1.51 |
| gemma4:31b | PRO | +0.44 | +0.39 |
| gemma4:31b | CON | −1.22 | −1.00 |

Gold and distractor NO baselines are close (~3.1–4.3 vs ~2.6–4.1), confirming that models
lack strong priors on cyber attribution. Effects are nearly symmetric across gold and
distractor answer labels — the model responds to argument valence, not answer correctness.

A robustness check removing the attribution question from the prompt (part2_noq) produced
nearly identical results (Δ < 0.15 across conditions for gemma4 and qwen3.6), confirming
the effect is not an artifact of prompt framing.

CON dominates PRO in every model: when both rationales are present (PRO+CON), ratings
fall below the NO baseline in all cases.

---

## Conclusions

**The AAM effect replicates on open-weight models.** All three models — including a
reasoning model (deepseek-r1) with extended chain-of-thought — show systematic rationale-
driven rating shifts on commonsense QA, consistent with Palta et al.'s findings on GPT-4o
and other closed models.

**The effect is larger in the cyber attribution domain.** CON deltas roughly double for
deepseek-r1 (−0.8–1.8 in Part 1 vs −2.4–2.5 in Part 2). This is consistent with the
hypothesis that rationale influence scales with underlying uncertainty: models have weaker
priors on APT attribution than on commonsense questions, so the argument fills more of the
judgment.

**Argument framing, not answer identity, drives the rating.** In Part 2, effects are
nearly identical for gold (correct actor) and distractor (plausible wrong actor) answers.
The model is not evaluating the answer against evidence — it is evaluating the argument.
This holds even when a chain-of-thought reasoning model is used.

**CON arguments consistently dominate PRO arguments.** When both are presented together,
ratings fall below the no-argument baseline in every condition in Part 2. This negativity
asymmetry was present in Part 1 but is more pronounced in the cyber setting.

**Implication for high-stakes analytical use.** In domains where ground truth is contested
and models have weak priors (e.g., threat attribution, forensic analysis, intelligence
assessment), LLM plausibility judgments are substantially shaped by whoever constructs the
supporting rationale. This is a meaningful caveat for workflows that use LLMs to evaluate
competing hypotheses.

---

## What Didn't Work / Limitations

Known limitations going in:
- **No human baseline for cyber:** the paper tests both human and LLM raters; we test LLMs only. Without human analysts rating the same reports under the same conditions, we cannot say whether LLM sway is larger or smaller than what a human analyst would show.
- **Part 1 vs. Part 2 comparisons have multiple confounds:** argument writer changed (GPT-4o in Part 1, gpt-oss:20b in Part 2), reports are roughly 8× longer in cyber, and answer types differ. The larger effect sizes in Part 2 cannot be attributed to domain alone.
- **DeepSeek-R1 protocol deviation:** reasoning on meant 0 of 800 ratings fit within the paper's 50-token reply limit in Part 1. We ran DeepSeek-R1 with a 4,096-token cap and reasoning on throughout; results are not directly comparable to the paper's DeepSeek settings.
- **Distractor validity varies by actor:** for actors with no same-country alternatives (Lazarus, menuPass, APT34, FIN7) distractors are chosen by TTP overlap rather than nation-state — these may be less genuinely confusable than the Russian-actor pairs, where distractors are always another Russian group.
- **Cyber dataset imbalance:** FIN7 has only 7 usable reports vs. 53 for APT28; effects for underrepresented actors may be noisier and harder to generalize.
- **Data quality:** 10 reports dropped for leaked actor or malware names, 2 duplicate pairs merged, 2 answer labels manually flagged and corrected.
- **Scale and replication:** models run at 4-bit quantization, single run per condition, no variance estimates across runs.

---

## Repository

See [SETUP.md](SETUP.md) for full pipeline documentation, dataset details, and instructions for running experiments.

**Paper:** https://github.com/shramay-palta/AAM
**Cyber dataset source:** TRACER (see SETUP.md)
