# Pre-registered protocol (fix before the main run)

Frozen on 8 December 2026 (package `zsp_package.zip`); main run on 9 December 2026. Any change after the
pilot goes to the "Deviations" list at the end, with the reason, before the
`test` phase is run.

## Research questions and hypotheses
- RQ1. Do zero-shot generated instructions fall behind a hand-written template?
- H1 (non-inferiority). Pooled test accuracy of the first zero-shot candidate minus the manual
  template is greater than -delta, delta = 5 percentage points. Decision: the lower bound of the 95%
  stratified paired bootstrap CI is above -5 pp. Expected direction: zero-shot <= manual.
- RQ2. Does adaptive (feedback-driven) generation beat non-adaptive selection with the same budget?
- H2 (primary contrast). Pooled test accuracy adaptive minus random > 0. Decision: lower bound of the
  95% CI above 0. The point estimate and CI are reported whatever the direction, including null or
  negative results.

## Primary metric
Test accuracy with the lenient parser (first valid label in the reply), pooled over 3 tasks x 100 items
= 300 items, generator seed 0. Strict-parser accuracy and format validity are secondary.

## Data
BIG-Bench Hard tasks boolean_expressions, navigate, object_counting (250 items each).
Split seed 2026; stratified by (family, label): 40 dev, 100 test, 10 pilot (from the remaining items).
Families: boolean_expressions - number of operators (<=3, >3); navigate - "Always face forward" vs
instructions with turns; object_counting - the category asked about. Test ids are hashed in
sealed_test_ids.json and checked before test evaluation. Test labels are never shown to the generator.

## Models (one small pair)
Generator: Qwen/Qwen2.5-1.5B-Instruct. Target (executor): HuggingFaceTB/SmolLM2-1.7B-Instruct.
Exact hub revisions are logged in frozen_prompts.json (env). The generator only writes text; it has no tools,
no keys, no network access and no access to model settings.

## Conditions and budget
| Condition | What the generator sees | Dev evaluations | Selection |
|---|---|---|---|
| manual | - (written by the authors before any result) | 0 | fixed |
| zero_shot | task description only | 0 | first candidate of the pool, frozen |
| random | task description only | 12 (8 pool + 4 new draws) | argmax dev accuracy, ties -> earliest |
| adaptive | task description + up to 4 best earlier instructions with aggregated dev accuracy | 12 (8 pool + 2/1/1 over 3 rounds) | same rule |

Limits per task and seed: 12 generator candidates (plus at most 2 retries each for empty output), 12 x 40 = 480
dev target calls per searched condition, 120 generator new tokens, 24 target new tokens, greedy target decoding.
Replicates: generator seeds 0, 1, 2 (seed 0 primary; 1-2 measure generator variability).

## Analysis
- Paired item-level differences; 95% percentile bootstrap, 10,000 resamples, resampling items within each task
  (stratified), bootstrap seed 12345. Exact McNemar test on discordant pairs as a secondary check.
- Per-task contrasts; dev-test gap of each selected instruction; strict vs lenient parser contrasts
  (format vs accuracy); cost in generator calls/tokens, dev target calls/tokens and GPU seconds;
  tokens per extra correct test item.
- Anything decided after seeing test results is labelled exploratory.

## Fallback (decide before confirmatory analysis)
If time or GPU runs out: 2 tasks, seed 0 only, budget of 8 candidates (manual, first zero-shot,
random/adaptive with fewer rounds). Report the real scope in the abstract.

## Deviations
- 2026-12-09: the first Colab notebook cell was changed to locate the unpacked package folder (the original `%cd` path did not exist after upload). Environment only; no parameter, prompt, split or analysis step changed.
- Pilot (pilot_report.json): manual instructions 100% format-valid on the 10 pilot items per task, no parser disagreements, no leakage. No parameter was changed after the pilot.
