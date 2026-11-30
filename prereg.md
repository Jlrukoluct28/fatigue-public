# Preregistered analysis: evaluation of the fatigue formula

**Recorded on 10 November 2026 at 01:40 Moscow time, before the new experiments.** This English version preserves the previously specified hypotheses, models, and criteria. Analyses conceived after this record are exploratory and do not support confirmatory conclusions.

## 0. Information available before the analysis

- The earlier reports, scripts, logs, and aggregate metrics had already been examined. Counts from the raw NetEaseCrowd release were 6,016,319 responses, 2,413 workers, 999,799 tasks, six task types, a 32.7% error rate, and three answer classes.
- Earlier models used the 1,063 workers with at least 200 responses, accounting for 5,940,557 responses (98.7%). The threshold is retained.
- Previous analyses used a chronological 70%/30% split within every worker. Earlier summary metrics therefore included the late responses of workers now assigned to the new test set. The new test is held out from decisions under this protocol. Prior results, including the M7 response-time improvement, are treated as hypotheses.
- The bot data had previously been used to fit models. They are held out for the model-transfer check defined here.
- The earlier M3 feature included the duration of the response it was intended to predict. Here shift time is calculated through submission of task k−1.
- For the remaining external datasets, only column names and initial rows had been checked.

## 1. NetEaseCrowd data and split

- Rebuild the eligible dataset from the raw `part_*.csv` files. Split workers 60% training, 20% validation, and 20% test using `numpy.random.default_rng(20261110)`.
- Use the first 70% of each worker's responses only to estimate personal baselines. Fit coefficients using late responses of training workers, and tune hyperparameters and rank models using late responses of validation workers. Evaluate the test workers' late responses once with frozen choices and coefficients.
- Use the worker's early task-type mean, shrunk toward the task-type mean using 20 pseudocounts, as an offset. Task difficulty `task_rel` is the smoothed task error logit minus the task-type error logit. Estimate difficulty from training workers and exclude the response being scored from its own estimate.
- A gap of at least 6 hours starts a shift. A gap of at least 300 seconds counts as a break. The interval between submissions below 300 seconds serves as a response-duration proxy. The 6-hour, 300-second, 200-response, and 0.2-second thresholds are inherited and fixed. Assume UTC+8 for local time.
- Construct the state for task k from information up through the submission of task k−1. As in the earlier analysis, a gap of at least 300 seconds before task k is treated as a known break. In the strict sensitivity analysis, delay all information from that gap by one task.

## 2. Outcomes and metrics

Use log loss (primary) and AUC for `is_error`, and mean squared error for `log_rt`. Report absolute and relative loss differences against M2 on identical rows. Compute 95% intervals by bootstrapping workers with 5,000 replicates and seed 20261110.

## 3. Model inventory

All models include the worker-baseline offset and shared coefficients. Hours are used for time constants unless stated otherwise.

| ID | Model | Hyperparameter grid | Parameters beyond M0 |
| --- | --- | --- | ---: |
| M0 | Worker baseline | — | 0 plus intercept |
| M1 | Add task difficulty | — | 1 |
| M2 | M1 + log(1 + shift task count) | — | 2 |
| M3 | M1 + log(1 + shift minutes through task k−1) | — | 2 |
| M4 | M1 + original formula (Σh − κR)·f(n), with F0 = 0 and ψ = 1 | λ {0.001, 0.003, 0.01, 0.03, 0.1, 1}, N0 {0, 25, 100, 400, 1600, 6400}, κ {0, 0.1, 1, 10, 100} | 2 + 3 |
| M6 | M1 + A, F ← F·exp(−r/(τe^h)) + h | τ {0.005, 0.02, 0.05, 0.15, 0.5, 1.5, 5, 15, 50, 150, ∞} | 2 + 1 |
| M6n | A without e^h in the decay term | Same as M6 | 2 + 1 |
| M7 | M1 + practice B, P ← (P+1)·exp(−1/n_p)·exp(−r/τ_p) | n_p {3, 10, 30, 100, 300, 1000}, τ_p {0.02, 0.1, 0.3, 1, 3, 10, ∞} | 2 + 2 |
| M8 | A + B, fixing n_p and τ_p at M7 values | M6 grid for τ | 3 + 3 |
| M9 | M2 + log(1 + tasks since last gap of at least 300 s) | — | 3 |
| M10 | M2 + task-set switch indicator and log(1 + run length in task set) | — | 4 |
| M11 | M2 + time of day using 24-hour and 12-hour sine and cosine terms | — | 6 |
| M12 | M1 + accumulated work time, E ← (E + w)·exp(−r/τ_E). Here w is the previous interval capped at 300 s and r is a gap of at least 300 s. | τ_E {0.25, 1, 4, 16, 64, ∞} | 2 + 1 |
| M13 | M2 with nuisance predictors from M3, M9, M10, and M11 | — | 10 |
| M14 | M13 + fatigue term from the validation-selected model among M4, M6, and M12 | Selected model's configuration | 11 |
| AR | M1 + exponential average of prior worker residuals to benchmark serial dependence | Half-life {5, 20, 80, 320 tasks} | 2 + 1 |

Flag a parameter at the grid boundary as unidentified, excluding deliberately included infinity. Extend a grid once by two steps in the same direction and report the extension.

## 4. Hypotheses specified before the run

### Error diagnostics

- **D1.** Worker baseline and task difficulty explain little error variance. Expected AUC is about 0.67. Much of the variance reflects irreducible three-class annotation noise.
- **D2.** Within-shift error drift is small. The expected range of mean residual error by task number, shift minute, and hour of day is less than two percentage points. This is an expectation rather than a decision threshold.
- **D3.** The AR model improves error log loss by less than 0.5% versus M1. An appreciably larger AR gain than the fatigue models would indicate predictive information that the fatigue formula misses.

### Practice and alternative explanations

- **P1.** The practice effect reflects short warm-up after gaps. M9 is expected to account for at least 70% of M7's response-time improvement over M2. The residual response-time curve after a gap should be similar in the first and later runs within a shift.
- **P2.** Task-set switching contributes to the effect. M10 should significantly improve log-response-time prediction versus M2.
- **P3.** The change in task difficulty between tasks 1 and 50 is small, with absolute change in `task_rel` below 0.05, and does not explain the effect.
- **P4.** Long-term learning depends on the total number of tasks previously performed in the set. Diagnose this descriptively on training workers.

### Fatigue

- **F1.** The original M4 model does not outperform M2 on either outcome under the new split.
- **F2.** The fatigue term in M14 has a positive coefficient and improves on M13. This is the primary confirmatory check. The prior expectation is an improvement smaller than 0.5% of M13 loss or indistinguishable from zero.
- **F3.** The work-time accumulator M12 outperforms M2 for log response time. This expectation is uncertain.
- **F4.** Difficulty-dependent decay does not improve prediction (M6 versus M6n).
- **F5.** Time of day (M11) provides a significant but small improvement.

## 5. Success criteria and multiplicity

An improvement must reduce test loss relative to M2 by at least 1%, and its interval must exclude zero after accounting for the Holm adjustment to the confirmatory family. An improvement attributable to fatigue also requires a positive fatigue coefficient and a nonzero improvement of M14 over M13. Effects smaller than 1% are described as small.

For each of the two outcomes, the four confirmatory comparisons are the validation-selected model versus M2, M4 versus M2, M7 versus M2, and M14 versus M13. Use Holm adjustment across all eight comparisons. Treat other test-table rows as descriptive.

For validation selection, choose the smallest model within one bootstrap standard error of the minimum validation loss. Retain additional parameters only if the corresponding validation loss difference has an interval excluding zero. Report the number of evaluated configurations, including grid points. Do not remove outliers or change thresholds after examining the results.

## 6. External datasets

- **OSF z9wm8.** Hourly self-reported fatigue (0–100), work and lunch timing, and phone logs. Hold out one participant-day at a time and estimate participant baselines from the other days. Evaluate MAE with participant bootstrap. O0 is the participant baseline. O1 adds linear hours at work, O2 adds log(1 + hours), O3 adds the first daily rating to O1, O4 adds lunch recovery exp(−r/τ) to load with τ in {0.25, 0.5, 1, 2, 4, 8, ∞} hours, and O5 adds phone minutes in the previous hour to O3. O-H1 predicts O1 improves O0. O-H2 predicts O3 improves O1. O-H3 predicts finite-τ O4 improves on τ = ∞. Task difficulty is unavailable.
- **EEG driving (Cao et al.).** Use leave-one-participant-out evaluation of lane-departure reaction time. E0 estimates session level from the first 10% of trials, E1 adds linear minutes, E2 adds log(1 + minutes), and E3 adds 1 − exp(−t/τ) with τ in {5, 10, 20, 40, 80} minutes. E-H1 predicts that reaction time increases with time on task. The analyses compare the shapes of that increase. Breaks, task difficulty, and direct fatigue ratings are unavailable.
- **Cognitive Fatigue (Varandas).** A dataset of 10 participants with one session each and a before/after label. Report descriptive findings only.

## 7. Final Telegram-bot transfer check

Run after the NetEaseCrowd test. Freeze model choice and hyperparameters. Apply the protocol's single participant exclusion and use the recorded `day` field with a 04:00 boundary. Use the morning rating as F0 and exclude morning ratings from evaluation. Evaluate `state` on its 0–10 scale by holding out a day for each participant who has at least two days of ratings.

- **B-M2.** Participant baseline, F0 (impute a missing F0 from training days), and log(1 + completed daily tasks).
- **B-best.** Participant baseline and F0 plus frozen state features from the chosen NetEaseCrowd model. Compute time constants in hours and counts in tasks, with h = h_plan / 10. Fit only the linear scale mapping on training days. Report features omitted because they are unavailable on the bot.

Report MAE and its difference from B-M2 with participant-bootstrap 95% intervals (2,000 replicates, seed 20261110). Interpret an inconclusive result in light of the limited sample size.

## 8. Reproducibility

The full protocol is implemented by `python src/run_prereg.py` and writes results to `reports/prereg/`. It uses NumPy, pandas, SciPy, and Matplotlib. See the [stage-by-stage instructions](docs/reproducibility.md) for runs without restricted Telegram-bot inputs.
