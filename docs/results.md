# Results

The study compares the proposed dynamic fatigue score with baselines on both self-reported fatigue and behavioral outcomes. Errors and response times are indirect outcomes. Negative changes in loss or mean absolute error (MAE) favor the model over the stated reference.

## Model specification

For worker *j* at time *t*, the original score combines accumulated task difficulty, rest, morning fatigue, and a sleep adjustment.

```text
F_j(t) = [(sum_i h_ij - R_j) · f(n) + F0_j] / ψ_j
f(n)   = L / [1 + exp(-λ · (n - N0_j))]
R_j    = sum_k exp(-h_before,k) · rest_k
```

Here *n* is the number of completed tasks, *h* is difficulty, and the rest sum uses the difficulty of the task preceding each break. For the bot, difficulty is rated before the task and divided by 10. The morning rating supplies *F0*. The NetEaseCrowd experiments use behavioral outcomes and set *F0* to zero and *ψ* to one because these quantities are unavailable there. The fitted variants estimate a coefficient for the rest term.

## Original model and first modifications

In the original experiments, the fatigue formula did not reliably outperform simple baselines. Removing the rest term or the sigmoid had little effect. In NetEaseCrowd, task difficulty improved the prediction of errors. Adding the practice term (M7) improved log-response-time MSE by approximately 2% relative to the shift task-count baseline (M2) in this first comparison.

![Early NetEaseCrowd comparisons for errors and response time](../figures/neteasecrowd-baselines.svg)

Sources: [error metrics](../reports/neteasecrowd/metrics_is_error.csv), [response-time metrics](../reports/neteasecrowd/metrics_log_rt.csv), and [modified response-time models](../reports/neteasecrowd/metrics_modified_log_rt.csv).

## Exploratory analysis on Telegram-bot ratings

Without intermediate ratings, the simple cumulative-load model N1 adds difficulty multiplied by task duration to the morning fatigue rating. No alternative without a previous-rating feature reliably improved on N1. V10 adds a decaying correction from the latest available rating and a short-lived load term to the cumulative model.

```text
V10 = participant baseline + b · morning fatigue
      + ρ · (last rating - center) · exp(-time since rating / τ_a)
      + γ_s · cumulative load + γ_a · acute load
```

Cumulative load is the sum of difficulty multiplied by elapsed task time. Acute load approaches the current task's difficulty while work is in progress and decays toward zero during gaps. The last-rating term uses only a rating available before the prediction time.

| Evaluation | Sample | V10 ΔMAE versus B1 | V10 ΔMAE versus N1 |
| --- | --- | ---: | ---: |
| New day for a known participant | 14 participants, 232 ratings | −0.260 [−0.436, −0.089] | −0.183 [−0.321, −0.039] |
| New participant | 16 participants, 234 ratings | −0.369 [−0.545, −0.183] | −0.432 [−0.622, −0.251] |

The table shows unadjusted 95% participant-bootstrap intervals. After adjustment for ten variants, the V10 versus N1 interval includes zero on held-out days [−0.365, +0.025] and remains below zero on held-out participants [−0.693, −0.173]. Within-day R², computed against variation around the observed daily mean, was −0.248 for held-out days and −0.311 for held-out participants. Some ratings around tasks were entered retrospectively.

![Exploratory Telegram-bot model comparisons against morning fatigue](../figures/bot-model-comparison.svg)

The M9 model in the separate NetEaseCrowd exploratory run uses the previous response. On a 265-worker subsample, it reduced response-time MSE by about 10% versus M7 and improved error log loss by 0.0017 (95% interval [−0.0027, −0.0009]). Serial dependence or similarity between consecutive tasks can contribute to this result. The exploratory model IDs M9 and M10 refer to different models from the same IDs in the protocol.

Sources: [bot model comparison](../reports/research/log.csv), [NetEaseCrowd error comparison](../reports/research/nc_anchor_is_error.csv), and [NetEaseCrowd response-time comparison](../reports/research/nc_anchor_log_rt.csv).

## Evaluation under the analysis protocol

The held-out NetEaseCrowd test used 213 workers. Neither the original model nor a modified fatigue model met the protocol's criterion for an improvement attributable to fatigue. No model reliably improved error log loss versus M2. M7 and M8 reduced log-response-time MSE by about 5%, and the diagnostic analyses linked the M7 improvement to autocorrelation in recent response times. The separate transfer check on 13 Telegram-bot participants did not show a reliable improvement.

![Held-out NetEaseCrowd model comparisons against shift task count](../figures/neteasecrowd-held-out.svg)

In the OSF dataset, the estimated association was about 3 points per hour of work on the 0–100 scale. The first rating of the day carried additional information after accounting for participant baseline. Lunch-break recovery was not supported. The EEG time-on-task models did not improve on an early-session reaction-time baseline.

Sources: [confirmatory comparisons](../reports/prereg/test_confirmatory.csv), [test error metrics](../reports/prereg/test_metrics_err.csv), [test response-time metrics](../reports/prereg/test_metrics_log_rt.csv), [bot transfer results](../reports/prereg/bot_final.csv), [OSF results](../reports/prereg/osf_metrics.csv), and [EEG results](../reports/prereg/eeg_metrics.csv).
