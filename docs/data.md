# Data and access

| Dataset | What it measures | Role in the analysis |
| --- | --- | --- |
| NetEaseCrowd | Correctness and submission times from a crowdsourcing platform. The raw release contains 6,016,319 responses from 2,413 workers. | Main behavioral benchmark. The analysis includes 1,063 workers with at least 200 responses and uses errors and log response time as indirect outcomes. |
| Telegram bot | Repeated self-reported fatigue on a 0–10 scale, morning ratings, task difficulty and duration, breaks, and sleep. Of 19 enrolled participants, 16 contributed data. | Direct comparison with fatigue ratings. The exploratory leave-one-day-out analysis evaluates 14 participants, the leave-one-person-out analysis evaluates 16, and the protocol's separate transfer check evaluates 13. |
| OSF z9wm8 | Hourly self-reported fatigue on a 0–100 scale, working hours, lunch breaks, and phone-use logs. | Tests associations with time at work and the first rating of the day, and checks for recovery during lunch. |
| EEG driving | Reaction time to lane departures in sustained driving sessions. | Tests whether reaction time changes with time on task. |
| Cognitive Fatigue | A small before/after dataset. | Descriptive summary only. |

## Obtain the external data

1. Download the CSV partitions from the [NetEaseCrowd release](https://github.com/fuxiAIlab/NetEaseCrowd-Dataset). Save the partitions as `data/raw/neteasecrowd/part_1.csv`, `part_2.csv`, and so on. The upstream names are `NetEaseCrowd_part_1.csv` and so on. Keep the contents and column names unchanged.
2. Obtain `selfreportData.txt`, `appData.csv`, and `loggingData.txt` from the [OSF project](https://osf.io/z9wm8/) associated with [the source study](https://doi.org/10.1098/RSOS.201915) and place them in `data/raw/osf_z9wm8/`.
3. To extract reaction times from the [EEG driving dataset](https://figshare.com/articles/dataset/Multi-channel_EEG_recordings_during_a_sustained-attention_driving_task_preprocessed_dataset_/7666055/3), run `python src/fetch_eeg_events.py`. It writes `data/interim/eeg_driving_trials.csv` and requires network access.
4. For the descriptive [Cognitive Fatigue dataset](https://figshare.com/articles/dataset/Cognitive_Fatigue/28188143), place the `D2_S*_PB_description.json` files in `data/raw/cognitive_fatigue/`. This step is optional for the primary analyses.

Obtain external files under the terms stated by the dataset providers. This repository does not redistribute external data.

## Restricted Telegram-bot data

The Telegram-bot inputs and individual observations are restricted. The inputs expected by the scripts are `days.csv`, `tasks.csv`, `breaks.csv`, and `observations.csv` under `data/raw/bot/`. The published bot tables report group-level metrics, confidence intervals, and counts. Access decisions for record-level data rest with the study authors.
