# Reproduce the results

Run commands from the repository root. Use Python 3.10 or later. The bundled summaries let you inspect the results and generate figures before downloading any external data.

## Generate figures from the included tables

```bash
python src/plot_public_results.py
```

This uses the Python standard library and writes three SVGs to `figures/`. The plots show changes relative to the named baseline. Negative values mean lower loss.

## Install the analysis dependencies

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

## NetEaseCrowd

Put the CSV partitions in the layout shown in the [data guide](data.md). The first two experiment scripts use a chronological split within each eligible worker. The last command is the exploratory previous-response analysis on a 25% worker sample.

```bash
python src/build_final_dataset.py
python src/experiment_neteasecrowd.py
python src/experiment_modified.py
python src/research_nc.py
```

These commands write to `data/processed/`, `reports/neteasecrowd/`, and `reports/research/`. Run the first experiment before the modified one so that the modified experiment can read the original fitted parameters.

For the evaluation on held-out workers, run the following stages in order. Validation writes the frozen configuration consumed by the test stage. It is also included at `reports/prereg/frozen.json` for rerunning the test without another grid search. The frozen file retains the original Python JSON convention of representing no decay as `Infinity`. Evaluation on the full raw dataset can be resource-intensive.

```bash
python src/run_prereg.py diag val
python src/run_prereg.py test
```

The results are written to `reports/prereg/`. See the [analysis protocol](../prereg.md) for the split, bootstrap, and confirmatory comparisons. To run the auxiliary analyses after staging the OSF data and the optional Cognitive Fatigue files, use the following commands. The shared runner still builds or loads NetEaseCrowd data.

```bash
python src/fetch_eeg_events.py
python src/run_prereg.py other
```

## Telegram-bot analysis with authorized data

These commands require restricted files and are provided for readers with authorized access. The final transfer check also requires `frozen.json` from the NetEaseCrowd protocol.

```bash
python src/bot_features.py
python src/experiment_bot.py
python src/research_bot.py base V1 V2 V3 V4 V5 V6 V7 V8 V9 V10 AR
python src/run_prereg.py bot
```

The analysis scripts can produce row-level intermediates, predictions, and logs. Keep reruns in a separate local working copy, especially when using restricted data. The public tables in this repository contain aggregate results.
