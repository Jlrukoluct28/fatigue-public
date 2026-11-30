# A Dynamic Model of Worker Fatigue and Recovery for Task Assignment

This repository accompanies the manuscript *A Dynamic Model of Worker Fatigue and Recovery for Task Assignment*. It contains the analysis code, evaluation protocol, and aggregate results used to examine whether a dynamic fatigue score improves on simple baselines.

## What we found

- The original fatigue formula did not reliably outperform the task-count baseline on held-out NetEaseCrowd workers. NetEaseCrowd measures errors and response times, which are indirect indicators of fatigue.
- In an exploratory analysis of Telegram-bot self-ratings, updating the estimate from the latest rating improved accuracy. After adjusting for the ten variants evaluated, the comparison with the cumulative-load model remained significant for held-out participants. The model requires earlier ratings during use.
- In the OSF data, self-reported fatigue increased by about three points per hour of work on a 0–100 scale. The analyses did not establish a reliable recovery effect during breaks.

## Start here

| I want to… | Go to |
| --- | --- |
| View the main results and figures | [Results](docs/results.md) |
| Learn what each dataset measures | [Data and access](docs/data.md) |
| Run the analyses or regenerate the figures | [Reproducibility](docs/reproducibility.md) |
| Read the planned models and evaluation criteria | [Analysis protocol](prereg.md) |

The aggregate tables are in [reports/](reports/), the figures are in [figures/](figures/), and the analysis scripts are in [src/](src/). The three included figures can be regenerated from the supplied tables with Python alone.

```bash
python src/plot_public_results.py
```

The record-level Telegram-bot data are restricted. The repository provides the analysis code and aggregate results for that dataset. The [data guide](docs/data.md) links to the external datasets used in the other analyses.
