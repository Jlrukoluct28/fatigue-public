"""Plot held-out NetEaseCrowd model comparisons with worker-bootstrap confidence intervals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from prereg_core import OUT

LABEL = {"M0": "M0 worker baseline", "M1": "M1 + task difficulty", "M3": "M3 shift minutes", "M4": "M4 original formula",
         "M6": "M6 A (decay)", "M6n": "M6n A without e^h", "M7": "M7 practice B", "M8": "M8 A + B",
         "M9": "M9 tasks since break", "M10": "M10 task-set switch", "M11": "M11 time of day", "M12": "M12 work time",
         "M13": "M13 all nuisance predictors", "M14": "M14 nuisance predictors + fatigue", "X6": "X6 A without short gaps (exploratory)",
         "X7": "X7 B without short gaps (exploratory)"}


def main():
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
    for a, (tgt, title) in zip(ax, (("err", "Errors (log loss)"), ("log_rt", "Response time (MSE of log time)"))):
        t = pd.read_csv(OUT / f"test_metrics_{tgt}.csv")
        t = t[t["model"].isin(LABEL)].iloc[::-1]
        base = pd.read_csv(OUT / f"test_metrics_{tgt}.csv").set_index("model").loc["M2", "loss"]
        x, lo, hi = 100 * t["d_M2"] / base, 100 * t["ci_lo"] / base, 100 * t["ci_hi"] / base
        col = ["#888888" if (l <= 0 <= h) else ("#2a6fb0" if v < 0 else "#c0392b") for v, l, h in zip(x, lo, hi)]
        a.barh(range(len(t)), x, color=col, xerr=[x - lo, hi - x], ecolor="black", capsize=2)
        a.set_yticks(range(len(t)))
        a.set_yticklabels([LABEL[m] for m in t["model"]], fontsize=9)
        a.axvline(0, color="black", lw=0.8)
        a.axvline(-1, color="#2a6fb0", lw=0.8, ls="--")
        a.set_xlabel("Loss change versus M2 (%) with a 1% threshold")
        a.set_title(f"{title}, test: {int(t['n_workers'].iloc[0])} workers")
    fig.suptitle("Held-out workers: models versus task-count baseline M2 (gray intervals include zero)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_test_models.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
