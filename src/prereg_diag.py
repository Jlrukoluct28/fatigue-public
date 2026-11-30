"""Diagnose error drift, response tempo and task-set effects using late responses from training workers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prereg_core import OUT, SEED, expit, fit, loss, predict


def cluster_mean(df, col, by, w="w"):
    g = df.groupby([by, w], observed=True)[col].agg(["sum", "count"]).reset_index()
    out = []
    rng = np.random.default_rng(SEED)
    ws = g[w].unique()
    piv_s = g.pivot(index=w, columns=by, values="sum").reindex(ws).fillna(0).to_numpy()
    piv_c = g.pivot(index=w, columns=by, values="count").reindex(ws).fillna(0).to_numpy()
    cols = g.pivot(index=w, columns=by, values="sum").columns
    bi = rng.integers(0, len(ws), size=(300, len(ws)))
    bs = piv_s[bi].sum(1) / np.maximum(piv_c[bi].sum(1), 1)
    for j, c in enumerate(cols):
        out.append({by: c, "mean": piv_s[:, j].sum() / max(piv_c[:, j].sum(), 1), "se": bs[:, j].std(),
                    "n": int(piv_c[:, j].sum()), "workers": int((piv_c[:, j] > 0).sum())})
    return pd.DataFrame(out)


def main(df):
    OUT.mkdir(parents=True, exist_ok=True)
    d = df[(df["part"] == "train") & df["late"]].copy()
    lines = []
    for tgt, binary in (("err", True), ("log_rt", False)):
        ok = d[tgt].notna().to_numpy()
        y, off = d[tgt].to_numpy()[ok].astype(float), d[f"off_{tgt}"].to_numpy()[ok]
        X = d[["task_rel"]].to_numpy()[ok]
        b = fit(X, y, off, binary)
        p = predict(b, X, off, binary)
        r = np.full(len(d), np.nan)
        r[ok] = y - p
        d[f"res_{tgt}"] = r
        cap_mean = d.loc[ok].groupby("cap")[tgt].transform("mean").to_numpy()
        l_const = loss(y, np.full(len(y), y.mean()), binary).mean()
        l_cap = loss(y, cap_mean, binary).mean()
        l_m0 = loss(y, expit(off) if binary else off, binary).mean()
        l_m1 = loss(y, p, binary).mean()
        lines.append(f"[{tgt}] loss: intercept {l_const:.5f}; task type {l_cap:.5f}; M0 worker baseline {l_m0:.5f}; "
                     f"M1 + task difficulty {l_m1:.5f}; relative loss reduction of M1: {100 * (1 - l_m1 / l_const):.2f} %")
        if binary:
            ent = -(p * np.log(p) + (1 - p) * np.log(1 - p)).mean()
            lines.append(f"[{tgt}] mean M1 prediction entropy {ent:.5f} (calibration: loss {l_m1:.5f}); "
                         f"variance of y {y.var():.4f}, prediction variance {p.var():.4f} ({100 * p.var() / y.var():.1f} %)")
    bins_n = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 20000]
    bins_m = [-1, 0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 3000]
    d["b_n"] = pd.cut(d["n_shift"], bins_n)
    d["b_min"] = pd.cut(d["min_shift_prev"], bins_m)
    d["b_hour"] = np.floor(d["hour"]).astype(int)
    d["b_run"] = pd.cut(d["n_run"], bins_n)
    d["b_tsr"] = pd.cut(d["n_tset_run"], bins_n)
    d["b_life"] = pd.cut(d["n_tset_life"], [-1, 0, 10, 30, 100, 300, 1000, 3000, 10000, 100000])
    d["first_run"] = np.where(d["run_in_shift"] == 1, "first run in shift", "runs after a break")
    tabs = {}
    for by in ("b_n", "b_min", "b_hour", "b_run", "b_tsr", "b_life"):
        for tgt in ("err", "log_rt"):
            t = cluster_mean(d[d[f"res_{tgt}"].notna()], f"res_{tgt}", by)
            t.insert(0, "target", tgt)
            t.insert(1, "by", by)
            t = t.rename(columns={by: "bin"})
            tabs[(by, tgt)] = t
    comp = cluster_mean(d, "task_rel", "b_n")
    comp.insert(0, "target", "task_rel"); comp.insert(1, "by", "b_n"); comp = comp.rename(columns={"b_n": "bin"})
    tabs[("b_n", "task_rel")] = comp
    for fr, sub in d.groupby("first_run"):
        t = cluster_mean(sub[sub["res_log_rt"].notna()], "res_log_rt", "b_run")
        t.insert(0, "target", "log_rt"); t.insert(1, "by", f"b_run | {fr}"); t = t.rename(columns={"b_run": "bin"})
        tabs[("b_run", fr)] = t
    sw = d[d["res_log_rt"].notna()].groupby("switch")["res_log_rt"].agg(["mean", "count"])
    lines.append("task-set switch (log_rt residual): " + sw.to_string().replace("\n", " | "))
    sw = d.groupby("switch")["res_err"].agg(["mean", "count"])
    lines.append("task-set switch (is_error residual): " + sw.to_string().replace("\n", " | "))
    allt = pd.concat(tabs.values(), ignore_index=True)
    allt["bin"] = allt["bin"].astype(str)
    allt.to_csv(OUT / "diag_curves.csv", index=False)
    for by in ("b_n", "b_min", "b_hour"):
        for tgt in ("err", "log_rt"):
            t = tabs[(by, tgt)]
            t = t[t["workers"] >= 30]
            lines.append(f"range of {tgt} residuals by {by} (bins with at least 30 workers): "
                         f"{t['mean'].min():+.4f} .. {t['mean'].max():+.4f}")
    for tgt in ("err", "log_rt"):
        s = d[d[f"res_{tgt}"].notna()]
        tot = s[f"res_{tgt}"].var()
        sm = s.groupby("shift")[f"res_{tgt}"].transform("mean")
        cnt = s.groupby("shift")[f"res_{tgt}"].transform("size")
        within = ((s[f"res_{tgt}"] - sm) ** 2).sum() / (len(s) - s["shift"].nunique())
        between_true = max(0.0, tot - within)
        lines.append(f"[{tgt}] M1 residual variance: total {tot:.4f}; between shifts (after removing noise) {between_true:.5f} "
                     f"({100 * between_true / tot:.2f} %); within shifts {within:.4f}")
    (OUT / "diag_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)

    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for i, tgt in enumerate(("err", "log_rt")):
        for j, (by, xl) in enumerate((("b_n", "task number in shift"), ("b_min", "minutes into shift"), ("b_hour", "hour of day (UTC+8)"))):
            t = tabs[(by, tgt)]
            t = t[t["workers"] >= 30]
            x = np.arange(len(t))
            ax[i, j].errorbar(x, t["mean"], 1.96 * t["se"], marker="o", color="#2a6fb0", capsize=2)
            ax[i, j].axhline(0, color="gray", lw=0.8)
            ax[i, j].set_xticks(x)
            ax[i, j].set_xticklabels(t["bin"].astype(str), rotation=60, ha="right", fontsize=7)
            ax[i, j].set_xlabel(xl)
            ax[i, j].set_ylabel("residual: " + ("error rate" if tgt == "err" else "log response time"))
    fig.suptitle("Drift after adjusting for worker baseline and difficulty (late training responses; 95% worker-bootstrap intervals)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_diag_drift.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for fr, c in (("first run in shift", "#2a6fb0"), ("runs after a break", "#d1702a")):
        t = tabs[("b_run", fr)]
        t = t[t["workers"] >= 30]
        ax[0].errorbar(np.arange(len(t)), t["mean"], 1.96 * t["se"], marker="o", capsize=2, label=fr, color=c)
        ax[0].set_xticks(np.arange(len(t)))
        ax[0].set_xticklabels(t["bin"].astype(str), rotation=60, ha="right", fontsize=7)
    ax[0].legend(); ax[0].set_xlabel("task number after a break of at least 5 min"); ax[0].set_ylabel("log response time residual")
    for k, (by, xl) in enumerate((("b_tsr", "consecutive task number in the same set"), ("b_life", "previous tasks in this set across all days")), 1):
        t = tabs[(by, "log_rt")]
        t = t[t["workers"] >= 30]
        ax[k].errorbar(np.arange(len(t)), t["mean"], 1.96 * t["se"], marker="o", capsize=2, color="#2a6fb0")
        ax[k].set_xticks(np.arange(len(t)))
        ax[k].set_xticklabels(t["bin"].astype(str), rotation=60, ha="right", fontsize=7)
        ax[k].set_xlabel(xl)
    for a in ax:
        a.axhline(0, color="gray", lw=0.8)
    fig.suptitle("Potential drivers of practice effects: warm-up, task-set switching, and long-term learning")
    fig.tight_layout()
    fig.savefig(OUT / "fig_diag_practice.png", dpi=130)
    plt.close(fig)
