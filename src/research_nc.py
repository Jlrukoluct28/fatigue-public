"""Evaluate a previous-response feature on a 25% sample of eligible NetEaseCrowd workers. Compare with task-count, practice and accumulated-fatigue models."""
import numpy as np
import pandas as pd
from scipy.special import expit

import experiment_neteasecrowd as nc
from experiment_modified import add_rest, design, simulate

OUT = nc.ROOT / "reports" / "research"
SHARE = 0.25
PREV = {"log_rt": dict(tau=5.0, n_p=30, tau_p=0.1), "is_error": dict(tau=0.05, n_p=10, tau_p=1.0)}
TAU_A = [0.1, 1.0, 1e9]


def anchor(df, target, binary, tau_a):
    expected = expit(df[f"off_{target}"]) if binary else df[f"off_{target}"]
    prev = (df[target] - expected).groupby(df["worker_id"]).shift()
    decay = np.where(df["is_break"], np.exp(-df["rest_h"] / tau_a), 1.0)
    return (prev * decay).fillna(0).to_numpy()


def main():
    df = nc.load()
    ws = df["worker_id"].unique()
    keep = np.random.default_rng(nc.SEED).permutation(ws)[: int(len(ws) * SHARE)]
    df = df[df["worker_id"].isin(keep)].reset_index(drop=True)
    df = add_rest(nc.add_levels(nc.add_difficulty(df)))
    print(f"{len(df)} responses, {df['worker_id'].nunique()} workers", flush=True)
    pos = df.groupby("worker_id").cumcount()
    inner = (pos < 0.8 * df["train"].groupby(df["worker_id"]).transform("sum")).to_numpy()
    ntask = np.log1p(df["n_tasks_shift"].to_numpy())
    for target, binary in (("log_rt", False), ("is_error", True)):
        ok, tr = df[target].notna().to_numpy(), df["train"].to_numpy()
        trm, tem = tr & ok, ~tr & ok
        y, off, rel = df[target].to_numpy(), df[f"off_{target}"].to_numpy(), df["task_rel"].to_numpy()
        F, P = simulate(df, **PREV[target])
        a_fit, a_val, best = trm & inner, trm & ~inner, None
        for ta in TAU_A:
            A = anchor(df, target, binary, ta)
            X = design(rel, [P, A], [P[a_fit], A[a_fit]])
            b = nc.fit_glm(X[a_fit], y[a_fit], off[a_fit], binary)
            lv = nc.loss_vec(y[a_val], nc.predict_glm(b, X[a_val], off[a_val], binary), binary).mean()
            if best is None or lv < best[0]:
                best = (lv, ta)
        A = anchor(df, target, binary, best[1])
        specs = {"M2 shift task count": [ntask], "M7 practice": [P], "M8 fatigue + practice": [F, P],
                 "M9 = M7 + prior response": [P, A], "M10 = M8 + prior response": [F, P, A]}
        uniq, idx = np.unique(df.loc[tem, "worker_id"].to_numpy(), return_inverse=True)
        cnt = np.bincount(idx)
        boot = np.random.default_rng(nc.SEED).integers(0, len(uniq), size=(nc.N_BOOT, len(uniq)))
        per_w, rows, coefs = {}, [], {}
        for name, raw in specs.items():
            X = design(rel, raw, [r[trm] for r in raw])
            b = nc.fit_glm(X[trm], y[trm], off[trm], binary)
            loss = nc.loss_vec(y[tem], nc.predict_glm(b, X[tem], off[tem], binary), binary)
            per_w[name], coefs[name] = np.bincount(idx, loss), [round(float(v), 4) for v in b]
        for name in specs:
            row = {"model": name, "loss": per_w[name].sum() / cnt.sum(), "coef": coefs[name]}
            for ref, short in (("M2 shift task count", "M2"), ("M7 practice", "M7"), ("M9 = M7 + prior response", "M9")):
                diff = per_w[name] - per_w[ref]
                bd = diff[boot].sum(1) / cnt[boot].sum(1)
                row[f"d_{short}"] = diff.sum() / cnt.sum()
                row[f"CI_{short}"] = f"[{np.quantile(bd, .025):.5f}; {np.quantile(bd, .975):.5f}]"
            rows.append(row)
        res = pd.DataFrame(rows)
        res.to_csv(OUT / f"nc_anchor_{target}.csv", index=False)
        print(f"\n=== {target}: τ_a = {best[1]:g} h")
        print(res.to_string(index=False, float_format=lambda v: f"{v:.5f}"), flush=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
