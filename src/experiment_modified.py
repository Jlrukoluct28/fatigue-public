"""Evaluate fatigue decay (A) and practice (B) using the original NetEaseCrowd split. Short gaps include the current response time, so apply them only after recording the current task state."""
import math
from itertools import product

import numpy as np
import pandas as pd

from experiment_neteasecrowd import (OUT, SEED, N_BOOT, add_difficulty, add_levels, auc, fatigue, fit_glm,
                                     load, loss_vec, predict_glm, standardize)

GRID = {"tau": [0.02, 0.05, 0.15, 0.5, 1.5, 5.0], "n_p": [10, 30, 100, 300], "tau_p": [0.1, 1.0]}
GRID_SHARE = 0.25
BREAK_S = 300


def add_rest(df):
    gap = df.groupby("worker_id")["timestamp"].diff().dt.total_seconds()
    work = gap.where(gap < 300).groupby(df["capability"]).transform("median")
    df["rest_h"] = ((gap - work).clip(lower=0) / 3600).fillna(0)
    df["h_prev"] = df.groupby("worker_id")["h"].shift().fillna(0)
    df["first"] = gap.isna()
    df["is_break"] = (gap >= BREAK_S).fillna(False)
    return df


def simulate(d, tau=None, n_p=None, tau_p=None, use_h=True):
    """Compute each state before the current task. Only a long gap is applied before recording the state. A short gap is applied afterward because it contains the current response time."""
    rest, hp, first, brk = d["rest_h"].tolist(), d["h_prev"].tolist(), d["first"].tolist(), d["is_break"].tolist()
    n = len(rest)
    F_out, P_out = [0.0] * n, [0.0] * n
    F = P = 0.0
    ep = math.exp(-1 / n_p) if n_p else 0.0

    def decay(F, P, r, h_before):
        if r <= 0:
            return F, P
        if tau is not None:
            F *= math.exp(-r / (tau * math.exp(h_before) if use_h else tau))
        if n_p is not None:
            P *= math.exp(-r / tau_p)
        return F, P

    for i in range(n):
        if first[i]:
            F = P = 0.0
        else:
            F += hp[i]  # Add the completed previous task.
            P = (P + 1) * ep
            if brk[i]:
                F, P = decay(F, P, rest[i], hp[i])
        F_out[i], P_out[i] = F, P
        if not first[i] and not brk[i]:
            F, P = decay(F, P, rest[i], hp[i])
    return np.array(F_out), np.array(P_out)


def raw_features(d, cfg):
    """Compute states on the complete sequence to preserve gaps."""
    raw = []
    if cfg.get("orig"):
        raw.append(fatigue(d, cfg["lam"], cfg["n0"], cfg["kappa"]))
    if cfg.get("n_tasks"):
        raw.append(np.log1p(d["n_tasks_shift"].to_numpy()))
    if "tau" in cfg or "n_p" in cfg:
        F, P = simulate(d, cfg.get("tau"), cfg.get("n_p"), cfg.get("tau_p"), cfg.get("use_h", True))
        if "tau" in cfg:
            raw.append(F)
        if "n_p" in cfg:
            raw.append(P)
    return raw


def design(task_rel, raw, ref):
    return np.column_stack([task_rel] + [standardize(x, r) for x, r in zip(raw, ref)])


def choose(tr, target, binary, configs):
    rng = np.random.default_rng(SEED)
    ws = tr["worker_id"].unique()
    sub = tr[tr["worker_id"].isin(rng.permutation(ws)[: int(len(ws) * GRID_SHARE)])]
    inner = (sub.groupby("worker_id").cumcount() < 0.8 * sub.groupby("worker_id")["worker_id"].transform("size")).to_numpy()
    ok = sub[target].notna().to_numpy()
    a, v = inner & ok, ~inner & ok
    y, off, tr_rel = sub[target].to_numpy(), sub[f"off_{target}"].to_numpy(), sub["task_rel"].to_numpy()
    best = None
    for cfg in configs:
        raw = raw_features(sub, cfg)
        X = design(tr_rel, raw, [r[a] for r in raw])
        b = fit_glm(X[a], y[a], off[a], binary)
        lv = loss_vec(y[v], predict_glm(b, X[v], off[v], binary), binary).mean()
        if best is None or lv < best[0]:
            best = (lv, cfg)
    return best[1]


def run_target(df, target, binary, orig_params):
    tr_full = df[df["train"]]
    grid_A = [{"tau": t} for t in GRID["tau"]]
    grid_Anoh = [{"tau": t, "use_h": False} for t in GRID["tau"]]
    grid_B = [{"n_p": n, "tau_p": tp} for n, tp in product(GRID["n_p"], GRID["tau_p"])]
    grid_AB = [{"tau": t, "n_p": n, "tau_p": tp} for t, n, tp in product(GRID["tau"], GRID["n_p"], GRID["tau_p"])]
    specs = {
        "M1 + task difficulty": {},
        "M2 + shift task count": {"n_tasks": True},
        "M4 original formula": {"orig": True, **orig_params},
        "M6 A decay": choose(tr_full, target, binary, grid_A),
        "M6_noh (τ without h)": choose(tr_full, target, binary, grid_Anoh),
        "M7 B practice only": choose(tr_full, target, binary, grid_B),
        "M8 A + B": choose(tr_full, target, binary, grid_AB),
    }
    ok = df[target].notna().to_numpy()
    trm, tem = df["train"].to_numpy() & ok, ~df["train"].to_numpy() & ok
    y, off, rel = df[target].to_numpy(), df[f"off_{target}"].to_numpy(), df["task_rel"].to_numpy()
    preds, coefs = {}, {}
    for name, cfg in specs.items():
        raw = raw_features(df, cfg)
        X = design(rel, raw, [r[trm] for r in raw])
        b = fit_glm(X[trm], y[trm], off[trm], binary)
        preds[name] = predict_glm(b, X[tem], off[tem], binary)
        coefs[name] = {"coef": [round(float(v), 4) for v in b], **cfg}
        print(f"  {name}: {coefs[name]}", flush=True)

    te = df[tem]
    y_te = te[target].to_numpy()
    losses = {m: loss_vec(y_te, p, binary) for m, p in preds.items()}
    uniq, idx = np.unique(te["worker_id"].to_numpy(), return_inverse=True)
    per_w = {m: np.bincount(idx, l) for m, l in losses.items()}
    cnt = np.bincount(idx)
    boot = np.random.default_rng(SEED).integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    rows = []
    for m in preds:
        row = {"model": m, "loss": losses[m].mean()}
        if binary:
            row["AUC"] = auc(y_te, preds[m])
        for ref, short in (("M2 + shift task count", "M2"), ("M4 original formula", "M4")):
            diff = per_w[m] - per_w[ref]
            bd = diff[boot].sum(1) / cnt[boot].sum(1)
            row[f"Δ vs {short}"] = diff.sum() / cnt.sum()
            row[f"CI {short}"] = f"[{np.quantile(bd, .025):.2e}, {np.quantile(bd, .975):.2e}]"
        rows.append(row)
    out = te[["worker_id", "shift_id", "n_tasks_shift", target]].copy()
    for m in ("M1 + task difficulty", "M2 + shift task count", "M4 original formula", "M6 A decay", "M8 A + B"):
        out[m] = preds[m]
    return pd.DataFrame(rows), coefs, out


def main():
    df = add_rest(add_levels(add_difficulty(load())))
    print(f"{len(df)} responses, {df['worker_id'].nunique()} workers", flush=True)
    pd.set_option("display.width", 250)
    for target, binary in (("is_error", True), ("log_rt", False)):
        prev = pd.read_csv(OUT / f"params_{target}.csv")
        p = prev[prev["model"] == "M4 formula"].iloc[0]
        orig = {"lam": float(p["lam"]), "n0": float(p["n0"]), "kappa": float(p["kappa"])}
        print(f"\n=== {target}: grid search", flush=True)
        metrics, coefs, out = run_target(df, target, binary, orig)
        metrics.to_csv(OUT / f"metrics_modified_{target}.csv", index=False)
        pd.DataFrame([{"model": k, **v} for k, v in coefs.items()]).to_csv(OUT / f"params_modified_{target}.csv", index=False)
        out.to_csv(OUT / f"predictions_modified_{target}.csv.gz", index=False)
        print(metrics.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
