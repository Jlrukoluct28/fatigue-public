"""Compare the original fatigue formula with task-count and other baselines. Fit on each worker's first 70% of responses and evaluate on the remaining 30%. Evaluate response errors and log response time separately."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "fatigue_dataset.csv.gz"
OUT = ROOT / "reports" / "neteasecrowd"
MIN_TASKS = 200
TRAIN_SHARE = 0.7
WORKER_PRIOR, LEVEL_PRIOR = 20, 20
GRID = {"lam": [0.002, 0.005, 0.01, 0.03, 0.1], "n0": [0, 50, 100, 200, 400, 800], "kappa": [0, 0.1, 1, 10]}
GRID_ROWS = 1_500_000
SLIDE = {"lam": 0.01, "n0": 200}
N_BOOT = 500
SEED = 0
EPS = 1e-3


def load():
    cols = ["worker_id", "shift_id", "timestamp", "capability", "task_err", "n_tasks_shift",
            "rest_s", "is_correct", "rt_s", "n_tasks_worker"]
    df = pd.read_csv(DATA, usecols=cols, na_values="NULL", parse_dates=["timestamp"])
    df = df[df["n_tasks_worker"] >= MIN_TASKS].sort_values(["worker_id", "timestamp"], kind="stable")
    df = df.reset_index(drop=True)
    pos = df.groupby("worker_id").cumcount()
    df["train"] = pos < TRAIN_SHARE * df["n_tasks_worker"]
    df["is_error"] = 1 - df["is_correct"]
    df["log_rt"] = np.log(df["rt_s"].clip(lower=0.2))
    t0 = df.groupby("shift_id")["timestamp"].transform("min")
    df["minutes_in_shift"] = (df["timestamp"] - t0).dt.total_seconds() / 60
    return df


def add_difficulty(df):
    """Combine task and worker error rates on the logit scale. Estimate worker and task-type rates from training data with cross-fitting."""
    tr = df["train"]
    e_c = df[tr].groupby("capability")["is_error"].mean()
    df["e_c"] = df["capability"].map(e_c)
    key = ["worker_id", "capability"]
    s_tr = df[tr].groupby(key)["is_error"].agg(["sum", "count"])
    full = s_tr.reindex(pd.MultiIndex.from_frame(df[key])).fillna(0).to_numpy()
    fold = (df.index.to_numpy() % 5)  # Exclude the current task fold when estimating the training worker level.
    df["_fold"] = fold
    s_f = df[tr].groupby(key + ["_fold"])["is_error"].agg(["sum", "count"])
    own = s_f.reindex(pd.MultiIndex.from_frame(df[key + ["_fold"]])).fillna(0).to_numpy()
    own[~tr.to_numpy()] = 0
    errs, n = full[:, 0] - own[:, 0], full[:, 1] - own[:, 1]
    df["e_j"] = (errs + WORKER_PRIOR * df["e_c"]) / (n + WORKER_PRIOR)
    z = logit(df["task_err"].clip(EPS, 1 - EPS)) + logit(df["e_j"].clip(EPS, 1 - EPS)) - logit(df["e_c"])
    df["h"] = expit(z)
    df["task_rel"] = logit(df["task_err"].clip(EPS, 1 - EPS)) - logit(df["e_c"])
    df["cum_h"] = df.groupby("shift_id")["h"].cumsum()
    h_prev = df.groupby("shift_id")["h"].shift()
    df["rec_h"] = (np.exp(-h_prev) * df["rest_s"] / 3600).fillna(0)
    df["R_h"] = df.groupby("shift_id")["rec_h"].cumsum()
    return df.drop(columns=["_fold"])


def add_levels(df):
    """Estimate worker-by-task-type baselines from training responses and shrink them toward the task-type mean."""
    tr = df["train"]
    key = ["worker_id", "capability"]
    df["_fold"] = df.index.to_numpy() % 5
    for target, link in (("is_error", "logit"), ("log_rt", "identity")):
        base = df[tr].groupby("capability")[target].mean()
        s = df[tr].groupby(key)[target].agg(["sum", "count"])
        s = s.reindex(pd.MultiIndex.from_frame(df[key])).fillna(0).to_numpy()
        own = df[tr].groupby(key + ["_fold"])[target].agg(["sum", "count"])
        own = own.reindex(pd.MultiIndex.from_frame(df[key + ["_fold"]])).fillna(0).to_numpy()
        own[~tr.to_numpy()] = 0
        s = s - own
        lvl = (s[:, 0] + LEVEL_PRIOR * df["capability"].map(base).to_numpy()) / (s[:, 1] + LEVEL_PRIOR)
        df[f"off_{target}"] = logit(np.clip(lvl, EPS, 1 - EPS)) if link == "logit" else lvl
    return df.drop(columns=["_fold"])


def fatigue(df, lam, n0, kappa, use_f=True):
    f = expit(lam * (df["n_tasks_shift"].to_numpy() - n0)) if use_f else 1.0
    return (df["cum_h"].to_numpy() - kappa * df["R_h"].to_numpy()) * f


def fit_glm(X, y, off, binary, iters=10):
    X1 = np.column_stack([np.ones(len(y)), X])
    if not binary:
        return np.linalg.lstsq(X1, y - off, rcond=None)[0]
    b = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = expit(off + X1 @ b)
        w = p * (1 - p)
        b += np.linalg.solve(X1.T @ (X1 * w[:, None]) + 1e-6 * np.eye(len(b)), X1.T @ (y - p))
    return b


def predict_glm(b, X, off, binary):
    eta = off + np.column_stack([np.ones(len(X)), X]) @ b
    return expit(eta) if binary else eta


def standardize(x, ref):
    m, s = ref.mean(), ref.std() or 1.0
    return (x - m) / s


def loss_vec(y, p, binary):
    if binary:
        p = np.clip(p, EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (y - p) ** 2


def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def grid_search(d, target, binary, use_R=True, use_f=True):
    """Select formula parameters on the last 20% of the training segment."""
    rng = np.random.default_rng(SEED)
    workers = d["worker_id"].unique()
    sub = d[d["worker_id"].isin(rng.permutation(workers)[: max(50, int(len(workers) * GRID_ROWS / len(d)))])]
    inner = sub.groupby("worker_id").cumcount() < 0.8 * sub.groupby("worker_id")["worker_id"].transform("size")
    a, v = sub[inner], sub[~inner]
    best = None
    kappas = GRID["kappa"] if use_R else [0]
    lams = GRID["lam"] if use_f else [0.0]
    n0s = GRID["n0"] if use_f else [0]
    for lam in lams:
        for n0 in n0s:
            for kappa in kappas:
                fa, fv = fatigue(a, lam, n0, kappa, use_f), fatigue(v, lam, n0, kappa, use_f)
                Xa = np.column_stack([a["task_rel"], standardize(fa, fa)])
                Xv = np.column_stack([v["task_rel"], standardize(fv, fa)])
                b = fit_glm(Xa, a[target].to_numpy(), a[f"off_{target}"].to_numpy(), binary)
                lv = loss_vec(v[target].to_numpy(), predict_glm(b, Xv, v[f"off_{target}"].to_numpy(), binary), binary).mean()
                if best is None or lv < best[0]:
                    best = (lv, lam, n0, kappa)
    return {"lam": best[1], "n0": best[2], "kappa": best[3]}


def run_target(df, target, binary):
    d = df if binary else df[df[target].notna()]
    tr, te = d[d["train"]], d[~d["train"]]
    y_tr, y_te = tr[target].to_numpy(), te[target].to_numpy()
    o_tr, o_te = tr[f"off_{target}"].to_numpy(), te[f"off_{target}"].to_numpy()

    def feats(part, name, prm=None):
        cols = [part["task_rel"].to_numpy()]
        if name == "M0":
            return np.empty((len(part), 0))
        if name == "M2":
            cols.append(np.log1p(part["n_tasks_shift"].to_numpy()))
        elif name == "M3":
            cols.append(np.log1p(part["minutes_in_shift"].to_numpy()))
        elif prm is not None:
            use_f = prm.get("use_f", True)
            ref = fatigue(tr, prm["lam"], prm["n0"], prm["kappa"], use_f)
            cols.append(standardize(fatigue(part, prm["lam"], prm["n0"], prm["kappa"], use_f), ref))
        return np.column_stack(cols)

    specs = {
        "M0 worker baseline": ("M0", None),
        "M1 + task difficulty": ("M1", None),
        "M2 + shift task count": ("M2", None),
        "M3 + shift minutes": ("M3", None),
        "M4_slide (rest in minutes)": ("F", {**SLIDE, "kappa": 60.0}),
        "M4_slide (rest in hours)": ("F", {**SLIDE, "kappa": 1.0}),
        "M4 formula": ("F", grid_search(tr, target, binary)),
        "M4_noR": ("F", grid_search(tr, target, binary, use_R=False)),
        "M4_nof": ("F", {**grid_search(tr, target, binary, use_f=False), "use_f": False}),
    }
    preds, coefs = {}, {}
    for name, (kind, prm) in specs.items():
        Xtr, Xte = feats(tr, kind, prm), feats(te, kind, prm)
        b = fit_glm(Xtr, y_tr, o_tr, binary)
        preds[name] = predict_glm(b, Xte, o_te, binary)
        coefs[name] = {"coef": list(np.round(b, 4)), **(prm or {})}
        if name == "M4 formula":
            m4 = (Xtr, Xte, b)

    Xtr, Xte, b = m4
    preds["M5 formula + worker-specific slope"], tau = personal_slope(tr, te, Xtr, Xte, b, y_tr, o_tr, o_te, binary)
    coefs["M5 formula + worker-specific slope"] = {"tau": tau}

    rows, losses = [], {m: loss_vec(y_te, p, binary) for m, p in preds.items()}
    wid = te["worker_id"].to_numpy()
    uniq, idx = np.unique(wid, return_inverse=True)
    per_w = {m: np.bincount(idx, l) for m, l in losses.items()}
    cnt = np.bincount(idx)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    for m in preds:
        row = {"model": m, "loss": losses[m].mean()}
        if binary:
            row["AUC"] = auc(y_te, preds[m])
        for ref in ("M1 + task difficulty", "M2 + shift task count"):
            diff = per_w[m] - per_w[ref]
            bd = diff[boot].sum(1) / cnt[boot].sum(1)
            row[f"Δ vs {ref[:2]}"] = diff.sum() / cnt.sum()
            row[f"CI {ref[:2]}"] = f"[{np.quantile(bd, .025):.2e}, {np.quantile(bd, .975):.2e}]"
        rows.append(row)
    out = te[["worker_id", "shift_id", "n_tasks_shift", "minutes_in_shift", target, "h"]].copy()
    for m in ("M1 + task difficulty", "M2 + shift task count", "M4 formula", "M5 formula + worker-specific slope"):
        out[m] = preds[m]
    return pd.DataFrame(rows), coefs, out


def personal_slope(tr, te, Xtr, Xte, b, y_tr, o_tr, o_te, binary):
    def slopes(X, y, off, w_ids, tau):
        eta = off + np.column_stack([np.ones(len(X)), X]) @ b
        p = expit(eta) if binary else eta
        w = p * (1 - p) if binary else np.ones(len(p))
        x = X[:, -1]
        uniq, idx = np.unique(w_ids, return_inverse=True)
        g = np.bincount(idx, x * (y - p))
        H = np.bincount(idx, x * x * w)
        return dict(zip(uniq, g / (H + tau)))

    def apply(X, off, w_ids, d):
        delta = np.array([d.get(w, 0.0) for w in w_ids])
        eta = off + np.column_stack([np.ones(len(X)), X]) @ b + delta * X[:, -1]
        return expit(eta) if binary else eta

    w_tr = tr["worker_id"].to_numpy()
    inner = (tr.groupby("worker_id").cumcount() < 0.8 * tr.groupby("worker_id")["worker_id"].transform("size")).to_numpy()
    best = None
    for tau in (10.0, 100.0, 1000.0, 10000.0):
        dct = slopes(Xtr[inner], y_tr[inner], o_tr[inner], w_tr[inner], tau)
        lv = loss_vec(y_tr[~inner], apply(Xtr[~inner], o_tr[~inner], w_tr[~inner], dct), binary).mean()
        if best is None or lv < best[0]:
            best = (lv, tau)
    dct = slopes(Xtr, y_tr, o_tr, w_tr, best[1])
    return apply(Xte, o_te, te["worker_id"].to_numpy(), dct), best[1]


def main():
    df = add_levels(add_difficulty(load()))
    print(f"{len(df)} responses, {df['worker_id'].nunique()} workers, train {df['train'].mean():.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    for target, binary in (("is_error", True), ("log_rt", False)):
        metrics, coefs, out = run_target(df, target, binary)
        metrics.to_csv(OUT / f"metrics_{target}.csv", index=False)
        pd.DataFrame([{"model": k, **v} for k, v in coefs.items()]).to_csv(OUT / f"params_{target}.csv", index=False)
        out.to_csv(OUT / f"predictions_{target}.csv.gz", index=False)
        print(f"\n=== {target} ({'log-loss' if binary else 'MSE'}, test)")
        print(metrics.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        for k, v in coefs.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
