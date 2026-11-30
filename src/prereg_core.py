"""Build NetEaseCrowd features and shared state, fit and bootstrap utilities for the preregistered analyses."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "neteasecrowd"
OUT = ROOT / "reports" / "prereg"
CACHE = ROOT / "data" / "processed" / "prereg_neteasecrowd.pkl"

SEED = 20261110
MIN_TASKS = 200  # Keep workers with at least 200 responses.
EARLY_SHARE = 0.7  # Use only the first 70% to estimate each worker's baseline.
SPLIT = (0.6, 0.2, 0.2)
BREAK_S = 300
SHIFT_S = 6 * 3600
PRIOR = 20
TASK_PRIOR = 2
EPS = 1e-3
N_BOOT = 5000
TZ_H = 8  # Assume local time is UTC+8.


def lg(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def build(use_cache=True):
    if use_cache and CACHE.exists():
        return pd.read_pickle(CACHE)
    df = pd.concat((pd.read_csv(f) for f in sorted(RAW.glob("part_*.csv"))), ignore_index=True)
    n_all_workers, n_all_rows = df["workerId"].nunique(), len(df)
    df = df.rename(columns={"workerId": "w", "taskId": "task", "tasksetId": "tset", "capability": "cap"})
    df["err"] = (df["answer"] != df["truth"]).astype(np.int8)
    df = df.drop(columns=["answer", "truth"])
    nw = df.groupby("w")["w"].transform("size")
    df = df[nw >= MIN_TASKS].sort_values(["w", "completeTime"], kind="stable").reset_index(drop=True)
    print(f"raw: {n_all_rows} responses, {n_all_workers} workers; with >= {MIN_TASKS} responses: "
          f"{len(df)} responses, {df['w'].nunique()} workers", flush=True)

    ws = np.sort(df["w"].unique())
    perm = np.random.default_rng(SEED).permutation(ws)
    n1, n2 = int(SPLIT[0] * len(ws)), int((SPLIT[0] + SPLIT[1]) * len(ws))
    part = pd.Series("test", index=perm)
    part.iloc[:n1], part.iloc[n1:n2] = "train", "val"
    df["part"] = df["w"].map(part).to_numpy()

    g = df.groupby("w", sort=False)
    df["pos"] = g.cumcount()
    df["n_w"] = g["w"].transform("size")
    df["late"] = df["pos"] >= EARLY_SHARE * df["n_w"]
    gap = g["completeTime"].diff().to_numpy() / 1000.0
    df["gap"] = gap
    first = np.isnan(gap)
    new_shift = first | (gap >= SHIFT_S)
    df["first"] = first
    df["brk"] = (~first) & (gap >= BREAK_S)
    df["shift"] = np.cumsum(new_shift)
    rt = np.where((~first) & (gap < BREAK_S), gap, np.nan)
    df["log_rt"] = np.log(np.clip(rt, 0.2, None))
    s = df.groupby("shift", sort=False)
    df["n_shift"] = s.cumcount() + 1
    t = df["completeTime"].to_numpy() / 1000.0
    t0 = s["completeTime"].transform("min").to_numpy() / 1000.0
    t_prev = np.where(new_shift, t, t - np.nan_to_num(gap))
    df["min_shift_prev"] = (t_prev - t0) / 60.0  # Measure shift time through the previous response to avoid using the current response time.
    df["hour"] = ((t / 3600.0) + TZ_H) % 24

    tr = df["part"].to_numpy() == "train"
    e_c = df[tr].groupby("cap")["err"].mean()
    df["e_c"] = df["cap"].map(e_c).to_numpy()
    st = df[tr].groupby("task")["err"].agg(["sum", "count"])
    st = st.reindex(df["task"]).fillna(0).to_numpy()
    own = np.where(tr, 1.0, 0.0)
    s_i, n_i = st[:, 0] - own * df["err"].to_numpy(), st[:, 1] - own
    task_err = (s_i + TASK_PRIOR * df["e_c"].to_numpy()) / (n_i + TASK_PRIOR)
    df["task_rel"] = lg(task_err) - lg(df["e_c"].to_numpy())

    early = ~df["late"].to_numpy()
    key = ["w", "cap"]
    idx = pd.MultiIndex.from_frame(df[key])
    for tgt in ("err", "log_rt"):
        base = df[tr & early].groupby("cap")[tgt].mean()
        b = df["cap"].map(base).to_numpy()
        a = df[early].groupby(key)[tgt].agg(["sum", "count"]).reindex(idx).fillna(0).to_numpy()
        lvl = (a[:, 0] + PRIOR * b) / (a[:, 1] + PRIOR)
        df[f"off_{tgt}"] = lg(lvl) if tgt == "err" else lvl
        if tgt == "err":
            df["h"] = expit(lg(task_err) + lg(lvl) - lg(df["e_c"].to_numpy()))

    df["cum_h"] = df.groupby("shift", sort=False)["h"].cumsum()
    h_prev = g["h"].shift().fillna(0).to_numpy()
    df["h_prev"] = h_prev
    is_break_in_shift = df["brk"].to_numpy() & ~new_shift
    rec = np.where(is_break_in_shift, np.exp(-h_prev) * np.nan_to_num(gap) / 3600.0, 0.0)
    df["R_h"] = pd.Series(rec).groupby(df["shift"].to_numpy()).cumsum().to_numpy()

    work_med = df.groupby("cap")["log_rt"].median().map(np.exp)
    wm = df["cap"].map(work_med).to_numpy()
    df["rest_h"] = np.where(first, 0.0, np.clip(np.nan_to_num(gap) - wm, 0, None) / 3600.0)
    df["work_h"] = np.where(first | df["brk"].to_numpy(), wm, np.clip(np.nan_to_num(gap), 0, BREAK_S)) / 3600.0

    brk_or_first = df["brk"].to_numpy() | first
    run_id = np.cumsum(brk_or_first)
    df["n_run"] = pd.Series(run_id).groupby(run_id).cumcount().to_numpy() + 1
    df["run_in_shift"] = pd.Series(brk_or_first.astype(int)).groupby(df["shift"].to_numpy()).cumsum().to_numpy()
    tset_prev = g["tset"].shift().to_numpy()
    sw = first | (df["tset"].to_numpy() != tset_prev)
    df["switch"] = sw
    sid = np.cumsum(sw)
    df["n_tset_run"] = pd.Series(sid).groupby(sid).cumcount().to_numpy() + 1
    df["n_tset_life"] = df.groupby(["w", "tset"], sort=False).cumcount().to_numpy()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(CACHE)
    return df


class Recur:

    def __init__(self, df):
        pos, n_w = df["pos"].to_numpy(), df["n_w"].to_numpy()
        self.perm = np.lexsort((df["w"].to_numpy(), -n_w, pos))
        cnt = np.bincount(pos)
        self.bounds = np.concatenate([[0], np.cumsum(cnt)])
        self.inv = np.empty_like(self.perm)
        self.inv[self.perm] = np.arange(len(self.perm))

    def __call__(self, A, B):
        Ap, Bp = A[self.perm], B[self.perm]
        s = np.empty(len(Ap))
        b = self.bounds
        prev = Bp[b[0]:b[1]].copy()
        s[b[0]:b[1]] = prev
        for p in range(1, len(b) - 1):
            m = b[p + 1] - b[p]
            prev = Ap[b[p]:b[p + 1]] * prev[:m] + Bp[b[p]:b[p + 1]]
            s[b[p]:b[p + 1]] = prev
        return s[self.inv]


def lag(x, df, fill=0.0):
    out = np.empty(len(x), dtype=float)
    out[1:] = x[:-1]
    out[df["first"].to_numpy()] = fill
    return out


class States:
    """In strict mode, apply the gap before task k beginning with task k+1."""

    def __init__(self, df, strict=False):
        self.df, self.R, self.strict = df, Recur(df), strict
        self.first = df["first"].to_numpy()
        self.brk = df["brk"].to_numpy()
        self.rest = df["rest_h"].to_numpy()
        self.h_prev = df["h_prev"].to_numpy()

    def _decays(self, tau, h_dep=False, short=True):
        """Return decay before recording task k and after recording task k−1."""
        if np.isinf(tau):
            one = np.ones(len(self.rest))
            return one, one
        t = tau * np.exp(self.h_prev) if h_dep else tau
        d = np.exp(-self.rest / t)
        if not short:
            d = np.where(self.brk, d, 1.0)
        if self.strict:
            before, after = np.ones(len(d)), d
        else:
            before, after = np.where(self.brk, d, 1.0), np.where(self.brk, 1.0, d)
        return before, lag(after, self.df, 1.0)

    def A(self, tau, h_dep=True, short=True):
        before, after_prev = self._decays(tau, h_dep, short)
        add = np.where(self.first, 0.0, self.h_prev)
        return self.R(after_prev * before, add * before)

    def B(self, n_p, tau_p, short=True):
        before, after_prev = self._decays(tau_p, short=short)
        ep = np.exp(-1.0 / n_p)
        add = np.where(self.first, 0.0, 1.0)
        return self.R(after_prev * ep * before, add * ep * before)

    def E(self, tau_e):
        d = np.ones(len(self.rest)) if np.isinf(tau_e) else np.exp(-self.rest / tau_e)
        wprev = lag(self.df["work_h"].to_numpy(), self.df, 0.0)
        if self.strict:
            return self.R(lag(np.where(self.brk, d, 1.0), self.df, 1.0), wprev)
        before = np.where(self.brk, d, 1.0)
        return self.R(before, wprev * before)

    def orig(self, lam, n0, kappa):
        n = self.df["n_shift"].to_numpy()
        return (self.df["cum_h"].to_numpy() - kappa * self.df["R_h"].to_numpy()) * expit(lam * (n - n0))

    def ewma(self, resid, halflife):
        a = 0.5 ** (1.0 / halflife)
        r_prev = lag(resid, self.df, np.nan)
        ok = ~np.isnan(r_prev)
        return self.R(np.where(ok, a, 1.0), np.where(ok, (1 - a) * r_prev, 0.0))

    def n_run(self):
        if not self.strict:
            return self.df["n_run"].to_numpy().astype(float)
        b = lag(self.brk.astype(float), self.df, 1.0) > 0  # Treat the break as known one task later.
        rid = np.cumsum(b | self.first)
        return (pd.Series(rid).groupby(rid).cumcount().to_numpy() + 1).astype(float)


def fit(X, y, off, binary, iters=8):
    X1 = np.column_stack([np.ones(len(y)), X])
    if not binary:
        return np.linalg.lstsq(X1, y - off, rcond=None)[0]
    b = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = expit(off + X1 @ b)
        w = p * (1 - p)
        b += np.linalg.solve(X1.T @ (X1 * w[:, None]) + 1e-8 * np.eye(len(b)), X1.T @ (y - p))
    return b


def predict(b, X, off, binary):
    eta = off + np.column_stack([np.ones(len(X)), X]) @ b
    return expit(eta) if binary else eta


def loss(y, p, binary):
    if binary:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (y - p) ** 2


def auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def boot_delta(l_a, l_b, wid, alpha=0.05, n_boot=N_BOOT, seed=SEED):
    u, idx = np.unique(wid, return_inverse=True)
    d = np.bincount(idx, l_a - l_b)
    c = np.bincount(idx).astype(float)
    bi = np.random.default_rng(seed).integers(0, len(u), size=(n_boot, len(u)))
    bd = d[bi].sum(1) / c[bi].sum(1)
    return d.sum() / c.sum(), np.quantile(bd, alpha / 2), np.quantile(bd, 1 - alpha / 2), bd.std()


def boot_p(l_a, l_b, wid, n_boot=N_BOOT, seed=SEED):
    u, idx = np.unique(wid, return_inverse=True)
    d = np.bincount(idx, l_a - l_b)
    c = np.bincount(idx).astype(float)
    bi = np.random.default_rng(seed).integers(0, len(u), size=(n_boot, len(u)))
    bd = d[bi].sum(1) / c[bi].sum(1)
    return min(1.0, 2 * min((bd >= 0).mean(), (bd <= 0).mean()) + 1.0 / n_boot)
