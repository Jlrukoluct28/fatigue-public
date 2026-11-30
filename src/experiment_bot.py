"""Compare the original formula and alternatives on restricted Telegram-bot ratings using leave-one-person-out and leave-one-day-out validation."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "bot_observations.csv"
OUT = ROOT / "reports" / "bot"
SLIDE = {"lam": 1.0, "n0": 2.0}
LAM_RANGE, N0_RANGE, KAPPA_RANGE = (0.05, 20.0), (-2.0, 8.0), (1e-5, 1.0)
N_BOOT = 2000
SEED = 0


def psi_fixed(d):
    return ((d["sleep_q"] / 3 + d["sleep_h"] / 7) / 2).fillna(1.0).to_numpy()


def fatigue(d, lam, n0, kappa, psi, x_col="n_done", use_f=True):
    f = 1 / (1 + np.exp(-lam * (d[x_col].to_numpy() - n0))) if use_f else 1.0
    return ((d["sum_h"].to_numpy() - kappa * d["R_min"].to_numpy()) * f + d["F0"].to_numpy()) / psi


class Regression:

    def __init__(self, personal):
        self.personal = personal

    def fit(self, X, y, who):
        if self.personal:
            self.ids, idx = np.unique(np.asarray(who), return_inverse=True)
            n = np.bincount(idx)
            M = np.column_stack([y, X])
            self.means = np.column_stack([np.bincount(idx, M[:, k]) / n for k in range(M.shape[1])])
            C = M - self.means[idx]
            self.b = np.linalg.lstsq(C[:, 1:], C[:, 0], rcond=None)[0] if X.shape[1] else np.zeros(0)
        else:
            X1 = np.column_stack([np.ones(len(y)), X])
            beta = np.linalg.lstsq(X1, y, rcond=None)[0]
            self.a, self.b = beta[0], beta[1:]
        return self

    def predict(self, X, who):
        if self.personal:
            m = self.means[np.searchsorted(self.ids, np.asarray(who))]
            return m[:, 0] + (X - m[:, 1:]) @ self.b
        return self.a + X @ self.b


class Linear:
    def __init__(self, cols=None, transform=None):
        self.cols, self.transform = cols or [], transform

    def _X(self, d):
        if self.transform is not None:
            return self.transform(d)[:, None]
        return d[self.cols].to_numpy() if self.cols else np.empty((len(d), 0))

    def fit(self, d, personal):
        self.reg = Regression(personal).fit(self._X(d), d["state"].to_numpy(), d["worker_id"])
        return self

    def predict(self, d):
        return self.reg.predict(self._X(d), d["worker_id"])


class FittedFormula:

    def __init__(self, x_col="n_done", use_R=True, use_f=True, use_psi=True):
        self.x_col, self.use_R, self.use_f, self.use_psi = x_col, use_R, use_f, use_psi

    @staticmethod
    def _unpack(p):
        lam = np.exp(np.clip(p[0], *np.log(LAM_RANGE)))
        n0 = np.clip(p[1], *N0_RANGE)
        kappa = np.exp(np.clip(p[2], *np.log(KAPPA_RANGE)))
        return lam, n0, kappa, p[3], p[4]

    def _psi(self, d, wq, wh):
        if not self.use_psi:
            return np.ones(len(d))
        zq = ((d["sleep_q"] - self.mq) / self.sq).fillna(0).to_numpy()
        zh = ((d["sleep_h"] - self.mh) / self.sh).fillna(0).to_numpy()
        return np.exp(wq * zq + wh * zh)

    def _feature(self, d, p):
        lam, n0, kappa, wq, wh = self._unpack(p)
        kappa = kappa if self.use_R else 0.0
        return fatigue(d, lam, n0, kappa, self._psi(d, wq, wh), self.x_col, self.use_f)[:, None]

    def fit(self, d, personal):
        self.mq, self.sq = d["sleep_q"].mean(), d["sleep_q"].std()
        self.mh, self.sh = d["sleep_h"].mean(), d["sleep_h"].std()
        y, who = d["state"].to_numpy(), d["worker_id"]

        def loss(p):
            x = self._feature(d, p)
            r = y - Regression(personal).fit(x, y, who).predict(x, who)
            return np.mean(r ** 2) + 0.01 * (p[3] ** 2 + p[4] ** 2)

        starts = [[np.log(lam), n0, np.log(k), 0, 0]
                  for lam in (0.5, 2.0) for n0 in (0.0, 2.0) for k in (0.001, 0.05)]
        best = min((minimize(loss, s, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-4})
                    for s in starts), key=lambda r: r.fun)
        self.p = best.x
        self.reg = Regression(personal).fit(self._feature(d, self.p), y, who)
        return self

    def predict(self, d):
        return self.reg.predict(self._feature(d, self.p), d["worker_id"])

    def params(self):
        lam, n0, kappa, wq, wh = self._unpack(self.p)
        return {"lambda": lam, "N0": n0, "kappa_per_min": kappa if self.use_R else 0.0,
                "w_sleep_q": wq if self.use_psi else 0.0, "w_sleep_h": wh if self.use_psi else 0.0,
                "b": float(self.reg.b[0])}


DAY_TASKS = {}
A_GRID = {"gamma": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0], "tau": [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 48.0]}


def fatigue_A(row, gamma, tau, use_h=True):
    """Start at the morning rating. Accumulate γ·h per hour during a task and decay during the following gap with time constant τ·exp(h)."""
    t, F = row["t_h"], row["F0"]
    prev_end = prev_h = None
    for s, e, h in DAY_TASKS.get((row["worker_id"], row["day"]), []):
        if s >= t:
            break
        if prev_end is not None and s > prev_end:
            F *= np.exp(-(s - prev_end) / (tau * np.exp(prev_h) if use_h else tau))
        F += gamma * h * (min(e, t) - s)
        if e >= t:
            return F
        prev_end, prev_h = e, h
    if prev_end is not None and t > prev_end:
        F *= np.exp(-(t - prev_end) / (tau * np.exp(prev_h) if use_h else tau))
    return F


class FittedA:

    def __init__(self, use_h=True):
        self.use_h = use_h

    def _x(self, d, gamma, tau):
        return np.array([fatigue_A(r, gamma, tau, self.use_h) for r in d[["t_h", "F0", "worker_id", "day"]].to_dict("records")])[:, None]

    def fit(self, d, personal):
        y, who = d["state"].to_numpy(), d["worker_id"]
        best = None
        for gamma in A_GRID["gamma"]:
            for tau in A_GRID["tau"]:
                x = self._x(d, gamma, tau)
                reg = Regression(personal).fit(x, y, who)
                mse = np.mean((y - reg.predict(x, who)) ** 2)
                if best is None or mse < best[0]:
                    best = (mse, gamma, tau, reg)
        _, self.gamma, self.tau, self.reg = best
        return self

    def predict(self, d):
        return self.reg.predict(self._x(d, self.gamma, self.tau), d["worker_id"])

    def params(self):
        return {"gamma": self.gamma, "tau_h": self.tau, "b": float(self.reg.b[0])}


NO_DECAY = 1e9
N_GRID = {"gamma": A_GRID["gamma"], "tau": A_GRID["tau"] + [NO_DECAY],
          "n_p": [1.0, 2.0, 5.0], "tau_p": [0.5, 2.0, 8.0]}
FEAT_CACHE = {}  # Reset the cached model features for each validation scheme.
CURRENT = {}


def practice_B(row, n_p, tau_p):
    """Increment practice after completed tasks and decay it in gaps."""
    t, P, prev_end = row["t_h"], 0.0, None
    for s, e, _ in DAY_TASKS.get((row["worker_id"], row["day"]), []):
        if e > t:
            break
        if prev_end is not None and s > prev_end:
            P *= np.exp(-(s - prev_end) / tau_p)
        P = (P + 1) * np.exp(-1 / n_p)
        prev_end = e
    if prev_end is not None and t > prev_end:
        P *= np.exp(-(t - prev_end) / tau_p)
    return P


def cached(kind, **p):
    key = (kind, tuple(sorted(p.items())))
    if key not in FEAT_CACHE:
        recs = CURRENT["d"][["t_h", "F0", "worker_id", "day"]].to_dict("records")
        fn = (lambda r: fatigue_A(r, p["gamma"], p["tau"])) if kind == "F" else (lambda r: practice_B(r, p["n_p"], p["tau_p"]))
        FEAT_CACHE[key] = np.array([fn(r) for r in recs])
    return FEAT_CACHE[key]


class NewFormula:
    """Fit nonlinear parameters on training rows and the observation model by least squares."""

    def __init__(self, decay=True, practice=False):
        self.decay, self.practice = decay, practice

    def _configs(self):
        taus = N_GRID["tau"] if self.decay else [NO_DECAY]
        pr = [(n, tp) for n in N_GRID["n_p"] for tp in N_GRID["tau_p"]] if self.practice else [None]
        return [(g, t, q) for g in N_GRID["gamma"] for t in taus for q in pr]

    def _x(self, idx, cfg):
        g, t, q = cfg
        cols = [cached("F", gamma=g, tau=t)[idx]]
        if q is not None:
            cols.append(cached("P", n_p=q[0], tau_p=q[1])[idx])
        return np.column_stack(cols)

    def fit(self, d, personal):
        y, who, idx = d["state"].to_numpy(), d["worker_id"], d.index.to_numpy()
        best = None
        for cfg in self._configs():
            x = self._x(idx, cfg)
            reg = Regression(personal).fit(x, y, who)
            mse = np.mean((y - reg.predict(x, who)) ** 2)
            if best is None or mse < best[0]:
                best = (mse, cfg, reg)
        _, self.cfg, self.reg = best
        return self

    def predict(self, d):
        return self.reg.predict(self._x(d.index.to_numpy(), self.cfg), d["worker_id"])

    def params(self):
        g, t, q = self.cfg
        out = {"gamma": g, "tau_h": np.inf if t == NO_DECAY else t, "b": float(self.reg.b[0])}
        if q is not None:
            out.update({"n_p": q[0], "tau_p_h": q[1], "c": float(-self.reg.b[1])})
        return out


MODELS = {
    "B0 mean": lambda: Linear(),
    "B1 F0": lambda: Linear(["F0"]),
    "B2 F0 + tasks": lambda: Linear(["F0", "n_done"]),
    "B3 F0 + work hours": lambda: Linear(["F0", "work_h"]),
    "B4 F0 + time of day": lambda: Linear(["F0", "hour_local"]),
    "F_slide_min": lambda: Linear(transform=lambda d: fatigue(d, kappa=1.0, psi=psi_fixed(d), **SLIDE)),
    "F_slide_h": lambda: Linear(transform=lambda d: fatigue(d, kappa=1 / 60, psi=psi_fixed(d), **SLIDE)),
    "F_fit": lambda: FittedFormula(),
    "F_fit_noR": lambda: FittedFormula(use_R=False),
    "F_fit_nof": lambda: FittedFormula(use_f=False),
    "F_fit_nopsi": lambda: FittedFormula(use_psi=False),
    "F_time": lambda: FittedFormula(x_col="work_h"),
    "A decay": lambda: FittedA(),
    "A_noh (τ without h)": lambda: FittedA(use_h=False),
    "N1 A without decay": lambda: NewFormula(decay=False),
    "N2 A + B": lambda: NewFormula(practice=True),
}
PARAM_MODELS = ("F_fit", "A decay", "N1 A without decay", "N2 A + B")


def run_scheme(d, scheme):
    if scheme == "lopo":
        folds = [(d["worker_id"] != p, d["worker_id"] == p, p) for p in sorted(d["worker_id"].unique())]
    else:
        folds = [(~((d["worker_id"] == w) & (d["day"] == day)), (d["worker_id"] == w) & (d["day"] == day), f"{w} {day}")
                 for w, day in d[["worker_id", "day"]].drop_duplicates().itertuples(index=False)]
    FEAT_CACHE.clear()
    CURRENT["d"] = d
    preds = {m: np.full(len(d), np.nan) for m in MODELS}
    fold_params = []
    for tr, te, name in folds:
        for m, make in MODELS.items():
            model = make().fit(d[tr], personal=scheme == "lodo")
            preds[m][te.to_numpy()] = model.predict(d[te])
            if m in PARAM_MODELS:
                fold_params.append({"fold": name, "model": m, **model.params()})
    return preds, pd.DataFrame(fold_params)


def summarize(d, preds, unit):
    y = d["state"].to_numpy()
    err = pd.DataFrame({m: np.abs(y - v) for m, v in preds.items()}).assign(unit=d[unit].to_numpy())
    unit_mae = err.groupby("unit").mean()
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(unit_mae), size=(N_BOOT, len(unit_mae)))
    rows = []
    for m in MODELS:
        diff = (unit_mae[m] - unit_mae["B1 F0"]).to_numpy()
        bd = diff[boot].mean(axis=1)
        rows.append({
            "model": m, "MAE": err[m].mean(), "RMSE": np.sqrt(((y - preds[m]) ** 2).mean()),
            "ΔMAE_vs_B1": diff.mean(), "CI_low": np.quantile(bd, 0.025), "CI_high": np.quantile(bd, 0.975),
            "better_than_B1": f"{int((diff < 0).sum())}/{len(diff)}",
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA)
    df["t_h"] = pd.to_datetime(df["ts"], utc=True).astype("int64") / 3.6e12
    tasks = pd.read_csv(ROOT / "data" / "raw" / "bot" / "tasks.csv")
    for c in ("t_start", "t_end"):
        tasks[c] = pd.to_datetime(tasks[c], utc=True).astype("int64") / 3.6e12
    for (w, day), g in tasks.sort_values("t_start").groupby(["worker_id", "day"]):
        DAY_TASKS[(w, day)] = list(zip(g["t_start"], g["t_end"], g["h_plan"] / 10))
    starts, ends = tasks.set_index("task_id")["t_start"], tasks.set_index("task_id")["t_end"]
    before, after = df["kind"] == "task_before", df["kind"] == "task_after"
    df.loc[before, "t_h"] = df.loc[before, "task_id"].map(starts)
    df.loc[after, "t_h"] = df.loc[after, "task_id"].map(ends)
    d_all = df[df["is_eval"] == 1].reset_index(drop=True)
    days_per_person = d_all.groupby("worker_id")["day"].nunique()
    d_multi = d_all[d_all["worker_id"].isin(days_per_person[days_per_person >= 2].index)].reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    for scheme, d in (("lopo", d_all), ("lodo", d_multi)):
        preds, params = run_scheme(d, scheme)
        metrics = summarize(d, preds, "worker_id")
        metrics.to_csv(OUT / f"metrics_{scheme}.csv", index=False)
        params.to_csv(OUT / f"params_{scheme}.csv", index=False)
        pred_df = d[["worker_id", "day", "ts", "kind", "state", "n_done", "sum_h", "R_min", "work_h", "F0"]].copy()
        for m, v in preds.items():
            pred_df[m] = v
        pred_df.to_csv(OUT / f"predictions_{scheme}.csv", index=False)

        print(f"\n=== {scheme}: {len(d)} ratings, {d['worker_id'].nunique()} participants, {params['fold'].nunique()} folds")
        print(metrics.round(3).to_string(index=False))
        for m, g in params.groupby("model"):
            print(f"parameters {m} across folds (median [min, max]):")
            for c in g.columns.drop(["fold", "model"]):
                if g[c].notna().any():
                    print(f"  {c}: {g[c].median():.4g} [{g[c].min():.4g}, {g[c].max():.4g}]")

    full = FittedFormula().fit(d_multi, personal=True)
    pd.DataFrame([full.params()]).to_csv(OUT / "params_full_lodo.csv", index=False)
    print("\nF_fit with participant baselines on the full dataset:", {k: round(float(v), 4) for k, v in full.params().items()})


if __name__ == "__main__":
    main()
