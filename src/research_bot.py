"""Run exploratory bot models on restricted data. Report within-day R² and participant-bootstrap MAE differences against B1 and N1."""
import math
import sys

import numpy as np
import pandas as pd

import experiment_bot as eb

OUT = eb.ROOT / "reports" / "research"
RAW = eb.ROOT / "data" / "raw" / "bot"
TASK_COLS = ["worker_id", "day", "task_id", "t_start", "t_end", "h_plan", "duration_min"]
INF = 1e9
TAU_W = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
TAU_R = [0.05, 0.25, 1.0, 4.0, 16.0, INF]
DAY_BREAKS, REL_TASKS, CTX = {}, {}, {}
BASE_NAMES = {"B1": "B1 F0", "N1": "N1 A without decay", "F_fit": "F_fit"}


def to_hours(s):
    return pd.to_datetime(s, utc=True).astype("int64") / 3.6e12


def load():
    df = pd.read_csv(eb.DATA)
    df["t_h"] = to_hours(df["ts"])
    tasks = pd.read_csv(RAW / "tasks.csv", usecols=TASK_COLS)
    for c in ("t_start", "t_end"):
        tasks[c] = to_hours(tasks[c])
    eb.DAY_TASKS.clear()
    for (w, day), g in tasks.sort_values("t_start").groupby(["worker_id", "day"]):
        eb.DAY_TASKS[(w, day)] = list(zip(g["t_start"], g["t_end"], g["h_plan"] / 10))
    starts, ends = tasks.set_index("task_id")["t_start"], tasks.set_index("task_id")["t_end"]
    before, after = df["kind"] == "task_before", df["kind"] == "task_after"
    df.loc[before, "t_h"] = df.loc[before, "task_id"].map(starts)
    df.loc[after, "t_h"] = df.loc[after, "task_id"].map(ends)
    br = pd.read_csv(RAW / "breaks.csv", usecols=["worker_id", "day", "t_start", "t_end", "rest_min"])
    br = br[br["rest_min"] <= 180]
    DAY_BREAKS.clear()
    for key, g in br.groupby(["worker_id", "day"]):
        DAY_BREAKS[key] = list(zip(to_hours(g["t_start"]), to_hours(g["t_end"])))
    REL_TASKS.clear()
    ts = tasks.sort_values(["worker_id", "t_start"]).copy()
    ts["h_rel"] = ts["h_plan"] / ts.groupby("worker_id")["h_plan"].transform(lambda s: s.expanding().mean())
    for key, g in ts.groupby(["worker_id", "day"]):
        REL_TASKS[key] = list(zip(g["t_start"], g["t_end"], g["h_rel"]))
    hour = (df["t_h"] + 3) % 24
    df["c24"], df["s24"] = np.cos(2 * np.pi * hour / 24), np.sin(2 * np.pi * hour / 24)
    df["y_last"], df["dt_last"] = np.nan, np.nan
    for _, g in df.groupby(["worker_id", "day"]):
        g = g.sort_values("t_h")
        t, y = g["t_h"].to_numpy(), g["state"].to_numpy()
        for i, ix in enumerate(g.index):
            prev = np.where(t[:i] < t[i])[0]
            if len(prev):
                df.loc[ix, ["y_last", "dt_last"]] = y[prev[-1]], t[i] - t[prev[-1]]
    d_all = df[df["is_eval"] == 1].reset_index(drop=True)
    n_days = d_all.groupby("worker_id")["day"].nunique()
    d_multi = d_all[d_all["worker_id"].isin(n_days[n_days >= 2].index)].reset_index(drop=True)
    return {"lopo": d_all, "lodo": d_multi}, tasks


def diag():
    data, tasks = load()
    d = data["lopo"]
    print("ratings by type:", d["kind"].value_counts().to_dict())
    tasks = tasks.sort_values(["worker_id", "day", "t_start"])
    tasks["dur_h"] = tasks["t_end"] - tasks["t_start"]
    print("task duration, min (percentiles 10/25/50/75/90):",
          (tasks["dur_h"] * 60).quantile([.1, .25, .5, .75, .9]).round(1).tolist())
    t = tasks.set_index("task_id")
    t["before"] = d[d["kind"] == "task_before"].set_index("task_id")["state"]
    t["after"] = d[d["kind"] == "task_after"].set_index("task_id")["state"]
    t["delta"], t["h"] = t["after"] - t["before"], t["h_plan"] / 10
    ok = t.dropna(subset=["delta"])
    print(f"Δ(after minus before): n={len(ok)}, mean {ok['delta'].mean():.2f}, sd {ok['delta'].std():.2f}")
    for c in ("h", "dur_h", "before"):
        print(f"  correlation of Δ with {c}: {ok['delta'].corr(ok[c]):+.2f}")
    X = np.column_stack([np.ones(len(ok)), ok["h"], np.log1p(ok["dur_h"] * 60), ok["before"]])
    print("  OLS Δ ~ 1 + h + log(1+minutes) + before:", np.round(np.linalg.lstsq(X, ok["delta"].to_numpy(), rcond=None)[0], 2).tolist())
    t["next_before"] = t.groupby(["worker_id", "day"])["before"].shift(-1)
    t["gap_h"] = t.groupby(["worker_id", "day"])["t_start"].shift(-1) - t["t_end"]
    rec = t.dropna(subset=["after", "next_before"])
    for lo, hi in ((0, .25), (.25, 1), (1, 3), (3, 99)):
        g = rec[(rec["gap_h"] >= lo) & (rec["gap_h"] < hi)]
        if len(g):
            print(f"  gap {lo}-{hi} h: n={len(g)}, decrease before next task {(g['after'] - g['next_before']).mean():+.2f}")
    dm = data["lodo"]
    dev = dm["state"] - dm.groupby(["worker_id", "day"])["state"].transform("mean")
    print("within-day SD of self-ratings:", round(float(np.sqrt((dev ** 2).mean())), 2))
    print("deviation from daily mean by rating type:", dev.groupby(dm["kind"]).mean().round(2).to_dict())



def rest_eff(key, t1, t2, k_break):
    r = t2 - t1
    if k_break != 1.0:
        for bs, be in DAY_BREAKS.get(key, []):
            r += (k_break - 1) * max(0.0, min(be, t2) - max(bs, t1))
    return r


def load_L(row, tau_w=1.0, tau_r=INF, sat=True, use_h=True, h_tau=False, k_break=1.0, rel=False):
    """Accumulate load linearly or approach a saturation level during work. Decay it toward zero during gaps."""
    t, key = row["t_h"], (row["worker_id"], row["day"])
    L, prev_end, prev_h = 0.0, None, 0.0
    for s, e, h in (REL_TASKS if rel else eb.DAY_TASKS).get(key, []):
        if s >= t:
            break
        if prev_end is not None and s > prev_end:
            L *= math.exp(-rest_eff(key, prev_end, s, k_break) / (tau_r * (math.exp(prev_h) if h_tau else 1.0)))
        target, dur = (h if use_h else 1.0), min(e, t) - s
        L = target + (L - target) * math.exp(-dur / tau_w) if sat else L + target * dur
        if e >= t:
            return L
        prev_end, prev_h = e, h
    if prev_end is not None and t > prev_end:
        L *= math.exp(-rest_eff(key, prev_end, t, k_break) / (tau_r * (math.exp(prev_h) if h_tau else 1.0)))
    return L


def feat(kind, **kw):
    key = (kind, tuple(sorted(kw.items())))
    if key not in CTX["cache"]:
        d = CTX["d"]
        if kind == "L":
            v = np.array([load_L(r, **kw) for r in d[["t_h", "worker_id", "day"]].to_dict("records")])
        else:  # Decay the previous rating based on time since measurement. Use zero when no earlier rating is available.
            E = np.exp(-d["dt_last"].to_numpy() / kw["tau_a"])
            v = np.nan_to_num(E if kind == "E" else d["y_last"].to_numpy() * E)
        CTX["cache"][key] = v
    return CTX["cache"][key]


class GridModel:

    def __init__(self, grid, feats, extra=()):
        self.grid, self.feats, self.extra = grid, feats, list(extra)

    def _X(self, d, cfg):
        idx = d.index.to_numpy()
        return np.column_stack([d["F0"].to_numpy()] + [feat(k, **kw)[idx] for k, kw in self.feats(cfg)]
                               + [d[c].to_numpy() for c in self.extra])

    def fit(self, d, personal):
        y, who, best = d["state"].to_numpy(), d["worker_id"], None
        for cfg in self.grid:
            X = self._X(d, cfg)
            reg = eb.Regression(personal).fit(X, y, who)
            mse = np.mean((y - reg.predict(X, who)) ** 2)
            if best is None or mse < best[0] - 1e-12:
                best = (mse, cfg, reg)
        _, self.cfg, self.reg = best
        return self

    def predict(self, d):
        return self.reg.predict(self._X(d, self.cfg), d["worker_id"])

    def params(self):
        return {**self.cfg, **{f"coef{i}": float(b) for i, b in enumerate(self.reg.b)}}


class ShrinkModel:
    """Shrink participant-specific acute-load slopes toward the pooled slope. Choose shrinkage on training days."""
    LAMS = [1.0, 3.0, 10.0, 30.0, INF]

    def __init__(self, make_base):
        self.make_base = make_base

    def _L(self, d):
        k, kw = self.base.feats(self.base.cfg)[-1]
        return feat(k, **kw)[d.index.to_numpy()]

    def fit(self, d, personal):
        self.base = self.make_base().fit(d, personal)
        self.u, self.mL, self.lam = {}, {}, INF
        if not personal:
            return self
        r, L = d["state"].to_numpy() - self.base.predict(d), self._L(d)
        who, day = d["worker_id"].to_numpy(), d["day"].to_numpy()
        Lc = L.copy()
        for w in np.unique(who):
            self.mL[w] = L[who == w].mean()
            Lc[who == w] -= self.mL[w]
        best = None
        for lam in self.LAMS:
            sse = 0.0
            for w in np.unique(who):
                for dd in np.unique(day[who == w]):
                    tr, te = (who == w) & (day != dd), (who == w) & (day == dd)
                    u = (r[tr] * Lc[tr]).sum() / ((Lc[tr] ** 2).sum() + lam)
                    sse += ((r[te] - u * Lc[te]) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, lam)
        self.lam = best[1]
        for w in np.unique(who):
            m = who == w
            self.u[w] = (r[m] * Lc[m]).sum() / ((Lc[m] ** 2).sum() + self.lam)
        return self

    def predict(self, d):
        p = self.base.predict(d)
        if self.u:
            L, who = self._L(d), d["worker_id"].to_numpy()
            p = p + np.array([self.u.get(w, 0.0) * (l - self.mL.get(w, 0.0)) for w, l in zip(who, L)])
        return p

    def params(self):
        return {**self.base.params(), "lam": self.lam}



def folds(d, scheme):
    if scheme == "lopo":
        return [(d["worker_id"] != p, d["worker_id"] == p) for p in sorted(d["worker_id"].unique())]
    return [(~((d["worker_id"] == w) & (d["day"] == day)), (d["worker_id"] == w) & (d["day"] == day))
            for w, day in d[["worker_id", "day"]].drop_duplicates().itertuples(index=False)]


def cv(d, scheme, make):
    CTX.update(d=d, cache={})
    pred, pars = np.full(len(d), np.nan), []
    for tr, te in folds(d, scheme):
        m = make().fit(d[tr], personal=scheme == "lodo")
        pred[te.to_numpy()] = m.predict(d[te])
        pars.append(m.params())
    return pred, pd.DataFrame(pars)


def metrics(d, pred, base):
    """Compute within-day R² and participant-bootstrap MAE differences against B1 and N1."""
    y = d["state"].to_numpy()
    g = [d["worker_id"], d["day"]]
    dev = y - d["state"].groupby(g).transform("mean").to_numpy()
    pc = pred - pd.Series(pred, index=d.index).groupby(g).transform("mean").to_numpy()
    uniq, idx = np.unique(d["worker_id"].to_numpy(), return_inverse=True)
    n = np.bincount(idx)
    s = lambda v: np.bincount(idx, v)
    sse, ssc, ss = s((y - pred) ** 2), s((dev - pc) ** 2), s(dev ** 2)
    boot = np.random.default_rng(eb.SEED).integers(0, len(uniq), size=(eb.N_BOOT, len(uniq)))
    r2b = 1 - sse[boot].sum(1) / ss[boot].sum(1)
    out = {"MAE": np.abs(y - pred).mean(), "R2w": 1 - sse.sum() / ss.sum(),
           "R2w_CI": f"[{np.quantile(r2b, .025):.3f}; {np.quantile(r2b, .975):.3f}]", "R2w_c": 1 - ssc.sum() / ss.sum()}
    mae = s(np.abs(y - pred)) / n
    for name, bp in base.items():
        diff = mae - s(np.abs(y - bp)) / n
        bd = diff[boot].mean(1)
        out[f"dMAE_{name}"] = diff.mean()
        out[f"CI_{name}"] = f"[{np.quantile(bd, .025):.3f}; {np.quantile(bd, .975):.3f}]"
        out[f"better_{name}"] = f"{int((diff < 0).sum())}/{len(diff)}"
    return out


def base_preds(d, scheme):
    p = pd.read_csv(eb.OUT / f"predictions_{scheme}.csv")
    assert len(p) == len(d) and (p["worker_id"].to_numpy() == d["worker_id"].to_numpy()).all() \
        and np.allclose(p["state"], d["state"]), "predictions do not match the observations"
    return {k: p[v].to_numpy() for k, v in BASE_NAMES.items()}



def grid(**axes):
    out = [{}]
    for k, vals in axes.items():
        out = [{**o, k: v} for o in out for v in vals]
    return out


BEST_GRID = dict(tau_w=[0.1, 0.3, 1.0, 3.0], tau_r=[0.05, 0.25, 1.0, 4.0])
SLOW = ("L", dict(sat=False, tau_r=INF))


def best_feats(c, **over):
    return [SLOW, ("L", {"sat": True, "tau_w": c["tau_w"], "tau_r": c["tau_r"], **over})]


VARIANTS = {
    "V1": ("Return to baseline", "Linear h·d accumulation with load decay toward F0 during gaps", 3,
           lambda: GridModel(grid(tau_r=TAU_R), lambda c: [("L", dict(sat=False, tau_r=c["tau_r"]))])),
    "V2": ("Build-up and decay", "Load approaches h during tasks with τ_w and zero during gaps with τ_r", 4,
           lambda: GridModel(grid(tau_w=TAU_W, tau_r=TAU_R), lambda c: [("L", dict(sat=True, **c))])),
    "V3": ("Build-up and decay without h", "Like V2 with a saturation level independent of task difficulty", 4,
           lambda: GridModel(grid(tau_w=TAU_W, tau_r=TAU_R), lambda c: [("L", dict(sat=True, use_h=False, **c))])),
    "V4": ("Build-up and decay toward α+β·h", "Saturation level α + β·h combines V2 and V3", 5,
           lambda: GridModel(grid(tau_w=TAU_W, tau_r=TAU_R),
                             lambda c: [("L", dict(sat=True, use_h=False, **c)), ("L", dict(sat=True, **c))])),
    "V5": ("Cumulative + acute load", "Cumulative Σh·d with no decay and a short-lived acute load", 5,
           lambda: GridModel(grid(**BEST_GRID), best_feats)),
    "V6": ("+ recorded breaks", "Acute load decays k times faster during recorded breaks", 6,
           lambda: GridModel(grid(k_break=[1.0, 3.0, 10.0, 30.0], **BEST_GRID), lambda c: best_feats(c, k_break=c["k_break"]))),
    "V7": ("+ time of day", "Daily cos/sin(2π·hour/24) terms added to V5", 7,
           lambda: GridModel(grid(**BEST_GRID), best_feats, extra=["c24", "s24"])),
    "V8": ("+ participant sensitivity", "Participant-specific acute-load slopes with shrinkage toward the pooled slope", 6,
           lambda: ShrinkModel(lambda: GridModel(grid(**BEST_GRID), best_feats))),
    "V9": ("+ difficulty-dependent recovery", "Acute load decays with τ_r·e^h, more slowly after difficult tasks", 5,
           lambda: GridModel(grid(**BEST_GRID), lambda c: best_feats(c, h_tau=True))),
    "V10": ("Last-rating update", "V5 plus the deviation of the last daily rating, decaying with τ_a", 8,
            lambda: GridModel(grid(tau_a=[0.5, 2.0, 8.0, INF], **BEST_GRID),
                              lambda c: [("yE", dict(tau_a=c["tau_a"])), ("E", dict(tau_a=c["tau_a"]))] + best_feats(c))),
    "AR": ("Last-rating baseline", "V10 reference using the last daily rating", 4,
           lambda: GridModel(grid(tau_a=[0.5, 2.0, 8.0, INF]), lambda c: [("yE", c), ("E", c)])),
}
BASE_INFO = {"B1": ("morning fatigue F0 only", "reference", 1),
             "N1": ("F0 + γ·Σh·duration", "reference: best previous model", 2),
             "F_fit": ("fitted original formula", "reference", 6)}


def fmt_params(pars):
    out = []
    for c in pars.columns:
        v = pars[c].replace(INF, np.inf)
        out.append(f"{c}={v.median():.3g}" + ("" if v.nunique() == 1 else f" [{v.min():.3g}..{v.max():.3g}]"))
    return "; ".join(out)


def save_row(vid, name, hyp, npar, res, pars):
    row = {"variant": vid, "name": name, "hypothesis": hyp, "n_params": npar}
    for scheme in ("lodo", "lopo"):
        row.update({f"{scheme}_{k}": (round(v, 4) if isinstance(v, float) else v) for k, v in res[scheme].items()})
        row[f"{scheme}_params"] = pars.get(scheme, "")
    path = OUT / "log.csv"
    log = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(log):
        log = log[log["variant"] != vid]
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
    write_status()


def write_status():
    log = pd.read_csv(OUT / "log.csv")
    done = [v for v in log["variant"] if v.startswith("V")]
    lines = ["# Fatigue formula experiment status", "",
             f"Formula variants evaluated: **{len(done)} of 10**. Reference models (B1, N1, F_fit, AR) are excluded from the count.", ""]
    notes = OUT / "notes.md"
    if notes.exists():
        lines += [notes.read_text(encoding="utf-8").strip(), ""]
    lines += ["## Evaluation plan", "", "| № | Variant | Hypothesis | Status |", "|---|---|---|---|"]
    for vid, (name, hyp, _, _) in VARIANTS.items():
        if vid.startswith("V"):
            lines.append(f"| {vid} | {name} | {hyp} | {'evaluated' if vid in done else 'queued'} |")
    lines += ["", "## Results (Telegram bot)", "",
              "R²w uses within-day observed variation; R²w_c additionally centers predictions by their daily mean "
              "to emphasize within-day dynamics. ΔMAE is reported versus B1 and N1 with participant-bootstrap 95% intervals.", "",
              "| Variant | parameters | lodo R²w | lodo R²w_c | lodo ΔMAE B1 | lodo ΔMAE N1 | better than B1 | lopo R²w | lopo ΔMAE B1 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in log.iterrows():
        lines.append(f"| {r['variant']} {r['name']} | {r['n_params']} | {r['lodo_R2w']:.3f} | {r['lodo_R2w_c']:.3f} | "
                     f"{r['lodo_dMAE_B1']:+.3f} {r['lodo_CI_B1']} | {r['lodo_dMAE_N1']:+.3f} {r['lodo_CI_N1']} | {r['lodo_better_B1']} | "
                     f"{r['lopo_R2w']:.3f} | {r['lopo_dMAE_B1']:+.3f} {r['lopo_CI_B1']} |")
    v = log[log["variant"].str.startswith("V") & (log["variant"] != "V10")]
    if len(v):
        b = v.loc[v["lodo_R2w"].idxmax()]
        lines += ["", f"## Highest-ranked formula without earlier ratings: {b['variant']} {b['name']}", "",
                  f"- {b['hypothesis']}", f"- parameters (lodo, median across folds): {b['lodo_params']}",
                  f"- lodo: R²w {b['lodo_R2w']:.3f} {b['lodo_R2w_CI']}, ΔMAE versus B1 {b['lodo_dMAE_B1']:+.3f} {b['lodo_CI_B1']}, "
                  f"versus N1 {b['lodo_dMAE_N1']:+.3f} {b['lodo_CI_N1']}"]
    todo = [f"{k} {VARIANTS[k][0]}" for k in VARIANTS if k.startswith("V") and k not in done]
    lines += ["", "## Next step", "",
              ("Next planned variant: " + todo[0]) if todo else "All planned variants are complete. See docs/results.md for the summary."]
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(vid, data):
    res, pars = {}, {}
    for scheme in ("lodo", "lopo"):
        d = data[scheme]
        base = base_preds(d, scheme)
        if vid in BASE_NAMES:
            pred = base[vid]
        else:
            pred, pp = cv(d, scheme, VARIANTS[vid][3])
            pars[scheme] = fmt_params(pp)
        res[scheme] = metrics(d, pred, {k: base[k] for k in ("B1", "N1")})
        path = OUT / f"preds_{scheme}.csv"
        out = pd.read_csv(path) if path.exists() else d[["worker_id", "day", "kind", "t_h", "state"]].copy()
        out[vid] = pred
        out.to_csv(path, index=False)
    name, hyp, npar = BASE_INFO.get(vid) or VARIANTS[vid][:3]
    save_row(vid, name, hyp, npar, res, pars)
    r = res["lodo"]
    print(f"{vid} {name}: lodo R2w {r['R2w']:.3f} {r['R2w_CI']} R2w_c {r['R2w_c']:.3f} MAE {r['MAE']:.3f} "
          f"dB1 {r['dMAE_B1']:+.3f} {r['CI_B1']} dN1 {r['dMAE_N1']:+.3f} {r['CI_N1']} {r['better_B1']} | "
          f"lopo R2w {res['lopo']['R2w']:.3f} dB1 {res['lopo']['dMAE_B1']:+.3f} {res['lopo']['CI_B1']}")
    if pars:
        print("   lodo:", pars["lodo"], "\n   lopo:", pars["lopo"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmds = sys.argv[1:] or ["diag"]
    if cmds == ["diag"]:
        diag()
    else:
        data, _ = load()
        for c in (list(BASE_NAMES) if cmds == ["base"] else cmds):
            run(c, data)
