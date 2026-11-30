"""Evaluate fatigue-related components on OSF and EEG data and summarize Cognitive Fatigue records when available."""
import json

import numpy as np
import pandas as pd

from prereg_core import OUT, ROOT, SEED

RAW = ROOT / "data" / "raw"
N_BOOT = 5000
INF = float("inf")


def hms(s):
    if pd.isna(s) or not str(s).strip():
        return np.nan
    p = [float(x) for x in str(s).split(":")]
    return p[0] + p[1] / 60 + (p[2] / 3600 if len(p) > 2 else 0)


def boot(d_per_unit, n_per_unit, seed=SEED):
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, len(d_per_unit), size=(N_BOOT, len(d_per_unit)))
    bd = d_per_unit[bi].sum(1) / n_per_unit[bi].sum(1)
    return d_per_unit.sum() / n_per_unit.sum(), np.quantile(bd, 0.025), np.quantile(bd, 0.975)


def table(err, unit, ref, names):
    u, idx = np.unique(unit, return_inverse=True)
    n = np.bincount(idx).astype(float)
    rows = []
    for m in names:
        d, lo, hi = boot(np.bincount(idx, err[m] - err[ref]), n)
        rows.append({"model": m, "loss": err[m].mean(), f"d_{ref}": d, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ OSF
def osf_load():
    d = RAW / "osf_z9wm8"
    sr = pd.read_csv(d / "selfreportData.txt", sep="\t")
    sr["t"] = sr["time"].map(hms)
    app = pd.read_csv(d / "appData.csv").drop_duplicates(["pp", "day"])
    for c in ("startWork", "endWork", "startBreak", "endBreak"):
        app[c] = app[c].map(hms)
    sr = sr.merge(app[["pp", "day", "startWork", "endWork", "startBreak", "endBreak"]], on=["pp", "day"], how="left")
    sr = sr.dropna(subset=["fatigue", "t", "startWork"]).sort_values(["pp", "day", "t"]).reset_index(drop=True)
    lg = pd.read_csv(d / "loggingData.txt", sep="\t", encoding="cp1252")
    lg["t"], lg["dur"] = lg["time"].map(hms), lg["duration"].map(hms)
    lg = lg.dropna(subset=["t", "dur"])
    phone = []
    for pp, day, t in zip(sr["pp"], sr["day"], sr["t"]):
        s = lg[(lg["pp"] == pp) & (lg["day"] == day) & (lg["t"] < t) & (lg["t"] >= t - 1)]
        phone.append(60 * s["dur"].sum())
    sr["phone_min"] = phone
    sr["hours"] = (sr["t"] - sr["startWork"]).clip(lower=0)
    g = sr.groupby(["pp", "day"])
    sr["f0"] = g["fatigue"].transform("first")
    sr["is_first"] = g.cumcount() == 0
    sr["pd"] = sr["pp"].astype(str) + "_" + sr["day"].astype(str)
    return sr


def osf_state(sr, tau):
    t, s, sb, eb = (sr[c].to_numpy() for c in ("t", "startWork", "startBreak", "endBreak"))
    has = ~np.isnan(sb) & ~np.isnan(eb) & (eb > sb)
    sb, eb = np.where(has, sb, np.inf), np.where(has, eb, np.inf)
    w_b = np.clip(np.minimum(t, sb) - s, 0, None)
    r = np.clip(np.minimum(t, eb) - sb, 0, None)
    dec = np.ones(len(t)) if np.isinf(tau) else np.exp(-np.where(np.isfinite(r), r, 0) / tau)
    return w_b * dec + np.clip(t - eb, 0, None)


def fe_fit_predict(X, y, who, train, test):
    ids, idx = np.unique(who[train], return_inverse=True)
    n = np.bincount(idx)
    M = np.column_stack([y[train], X[train]])
    mu = np.column_stack([np.bincount(idx, M[:, k]) / n for k in range(M.shape[1])])
    C = M - mu[idx]
    b = np.linalg.lstsq(C[:, 1:], C[:, 0], rcond=None)[0] if X.shape[1] else np.zeros(0)
    pos = np.searchsorted(ids, who[test])
    m = mu[pos]
    pred = m[:, 0] + (X[test] - m[:, 1:]) @ b
    sse = ((C[:, 0] - C[:, 1:] @ b) ** 2).sum()
    return pred, b, sse


def osf_run():
    sr = osf_load()
    ev = ~sr["is_first"].to_numpy()
    y, who, pday = sr["fatigue"].to_numpy(float), sr["pp"].to_numpy(), sr["pd"].to_numpy()
    days_per = sr.groupby("pp")["day"].nunique()
    keep = sr["pp"].map(days_per).to_numpy() >= 2
    taus = [0.25, 0.5, 1, 2, 4, 8, INF]
    feats = {
        "O0 participant baseline": lambda: np.empty((len(sr), 0)),
        "O1 + hours since work began": lambda: sr[["hours"]].to_numpy(),
        "O2 + log(1 + hours)": lambda: np.log1p(sr[["hours"]].to_numpy()),
        "O3 = O1 + first rating of the day (F0)": lambda: sr[["hours", "f0"]].to_numpy(),
        "O5 = O3 + phone minutes in the previous hour": lambda: sr[["hours", "f0", "phone_min"]].to_numpy(),
    }
    X = {k: f() for k, f in feats.items()}
    for tau in taus:
        X[f"O4 tau={tau}"] = np.column_stack([osf_state(sr, tau), sr["f0"].to_numpy()])
    pred = {k: np.full(len(sr), np.nan) for k in list(feats) + ["O4 break decay (tau fitted on training data)", "O4 tau=inf"]}
    coefs, tau_sel = {k: [] for k in feats}, []
    for d in np.unique(pday[keep & ev]):
        te = (pday == d) & ev
        tr = (pday != d) & ev & keep
        if not np.isin(who[te], who[tr]).all():
            continue
        for k in feats:
            pred[k][te], b, _ = fe_fit_predict(X[k], y, who, tr, te)
            coefs[k].append(b)
        best = min(taus, key=lambda t: fe_fit_predict(X[f"O4 tau={t}"], y, who, tr, te)[2])
        tau_sel.append(best)
        pred["O4 break decay (tau fitted on training data)"][te] = fe_fit_predict(X[f"O4 tau={best}"], y, who, tr, te)[0]
        pred["O4 tau=inf"][te] = fe_fit_predict(X["O4 tau=inf"], y, who, tr, te)[0]
    ok = ~np.isnan(pred["O0 participant baseline"])
    err = {k: np.abs(y[ok] - v[ok]) for k, v in pred.items()}
    names = list(pred)
    t0 = table(err, who[ok], "O0 participant baseline", names)
    t1 = table(err, who[ok], "O1 + hours since work began", names)
    t2 = table(err, who[ok], "O4 tau=inf", names)
    out = t0.merge(t1.drop(columns="loss"), on="model", suffixes=("", "_vsO1")).merge(
        t2.drop(columns="loss"), on="model", suffixes=("", "_vsO4inf"))
    out = out.rename(columns={"loss": "MAE"})
    out.to_csv(OUT / "osf_metrics.csv", index=False)
    info = {
        "participants": int(len(np.unique(who[ok]))), "evaluated ratings": int(ok.sum()), "participant-days": int(len(np.unique(pday[ok]))),
        "scale": "0-100", "fatigue_sd": float(y[ok].std()),
        "O1 slope in points per hour (median across folds)": float(np.median([c[0] for c in coefs["O1 + hours since work began"]])),
        "O3 coefficients [hours, F0] (median)": [float(v) for v in np.median(np.array(coefs["O3 = O1 + first rating of the day (F0)"]), axis=0)],
        "O5 phone-minute coefficient (median)": float(np.median([c[2] for c in coefs["O5 = O3 + phone minutes in the previous hour"]])),
        "selected tau by fold": {str(t): int(tau_sel.count(t)) for t in taus},
        "days with a break": int(sr.drop_duplicates("pd")["startBreak"].notna().sum()),
        "ratings after a break": int((sr["t"] > sr["endBreak"]).sum()),
    }
    (OUT / "osf_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print("=== OSF z9wm8 (MAE, scale 0-100)\n" + out.round(3).to_string(index=False))
    print(json.dumps(info, indent=1, ensure_ascii=False))


def eeg_run():
    t = pd.read_csv(ROOT / "data" / "interim" / "eeg_driving_trials.csv").sort_values(["session_id", "t_rel_s"])
    t = t[t["rt_s"] > 0].reset_index(drop=True)
    t["y"] = np.log(t["rt_s"])
    t["min"] = t["t_rel_s"] / 60
    rank = t.groupby("session_id").cumcount() / t.groupby("session_id")["y"].transform("size")
    t["base"] = rank < 0.10
    lvl = t[t["base"]].groupby("session_id")["y"].mean()
    t["off"] = t["session_id"].map(lvl)
    d = t[~t["base"]].reset_index(drop=True)
    y, off, subj, m = d["y"].to_numpy(), d["off"].to_numpy(), d["worker_id"].to_numpy(), d["min"].to_numpy()
    taus = [5, 10, 20, 40, 80]
    forms = {"E1 + minutes (linear)": lambda x: x, "E2 + log(1 + minutes)": np.log1p}
    forms.update({f"sat{tau}": (lambda x, tau=tau: 1 - np.exp(-x / tau)) for tau in taus})
    pred = {k: np.full(len(d), np.nan) for k in ["E0 session baseline", "E1 + minutes (linear)", "E2 + log(1 + minutes)", "E3 + saturation (tau fitted on training data)"]}
    tau_sel, slopes = [], []
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        pred["E0 session baseline"][te] = off[te] + (y[tr] - off[tr]).mean()
        fits = {}
        for k, f in forms.items():
            A = np.column_stack([np.ones(tr.sum()), f(m[tr])])
            b = np.linalg.lstsq(A, y[tr] - off[tr], rcond=None)[0]
            fits[k] = (b, ((y[tr] - off[tr] - A @ b) ** 2).mean())
        for k in ("E1 + minutes (linear)", "E2 + log(1 + minutes)"):
            b = fits[k][0]
            pred[k][te] = off[te] + b[0] + b[1] * forms[k](m[te])
        slopes.append(fits["E1 + minutes (linear)"][0][1])
        best = min((f"sat{tau}" for tau in taus), key=lambda k: fits[k][1])
        tau_sel.append(int(best[3:]))
        b = fits[best][0]
        pred["E3 + saturation (tau fitted on training data)"][te] = off[te] + b[0] + b[1] * forms[best](m[te])
    err = {k: (y - v) ** 2 for k, v in pred.items()}
    out = table(err, subj, "E0 session baseline", list(pred)).rename(columns={"loss": "MSE_log_rt"})
    out2 = table(err, subj, "E1 + minutes (linear)", list(pred))
    out = out.merge(out2.drop(columns="loss"), on="model", suffixes=("", "_vsE1"))
    out.to_csv(OUT / "eeg_metrics.csv", index=False)
    info = {"participants": int(len(np.unique(subj))), "sessions": int(d["session_id"].nunique()), "evaluated trials": int(len(d)),
            "session length in minutes (median)": float(t.groupby("session_id")["min"].max().median()),
            "log RT change per 10 minutes (median across folds)": float(10 * np.median(slopes)),
            "reaction time increase per hour (%)": float(100 * (np.exp(60 * np.median(slopes)) - 1)),
            "selected tau (min)": {str(k): tau_sel.count(k) for k in taus}}
    (OUT / "eeg_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n=== EEG driving (MSE log RT)\n" + out.round(4).to_string(index=False))
    print(json.dumps(info, indent=1, ensure_ascii=False))


def cog_run():
    d = RAW / "cognitive_fatigue"
    rows = []
    for f in sorted(d.glob("D2_S*_PB_description.json")):
        pb = json.loads(f.read_text(encoding="utf-8"))
        sid = f.name.split("_")[1]
        bl = pb.get("Baseline", {})
        tasks = []
        for part in pb.get("ECG lesson", {}).values():
            tasks.append(part["Task"])
        for key in ("Corsi-Block", "Mensa"):
            tasks += pb.get(key, {}).get("Task", [])
        dur = sum(b - a for a, b in tasks) / 60
        span = (bl["Last"][0] - min(a for a, _ in tasks)) / 60 if "Last" in bl and tasks else np.nan
        rows.append({"subject": sid, "tasks": len(tasks), "work_min": dur, "span_min": span,
                     "breaks": len(bl.get("Between Tasks", []))})
    if rows:
        r = pd.DataFrame(rows)
        r.to_csv(OUT / "cogfatigue_description.csv", index=False)
        print("\n=== Cognitive Fatigue: descriptive summary (no confirmatory tests)\n" + r.round(1).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    OUT.mkdir(parents=True, exist_ok=True)
    osf_run()
    eeg_run()
    cog_run()
