"""Evaluate frozen NetEaseCrowd models on restricted Telegram-bot data. Fit only the linear mapping to the 0–10 rating scale, using training days."""
import json
import math

import numpy as np
import pandas as pd

from prereg_core import OUT, ROOT, SEED
from prereg_other import fe_fit_predict
from run_prereg import parse_hps

RAW = ROOT / "data" / "raw" / "bot"
N_BOOT = 2000


def decay(r, tau):
    return 1.0 if (tau is None or math.isinf(tau) or r <= 0) else math.exp(-r / tau)


def states(day_tasks, ts, hp):
    """Compute daily states at the rating time from tasks completed by that time."""
    F = P = E = 0.0
    last_end, h_prev = None, 0.0
    tau, n_p, tau_p, tau_e = hp.get("tau"), hp.get("n_p"), hp.get("tau_p"), hp.get("tau_e")
    for t0, t1, h in day_tasks:
        if t1 > ts:
            continue
        if last_end is not None:
            r = max(0.0, (t0 - last_end) / 3600.0)
            F *= decay(r, None if tau is None else tau * math.exp(h_prev))
            P *= decay(r, tau_p)
            E *= decay(r, tau_e)
        F += h
        P = (P + 1) * (math.exp(-1.0 / n_p) if n_p else 1.0)
        E += (t1 - t0) / 3600.0
        last_end, h_prev = t1, h
    if last_end is not None:
        r = max(0.0, (ts - last_end) / 3600.0)
        F *= decay(r, None if tau is None else tau * math.exp(h_prev))
        P *= decay(r, tau_p)
        E *= decay(r, tau_e)
    return F, P, E


def model_columns(model, hp):
    if model in ("M0", "M1", "M2"):
        return [], [], "equivalent to B-M2"
    if model in ("M6", "M6n"):
        return ["F"], [], ""
    if model == "M7":
        return ["P"], [], ""
    if model == "M8":
        return ["F", "P"], [], ""
    if model == "M12":
        return ["E"], [], ""
    if model == "M9":
        return ["n"], ["tasks after a break of at least 300 s: every bot task follows a break"], ""
    if model in ("M10", "M11", "M13", "M14", "M3", "M4"):
        return ["n"], [f"features for {model} (task set / time of day / shift minutes) were omitted"], ""
    return [], [], ""


def main():
    frozen = parse_hps(json.loads((OUT / "frozen.json").read_text(encoding="utf-8")))
    obs = pd.read_csv(RAW / "observations.csv")
    tasks = pd.read_csv(RAW / "tasks.csv")
    days = pd.read_csv(RAW / "days.csv")
    obs, tasks, days = (d[d["worker_id"] != "P01"].copy() for d in (obs, tasks, days))
    obs["ts_s"] = pd.to_datetime(obs["ts"], utc=True).astype("int64") / 1e9
    for c in ("t_start", "t_end"):
        tasks[c + "_s"] = pd.to_datetime(tasks[c], utc=True).astype("int64") / 1e9
    tasks["h"] = tasks["h_plan"] / 10.0
    tasks = tasks.dropna(subset=["h", "t_start_s", "t_end_s"])
    by_day = {k: sorted(zip(g["t_start_s"], g["t_end_s"], g["h"]), key=lambda x: x[1])
              for k, g in tasks.groupby(["worker_id", "day"])}
    morning = days.set_index(["worker_id", "day"])["morning_state"]
    obs = obs[obs["kind"] != "morning"].dropna(subset=["state"]).reset_index(drop=True)
    obs["f0_raw"] = [morning.get((w, d), np.nan) for w, d in zip(obs["worker_id"], obs["day"])]
    obs["n"] = [sum(t1 <= ts for _, t1, _ in by_day.get((w, d), [])) for w, d, ts in zip(obs["worker_id"], obs["day"], obs["ts_s"])]
    nd = obs.groupby("worker_id")["day"].nunique()
    obs = obs[obs["worker_id"].map(nd) >= 2].reset_index(drop=True)

    y, who = obs["state"].to_numpy(float), obs["worker_id"].to_numpy()
    pday = (obs["worker_id"] + "_" + obs["day"].astype(str)).to_numpy()
    specs, notes = {"B-M2": ["n"]}, []
    for tgt in ("err", "log_rt"):
        m = frozen[tgt]["chosen"]
        hp = frozen[tgt]["hps"][m]["hp"]
        cols, dropped, same = model_columns(m, hp)
        name = f"B-best ({m}, selected using {'errors' if tgt == 'err' else 'response time'})"
        st = np.array([states(by_day.get((w, d), []), ts, hp) for w, d, ts in zip(obs["worker_id"], obs["day"], obs["ts_s"])])
        for j, c in enumerate(("F", "P", "E")):
            obs[f"{c}_{tgt}"] = st[:, j]
        specs[name] = [c if c == "n" else f"{c}_{tgt}" for c in cols] or ["n"]
        var = {c: float(obs[c].std()) for c in specs[name]}
        notes.append({"target": tgt, "model": m, "parameters": hp, "columns": specs[name], "omitted": dropped,
                      "note": same, "state SD in bot data": var})
    obs["n"] = np.log1p(obs["n"])

    pred = {k: np.full(len(obs), np.nan) for k in specs}
    for d in np.unique(pday):
        te, tr = pday == d, pday != d
        if not np.isin(who[te], who[tr]).all():
            continue
        f0 = obs["f0_raw"].to_numpy().copy()
        tr_days = obs[tr].drop_duplicates(["worker_id", "day"])
        own = tr_days[tr_days["worker_id"] == who[te][0]]["f0_raw"].mean()
        fill = own if not np.isnan(own) else tr_days["f0_raw"].mean()
        f0 = np.where(np.isnan(f0), np.where(who == who[te][0], fill, tr_days["f0_raw"].mean()), f0)
        for k, cols in specs.items():
            X = np.column_stack([f0] + [obs[c].to_numpy(float) for c in cols])
            X = X[:, [True] + [X[tr, j].std() > 1e-12 for j in range(1, X.shape[1])]]
            pred[k][te] = fe_fit_predict(X, y, who, tr, te)[0]
    ok = ~np.isnan(pred["B-M2"])
    u, idx = np.unique(who[ok], return_inverse=True)
    n = np.bincount(idx).astype(float)
    bi = np.random.default_rng(SEED).integers(0, len(u), size=(N_BOOT, len(u)))
    rows = []
    for k in specs:
        e, e0 = np.abs(y[ok] - pred[k][ok]), np.abs(y[ok] - pred["B-M2"][ok])
        dd = np.bincount(idx, e - e0)
        bd = dd[bi].sum(1) / n[bi].sum(1)
        rows.append({"model": k, "MAE": e.mean(), "RMSE": float(np.sqrt(((y[ok] - pred[k][ok]) ** 2).mean())),
                     "d_MAE_vs_B-M2": dd.sum() / n.sum(), "ci_lo": np.quantile(bd, .025), "ci_hi": np.quantile(bd, .975),
                     "participants outperforming B-M2": f"{int((dd < 0).sum())}/{len(u)}"})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bot_final.csv", index=False)
    info = {"participants": int(len(u)), "ratings": int(ok.sum()), "participant-days": int(len(np.unique(pday[ok]))),
            "tasks after protocol exclusion": int(len(tasks)), "models": notes}
    (OUT / "bot_final_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(out.round(3).to_string(index=False))
    print(json.dumps(info, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
