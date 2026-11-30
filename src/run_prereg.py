"""Run named stages of the preregistered analysis. Run validation before test to create frozen.json, or use a frozen configuration supplied by the release."""
import json
import sys
from itertools import product

import numpy as np
import pandas as pd

from prereg_core import (OUT, SEED, States, auc, boot_delta, boot_p, build, expit, fit, loss, predict)

INF = float("inf")
GRID = {
    "M4": [dict(lam=a, n0=b, kappa=c) for a, b, c in product(
        [0.001, 0.003, 0.01, 0.03, 0.1, 1], [0, 25, 100, 400, 1600, 6400], [0, 0.1, 1, 10, 100])],
    "M6": [dict(tau=t) for t in [0.005, 0.02, 0.05, 0.15, 0.5, 1.5, 5, 15, 50, 150, INF]],
    "M7": [dict(n_p=a, tau_p=b) for a, b in product([3, 10, 30, 100, 300, 1000], [0.02, 0.1, 0.3, 1, 3, 10, INF])],
    "M12": [dict(tau_e=t) for t in [0.25, 1, 4, 16, 64, INF]],
    "AR": [dict(hl=h) for h in [5, 20, 80, 320]],
}
GRID_EXT = {
    "M4": [dict(lam=a, n0=b, kappa=c) for a, b, c in product(
        [0.001, 0.003, 0.01, 0.03, 0.1, 1, 10, 100], [0, 25, 100, 400, 1600, 6400, 25600, 102400],
        [0, 0.1, 1, 10, 100, 1000, 10000]) if a > 1 or b > 6400 or c > 100],
    "M6": [dict(tau=t) for t in [0.001, 0.0002]],
    "M7": [dict(n_p=a, tau_p=b) for a, b in product(
        [3, 10, 30, 100, 300, 1000, 3000, 10000], [0.001, 0.005, 0.02, 0.1, 0.3, 1, 3, 10, INF]) if a > 1000 or b < 0.02],
}
EXPLORE = {"X6": "M6", "X7": "M7"}
TARGETS = (("err", True), ("log_rt", False))
ORDER = ["M0", "M1", "M2", "M3", "M4", "M6", "M6n", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "M14", "AR", "X6", "X7"]
N_EXTRA = {"M0": 0, "M1": 1, "M2": 2, "M3": 2, "M4": 5, "M6": 3, "M6n": 3, "M7": 4, "M8": 6, "M9": 3, "M10": 4,
           "M11": 6, "M12": 3, "M13": 10, "M14": 11, "AR": 3, "X6": 3, "X7": 4}


class Lab:
    def __init__(self, df, strict=False):
        self.df, self.S = df, States(df, strict)
        self.part, self.late = df["part"].to_numpy(), df["late"].to_numpy()
        self.wid = df["w"].to_numpy()
        self.rel = df["task_rel"].to_numpy()
        self.base = {
            "n": np.log1p(df["n_shift"].to_numpy()),
            "min": np.log1p(df["min_shift_prev"].to_numpy()),
            "run": np.log1p(self.S.n_run()),
            "sw": df["switch"].to_numpy().astype(float),
            "tsr": np.log1p(df["n_tset_run"].to_numpy()),
        }
        hr = df["hour"].to_numpy() * 2 * np.pi / 24
        self.base.update(s1=np.sin(hr), c1=np.cos(hr), s2=np.sin(2 * hr), c2=np.cos(2 * hr))
        self.cache = {}

    def rows(self, part, tgt):
        m = (self.part == part) & self.late
        if tgt == "log_rt":
            m &= ~np.isnan(self.df["log_rt"].to_numpy())
        return np.flatnonzero(m)

    def state(self, kind, **p):
        key = (kind, tuple(sorted(p.items())))
        if key not in self.cache:
            S = self.S
            self.cache[key] = {"orig": lambda: S.orig(**p), "A": lambda: S.A(p["tau"]), "An": lambda: S.A(p["tau"], False),
                               "B": lambda: S.B(**p), "E": lambda: S.E(p["tau_e"]),
                               "Ax": lambda: S.A(p["tau"], short=False), "Bx": lambda: S.B(**p, short=False)}[kind]()
            if len(self.cache) > 12:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def feats(self, model, hp, tgt):
        b = self.base
        nuis = [b[k] for k in ("n", "min", "run", "sw", "tsr", "s1", "c1", "s2", "c2")]
        if model in ("M0", "M1"):
            return []
        if model == "M2":
            return [b["n"]]
        if model == "M3":
            return [b["min"]]
        if model == "M4":
            return [self.state("orig", **hp)]
        if model == "M6":
            return [self.state("A", **hp)]
        if model == "M6n":
            return [self.state("An", **hp)]
        if model == "M7":
            return [self.state("B", **hp)]
        if model == "M8":
            return [self.state("A", tau=hp["tau"]), self.state("B", n_p=hp["n_p"], tau_p=hp["tau_p"])]
        if model == "M9":
            return [b["n"], b["run"]]
        if model == "M10":
            return [b["n"], b["sw"], b["tsr"]]
        if model == "M11":
            return [b["n"], b["s1"], b["c1"], b["s2"], b["c2"]]
        if model == "M12":
            return [self.state("E", **hp)]
        if model == "X6":
            return [self.state("Ax", **hp)]
        if model == "X7":
            return [self.state("Bx", **hp)]
        if model == "M13":
            return nuis
        if model == "M14":
            kind = {"M4": "orig", "M6": "A", "M12": "E"}[hp["src"]]
            return nuis + [self.state(kind, **hp["hp"])]
        if model == "AR":
            resid = self.df[tgt].to_numpy() - (expit(self.df["off_err"].to_numpy()) if tgt == "err"
                                               else self.df["off_log_rt"].to_numpy())
            return [self.S.ewma(resid, hp["hl"])]
        raise KeyError(model)

    def run(self, model, hp, tgt, binary, eval_part):
        tr, ev = self.rows("train", tgt), self.rows(eval_part, tgt)
        y, off = self.df[tgt].to_numpy(), self.df[f"off_{tgt}"].to_numpy()
        cols = [] if model == "M0" else [self.rel] + self.feats(model, hp, tgt)
        Xtr, Xev = [], []
        for c in cols:
            m, s = c[tr].mean(), c[tr].std() or 1.0
            Xtr.append((c[tr] - m) / s)
            Xev.append((c[ev] - m) / s)
        Xtr = np.column_stack(Xtr) if cols else np.empty((len(tr), 0))
        Xev = np.column_stack(Xev) if cols else np.empty((len(ev), 0))
        b = fit(Xtr, y[tr].astype(float), off[tr], binary)
        p = predict(b, Xev, off[ev], binary)
        return loss(y[ev].astype(float), p, binary), b, p


def edge(model, hp, grid):
    out = []
    for k, v in hp.items():
        vals = sorted({g[k] for g in grid})
        if len(vals) > 1 and v in (vals[0], vals[-1]) and not np.isinf(v):
            out.append(f"{k}={v}")
    return out


def stage_val(lab):
    OUT.mkdir(parents=True, exist_ok=True)
    frozen, n_cfg = {}, 0
    for tgt, binary in TARGETS:
        hps, grid_log = {}, []
        for m, grid in GRID.items():
            grid = grid + GRID_EXT.get(m, [])
            for mm in ({"M6": ["M6", "M6n", "X6"], "M7": ["M7", "X7"]}.get(m, [m])):
                res = []
                for hp in grid:
                    l = lab.run(mm, hp, tgt, binary, "val")[0].mean()
                    res.append((l, hp))
                    grid_log.append({"target": tgt, "model": mm, **hp, "val_loss": l})
                    n_cfg += 1
                best = min(res, key=lambda r: r[0])[1]
                hps[mm] = {"hp": best, "edge": edge(mm, best, grid)}
                print(f"[{tgt}] {mm}: {best} edge={hps[mm]['edge']}", flush=True)
        res = []
        for g in GRID["M6"] + GRID_EXT.get("M6", []):
            hp = {**g, **hps["M7"]["hp"]}
            l = lab.run("M8", hp, tgt, binary, "val")[0].mean()
            res.append((l, hp))
            grid_log.append({"target": tgt, "model": "M8", **hp, "val_loss": l})
            n_cfg += 1
        best = min(res, key=lambda r: r[0])[1]
        hps["M8"] = {"hp": best, "edge": edge("M8", {"tau": best["tau"]}, GRID["M6"] + GRID_EXT.get("M6", []))}
        cand = {m: lab.run(m, hps[m]["hp"], tgt, binary, "val")[0].mean() for m in ("M4", "M6", "M12")}
        src = min(cand, key=cand.get)
        hps["M14"] = {"hp": {"src": src, "hp": hps[src]["hp"]}, "edge": hps[src]["edge"]}
        for m in ORDER:
            hps.setdefault(m, {"hp": {}, "edge": []})
            n_cfg += m not in GRID and m not in ("M6n", "M8", "X6", "X7")
        pd.DataFrame(grid_log).to_csv(OUT / f"val_grid_{tgt}.csv", index=False)
        table, losses = evaluate(lab, hps, tgt, binary, "val")
        table.to_csv(OUT / f"val_metrics_{tgt}.csv", index=False)
        print(table.to_string(index=False), flush=True)
        wid = lab.wid[lab.rows("val", tgt)]
        cands = [m for m in ORDER if m != "AR" and m not in EXPLORE]
        best_m = min(cands, key=lambda m: losses[m].mean())
        se = boot_delta(losses[best_m], losses["M2"], wid)[3]
        ok = [m for m in cands if losses[m].mean() <= losses[best_m].mean() + se]
        chosen = min(ok, key=lambda m: (N_EXTRA[m], losses[m].mean()))
        d, lo, hi, _ = boot_delta(losses[chosen], losses["M2"], wid)
        if not (hi < 0):
            chosen = "M2"
        frozen[tgt] = {"hps": hps, "best_by_loss": best_m, "chosen": chosen, "se_best": se}
        print(f"[{tgt}] minimum loss: {best_m}; selected by the one-standard-error rule: {chosen}", flush=True)
    frozen["n_configs"] = int(n_cfg)
    (OUT / "frozen.json").write_text(json.dumps(frozen, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    print("validation configurations evaluated:", n_cfg)


def evaluate(lab, hps, tgt, binary, part):
    ev = lab.rows(part, tgt)
    y, wid = lab.df[tgt].to_numpy()[ev].astype(float), lab.wid[ev]
    losses, coefs, aucs = {}, {}, {}
    for m in ORDER:
        l, b, p = lab.run(m, hps[m]["hp"], tgt, binary, part)
        losses[m], coefs[m] = l, b
        aucs[m] = auc(y, p) if binary else np.nan
    rows = []
    for m in ORDER:
        d, lo, hi, _ = boot_delta(losses[m], losses["M2"], wid)
        u, idx = np.unique(wid, return_inverse=True)
        macro = (np.bincount(idx, losses[m] - losses["M2"]) / np.bincount(idx)).mean()
        rows.append({"model": m, "loss": losses[m].mean(), "AUC": aucs[m], "d_M2": d, "d_M2_pct": 100 * d / losses["M2"].mean(),
                     "ci_lo": lo, "ci_hi": hi, "d_M2_macro": macro, "n_params": N_EXTRA[m], "hp": json.dumps(hps[m]["hp"], default=str),
                     "edge": ";".join(hps[m]["edge"]), "coef_std": json.dumps([round(float(v), 5) for v in coefs[m]]),
                     "n_rows": len(ev), "n_workers": len(np.unique(wid))})
    return pd.DataFrame(rows), losses


def parse_hps(raw):
    def fix(o):
        if isinstance(o, dict):
            return {k: fix(v) for k, v in o.items()}
        return float("inf") if o in ("inf", "Infinity") else o
    return fix(raw)


def stage_test(lab):
    frozen = parse_hps(json.loads((OUT / "frozen.json").read_text(encoding="utf-8")))
    conf = []
    for tgt, binary in TARGETS:
        hps, chosen = frozen[tgt]["hps"], frozen[tgt]["chosen"]
        table, losses = evaluate(lab, hps, tgt, binary, "test")
        table.to_csv(OUT / f"test_metrics_{tgt}.csv", index=False)
        print(f"\n=== TEST {tgt}\n" + table.drop(columns=["hp", "coef_std"]).to_string(index=False), flush=True)
        wid = lab.wid[lab.rows("test", tgt)]
        for name, a, b in (("validation-selected model vs M2", chosen, "M2"), ("M4 vs M2", "M4", "M2"),
                           ("M7 vs M2", "M7", "M2"), ("M14 vs M13", "M14", "M13")):
            d, lo, hi, _ = boot_delta(losses[a], losses[b], wid)
            conf.append({"target": tgt, "comparison": name, "a": a, "b": b, "delta": d, "delta_pct": 100 * d / losses[b].mean(),
                         "ci_lo": lo, "ci_hi": hi, "p_boot": boot_p(losses[a], losses[b], wid)})
    strict = Lab(lab.df, strict=True)
    rows = []
    for tgt, binary in TARGETS:
        hps = frozen[tgt]["hps"]
        wid = lab.wid[lab.rows("test", tgt)]
        ref = strict.run("M2", {}, tgt, binary, "test")[0]
        for m in ("M6", "M7", "M8", "M9", "M12", "M13", "M14", "X6", "X7"):
            l = strict.run(m, hps[m]["hp"], tgt, binary, "test")[0]
            d, lo, hi, _ = boot_delta(l, ref, wid)
            rows.append({"target": tgt, "model": m, "d_M2": d, "d_M2_pct": 100 * d / ref.mean(), "ci_lo": lo, "ci_hi": hi})
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "test_strict.csv", index=False)
    print("\n=== strict sensitivity analysis (test)\n" + st.to_string(index=False))
    eff = []
    for tgt, binary in TARGETS:
        tr = lab.rows("train", tgt)
        b = lab.run("M2", {}, tgt, binary, "test")[1]
        sd = lab.base["n"][tr].std()
        step = b[2] / sd * (np.log1p(1000) - np.log1p(10))
        base_p = lab.df["err"].to_numpy()[tr].mean()
        eff.append({"target": tgt, "coef_std": b[2], "sd_log1p_n": sd, "shift_10_to_1000_tasks_logit_or_log_rt": step,
                    "effect_original_units": (expit(np.log(base_p / (1 - base_p)) + step) - base_p) * 100 if binary
                    else (np.exp(step) - 1) * 100,
                    "units": "percentage points in error rate" if binary else "% response time"})
    pd.DataFrame(eff).to_csv(OUT / "test_effect_M2.csv", index=False)
    print("\n" + pd.DataFrame(eff).to_string(index=False))
    c = pd.DataFrame(conf)
    order = np.argsort(c["p_boot"].to_numpy())
    adj, run_max = np.empty(len(c)), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(c) - rank) * c["p_boot"].iloc[i]))
        adj[i] = run_max
    c["p_holm"] = adj
    c.to_csv(OUT / "test_confirmatory.csv", index=False)
    print("\n=== confirmatory comparisons (test)\n" + c.to_string(index=False))


def main():
    stages = sys.argv[1:] or ["diag", "val", "test", "other", "bot", "figs"]
    df = build(use_cache="--rebuild" not in stages)
    if "diag" in stages:
        import prereg_diag
        prereg_diag.main(df)
    if "val" in stages or "test" in stages:
        lab = Lab(df)
        if "val" in stages:
            stage_val(lab)
        if "test" in stages:
            stage_test(lab)
    if "other" in stages:
        import prereg_other
        prereg_other.osf_run(), prereg_other.eeg_run(), prereg_other.cog_run()
    if "bot" in stages:
        import prereg_bot
        prereg_bot.main()
    if "figs" in stages:
        import prereg_figures
        prereg_figures.main()


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    main()
