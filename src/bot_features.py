"""Build one feature row per Telegram-bot fatigue rating. Normalize task difficulty from h_plan, accumulate completed tasks and rest, and use the morning rating as F0."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "bot"
OUT = ROOT / "data" / "processed" / "bot_observations.csv"
MAX_BREAK_MIN = 180
H_SCALE = 10.0


def main():
    days = pd.read_csv(RAW / "days.csv")
    tasks = pd.read_csv(RAW / "tasks.csv")
    breaks = pd.read_csv(RAW / "breaks.csv")
    obs = pd.read_csv(RAW / "observations.csv")
    for df, cols in ((tasks, ["t_start", "t_end"]), (breaks, ["t_start", "t_end"]), (obs, ["ts"])):
        for c in cols:
            df[c] = pd.to_datetime(df[c], utc=True)

    tasks["h"] = tasks["h_plan"] / H_SCALE
    breaks["h_prev"] = breaks["prev_h_plan"] / H_SCALE
    for i, b in breaks[breaks["h_prev"].isna()].iterrows():
        prev = tasks[(tasks["worker_id"] == b["worker_id"]) & (tasks["day"] == b["day"])
                     & (tasks["t_end"] <= b["t_start"])]
        breaks.loc[i, "h_prev"] = prev.sort_values("t_end")["h"].iloc[-1] if len(prev) else np.nan
    breaks["valid"] = (breaks["rest_min"] <= MAX_BREAK_MIN) & breaks["h_prev"].notna()

    rows = []
    for _, o in obs.iterrows():
        same_day = (tasks["worker_id"] == o["worker_id"]) & (tasks["day"] == o["day"])
        done = tasks[same_day & (tasks["t_end"] <= o["ts"])]
        br = breaks[(breaks["worker_id"] == o["worker_id"]) & (breaks["day"] == o["day"])
                    & (breaks["t_end"] <= o["ts"]) & breaks["valid"]]
        rows.append({
            "n_done": len(done),
            "sum_h": done["h"].sum(),
            "R_min": float(np.sum(np.exp(-br["h_prev"]) * br["rest_min"])),
            "rest_min_day": br["rest_min"].sum(),
        })
    feat = pd.concat([obs.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    day_cols = days[["worker_id", "day", "morning_state", "sleep_h", "sleep_q"]]
    feat = feat.drop(columns=["morning_state", "sleep_h", "sleep_q"]).merge(day_cols, on=["worker_id", "day"], how="left")
    feat["F0"] = feat["morning_state"].fillna(0)
    feat["work_h"] = feat["work_min_day"] / 60
    feat["is_eval"] = (feat["kind"] != "morning").astype(int)

    cols = ["worker_id", "day", "day_idx", "ts", "hour_local", "kind", "task_id", "state", "is_eval",
            "n_done", "sum_h", "R_min", "rest_min_day", "work_h", "F0", "morning_state", "sleep_h", "sleep_q"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feat[cols].sort_values(["worker_id", "ts"]).to_csv(OUT, index=False)

    ev = feat[feat["is_eval"] == 1]
    print(f"{len(feat)} ratings, evaluated {len(ev)} ({ev['worker_id'].nunique()} participants) -> {OUT}")
    print(f"valid breaks {int(breaks['valid'].sum())} of {len(breaks)} "
          f"(longer than {MAX_BREAK_MIN} min: {int((breaks['rest_min'] > MAX_BREAK_MIN).sum())}, "
          f"with no preceding difficulty: {int(breaks['h_prev'].isna().sum())})")
    print("evaluation ratings with R > 0:", int((ev["R_min"] > 0).sum()), "  with n_done > 0:", int((ev["n_done"] > 0).sum()))


if __name__ == "__main__":
    main()
