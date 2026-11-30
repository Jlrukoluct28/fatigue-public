"""Build the NetEaseCrowd response table. A gap of at least six hours starts a shift. Gaps of at least five minutes within a shift count as breaks. Cross-fitted difficulty combines task, worker and task-type error rates on the logit scale."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "neteasecrowd"
OUT = ROOT / "data" / "processed" / "fatigue_dataset.csv.gz"

BREAK_GAP_S = 300
SHIFT_GAP_S = 6 * 3600
N_FOLDS = 5
TASK_PRIOR, WORKER_PRIOR = 2, 20  # Use pseudocounts to shrink rates toward the task-type average.
EPS = 1e-3


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def out_of_fold_error(df, key, fold):
    """Estimate smoothed errors without rows from the same fold."""
    total, in_fold = df.groupby(key)["err"], df.groupby(key + [fold])["err"]
    errors = total.transform("sum") - in_fold.transform("sum")
    count = total.transform("count") - in_fold.transform("count")
    return errors, count


def add_difficulty(df):
    df["err"] = 1 - df["is_correct"]
    df["wfold"] = df["worker_id"] % N_FOLDS
    df["tfold"] = df["task_id"] % N_FOLDS
    e_c = df.groupby("capability")["err"].transform("mean")

    s, n = out_of_fold_error(df, ["task_id"], "wfold")
    df["task_err"] = (s + TASK_PRIOR * e_c) / (n + TASK_PRIOR)
    s, n = out_of_fold_error(df, ["worker_id", "capability"], "tfold")
    df["worker_err"] = (s + WORKER_PRIOR * e_c) / (n + WORKER_PRIOR)

    z = logit(df["task_err"]) + logit(df["worker_err"]) - logit(e_c)
    df["difficulty"] = 1 / (1 + np.exp(-z))
    assert df["difficulty"].notna().all(), "difficulty contains NaN"
    return df.drop(columns=["err", "wfold", "tfold"])


def add_sequence(df):
    df = df.sort_values(["worker_id", "completeTime"], kind="stable").reset_index(drop=True)
    g = df.groupby("worker_id")
    gap = g["completeTime"].diff() / 1000

    new_shift = gap.isna() | (gap >= SHIFT_GAP_S)
    df["shift_num"] = new_shift.groupby(df["worker_id"]).cumsum()
    df["shift_id"] = df["worker_id"].astype(str) + "_" + df["shift_num"].astype(str)

    is_break = (gap >= BREAK_GAP_S) & ~new_shift
    df["rest_s"] = gap.where(is_break)
    df["h_before_break"] = g["difficulty"].shift().where(is_break)  # h_i^{jk}
    df["rt_s"] = gap.where(gap < BREAK_GAP_S)  # The first task of a shift and the first task after a break have no response-time proxy.

    s = df.groupby(["worker_id", "shift_num"])
    df["n_tasks_shift"] = s.cumcount() + 1  # |V_j^t|
    df["cum_h_shift"] = s["difficulty"].cumsum()  # Σh_ij
    df["n_tasks_worker"] = g["difficulty"].transform("size")
    df["timestamp"] = pd.to_datetime(df["completeTime"], unit="ms").dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    return df.drop(columns=["completeTime", "shift_num"])


def main():
    df = pd.concat((pd.read_csv(f) for f in sorted(RAW.glob("part_*.csv"))), ignore_index=True)
    df = df.rename(columns={"workerId": "worker_id", "taskId": "task_id", "tasksetId": "taskset_id"})
    df["is_correct"] = (df["answer"] == df["truth"]).astype(int)
    df = df.drop(columns=["answer", "truth"])
    df = add_sequence(add_difficulty(df))
    cols = [
        "worker_id", "shift_id", "timestamp", "taskset_id", "task_id", "capability",
        "difficulty", "task_err", "worker_err", "n_tasks_shift", "cum_h_shift",
        "rest_s", "h_before_break", "is_correct", "rt_s", "n_tasks_worker",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(OUT, index=False, na_rep="NULL", float_format="%.5f")
    print(f"{len(df)} rows, {df['worker_id'].nunique()} workers, "
          f"{df['shift_id'].nunique()} shifts, {df['rest_s'].notna().sum()} breaks -> {OUT}")


if __name__ == "__main__":
    main()
