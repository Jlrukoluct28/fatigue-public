"""Extract lane-departure and response events from the public EEG driving archive. Use HTTP range requests to fetch event files and write one row per trial to data/interim/eeg_driving_trials.csv."""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests
import scipy.io as sio

ARTICLE = "https://api.figshare.com/v2/articles/7666055"
OUT = Path(__file__).resolve().parent.parent / "data" / "interim" / "eeg_driving_trials.csv"
DEVIATION, RESP_ON, RESP_OFF = {"251": "left", "252": "right"}, "253", "254"


class RangeFile(io.RawIOBase):
    """Expose a seekable HTTP resource using range requests."""

    def __init__(self, url, session):
        self.s, self.pos = session, 0
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        self.url = r.url
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if self.pos >= end:
            return b""
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=120)
        r.raise_for_status()
        self.pos = end
        return r.content

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def trials_from_set(raw, session_id):
    eeg = sio.loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)["EEG"]
    srate = float(eeg.srate)
    ev = [(str(e.type), float(e.latency) / srate) for e in eeg.event]
    rows, i = [], 0
    while i < len(ev):
        typ, t = ev[i]
        if typ in DEVIATION:
            resp_on = resp_off = None
            j = i + 1
            while j < len(ev) and ev[j][0] not in DEVIATION:
                if ev[j][0] == RESP_ON and resp_on is None:
                    resp_on = ev[j][1]
                elif ev[j][0] == RESP_OFF and resp_on is not None and resp_off is None:
                    resp_off = ev[j][1]
                j += 1
            rows.append({
                "session_id": session_id, "t_rel_s": t, "direction": DEVIATION[typ],
                "rt_s": None if resp_on is None else resp_on - t,
                "response_duration_s": None if resp_off is None else resp_off - resp_on,
            })
            i = j
        else:
            i += 1
    return rows, float(eeg.pnts) / srate


def main():
    files = requests.get(ARTICLE, timeout=60).json()["files"]
    s = requests.Session()
    out = []
    for f in sorted(files, key=lambda f: f["name"]):
        sid = f["name"].removesuffix(".set.zip")
        try:
            zf = zipfile.ZipFile(RangeFile(f["download_url"], s))
            member = next(n for n in zf.namelist() if n.endswith(".set") and not n.endswith("/"))
            rows, dur = trials_from_set(zf.read(member), sid)
        except Exception as e:  # Continue when an individual session cannot be read.
            print(f"SKIP {sid}: {type(e).__name__}: {e}", flush=True)
            continue
        for r in rows:
            r["worker_id"] = "eeg_" + sid.split("_")[0]
            r["session_duration_s"] = dur
        out += rows
        print(f"{sid}: {len(rows)} trials", flush=True)
    df = pd.DataFrame(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()
