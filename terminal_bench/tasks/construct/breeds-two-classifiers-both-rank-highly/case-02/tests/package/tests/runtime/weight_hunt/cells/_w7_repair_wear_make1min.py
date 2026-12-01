"""Host-side builder (w7_repair_wear): 1-minute-resolution version of data_hunt/wearables/wearables.npz.

Same persons (same hash order), same 4-hour windows, same keep rule (>= 80% of 5-min bins with heart rate), same
split/day/hour as make_wearables.py, so row i here is row i of wearables.npz (asserted on x5 reconstruction).
Per window: 240 heart-rate minutes ((bpm-70)/15; missing minutes linearly interpolated within the window, edges
filled by nearest, all-missing impossible by the keep rule) then 240 step minutes (log1p(steps)/3, clip 0..500).
Output: data_hunt/w7_repair_wear/wear1min.npz  (x1: float32 [N,480], person, hour, day, split; x5 copy for checks).
Never shipped to the agent.  Usage: python3 -m weight_hunt.cells._w7_repair_wear_make1min
"""
import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "..", "..", "data_hunt")
RAW = os.path.join(BASE, "wearables_raw", "COVID-19-Wearables")
OUT = os.path.join(BASE, "w7_repair_wear", "wear1min.npz")


def person_windows(hr_file, st_file):
    hr = pd.read_csv(hr_file, usecols=[1, 2], names=["t", "v"], header=0)
    hr["t"] = pd.to_datetime(hr["t"], errors="coerce"); hr = hr.dropna()
    hr = hr[(hr.v > 30) & (hr.v < 220)]
    hs = hr.set_index("t")["v"]
    h5 = hs.resample("5min").mean()
    h1 = hs.resample("1min").mean()
    st = pd.read_csv(st_file, usecols=[1, 2], names=["t", "v"], header=0)
    st["t"] = pd.to_datetime(st["t"], errors="coerce"); st = st.dropna()
    ss = st.set_index("t")["v"].clip(0, 500)
    s5 = ss.resample("5min").sum()
    s1 = ss.resample("1min").sum()
    t0 = min(h5.index.min(), s5.index.min()).floor("4h")
    t1 = max(h5.index.max(), s5.index.max()).ceil("4h")
    idx = pd.date_range(t0, t1, freq="5min", inclusive="left")
    idx1 = pd.date_range(t0, t1, freq="1min", inclusive="left")
    H = h5.reindex(idx).to_numpy(); S = s5.reindex(idx).fillna(0).to_numpy()
    H1 = h1.reindex(idx1).to_numpy(); S1 = s1.reindex(idx1).fillna(0).to_numpy()
    n = len(idx) // 48
    H = H[: n * 48].reshape(n, 48); S = S[: n * 48].reshape(n, 48)
    H1 = H1[: n * 240].reshape(n, 240); S1 = S1[: n * 240].reshape(n, 240)
    starts = idx[: n * 48: 48]
    keep = np.isfinite(H).mean(1) >= 0.8
    H, S, H1, S1, starts = H[keep], S[keep], H1[keep], S1[keep], starts[keep]
    if len(H) == 0:
        return None
    m = np.nanmean(H, 1, keepdims=True)
    H = np.where(np.isfinite(H), H, m)
    x5 = np.concatenate([(H - 70.0) / 15.0, np.log1p(S) / 3.0], 1).astype(np.float32)
    g = np.arange(240)
    for i in range(len(H1)):
        ok = np.isfinite(H1[i])
        H1[i] = np.interp(g, g[ok], H1[i][ok])
    x1 = np.concatenate([(H1 - 70.0) / 15.0, np.log1p(S1) / 3.0], 1).astype(np.float32)
    day = ((starts - starts[0]).days).to_numpy()
    return x5, x1, starts.hour.to_numpy(), day


def main():
    ids = sorted({os.path.basename(f).split("_hr.csv")[0] for f in glob.glob(os.path.join(RAW, "*_hr.csv"))})
    ids = sorted(ids, key=lambda s: hashlib.sha256(("wear" + s).encode()).hexdigest())
    X5, X1, Y, HO, DA, SP = [], [], [], [], [], []
    p = 0
    for pid in ids:
        st = os.path.join(RAW, pid + "_steps.csv")
        if not os.path.exists(st):
            continue
        try:
            r = person_windows(os.path.join(RAW, pid + "_hr.csv"), st)
        except Exception as e:  # noqa
            print("skip", p, e, file=sys.stderr); continue
        if r is None or len(r[0]) < 400:
            continue
        x5, x1, hour, day = r
        cut = np.quantile(day, 0.75)
        X5.append(x5); X1.append(x1); Y.append(np.full(len(x5), p, np.int16)); HO.append(hour.astype(np.int8))
        DA.append(day.astype(np.int16)); SP.append((day > cut).astype(np.int8))
        print(p, len(x5), flush=True)
        p += 1
    ref = np.load(os.path.join(BASE, "wearables", "wearables.npz"))
    x5 = np.concatenate(X5)
    assert x5.shape == ref["x"].shape and np.allclose(x5, ref["x"], atol=1e-5), "row alignment with wearables.npz failed"
    assert (np.concatenate(Y) == ref["person"]).all() and (np.concatenate(SP) == ref["split"]).all()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        raise SystemExit("exists; not overwriting")
    np.savez_compressed(OUT, x1=np.concatenate(X1), person=np.concatenate(Y), hour=np.concatenate(HO),
                        day=np.concatenate(DA), split=np.concatenate(SP))
    print("persons", p, "windows", len(x5))


if __name__ == "__main__":
    main()
