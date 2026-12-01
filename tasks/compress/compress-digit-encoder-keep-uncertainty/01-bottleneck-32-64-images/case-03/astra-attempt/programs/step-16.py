# WHY: Compare already-built candidates using saved EXECUTE outputs; no network is run.
import numpy as np
import json
src = np.load("/work/pass_1.npz")
T = src["source__outputs"]
TD = src["source__decoded"]
X = np.load("/work/cal0.npy")
rt = np.sum((X-TD)**2, axis=1)
print("Source logvar: mean by coordinate", T[:, 8:].mean(0))
print("Source decoded-mean reconstruction loss:", rt.mean())
print("name                   meanK    p95K     maxK    dec_diff%  dec_SE%  mean_dl")
for j, spec in enumerate(json.load(open("/work/candidates.json"))):
    name = spec["name"]
    z = np.load(f"/work/pass_{j+2}.npz")
    S = z[name+"__outputs"]
    SD = z[name+"__decoded"]
    mt, lt, ms, ls = T[:,:8], T[:,8:], S[:,:8], S[:,8:]
    dl = ls-lt
    k = np.sum(np.expm1(-dl) + dl + (ms-mt)**2*np.exp(-ls), axis=1)/16
    dr = np.sum((X-SD)**2, axis=1)-rt
    print(f"{name:22s} {k.mean():.6f} {np.quantile(k,.95):.6f} {k.max():.6f}"
          f" {100*dr.mean()/rt.mean():9.4f} {100*dr.std(ddof=1)/4/rt.mean():8.4f}"
          f" {dl.mean():8.5f}")
