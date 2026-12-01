# WHY: Compare already-built candidates using EXECUTE results; no network is run.
import numpy as np
X = np.load("/work/cal.npy")[:8]
src = np.load("/work/pass_1.npz")
print("pass keys", src.files)
t = src["source__outputs"][:8]
dt = src["source__decoded"][:8]
print("source logvar range/mean:", t[:,8:].min(),t[:,8:].max(),t[:,8:].mean(axis=0))
print("source deterministic reconstruction MSE per image", np.sum((X-dt)**2,axis=1).mean())
for p in range(2,6):
    out = np.load(f"/work/pass_{p}.npz")
    for key in out.files:
        if not key.endswith("__outputs"):
            continue
        name = key[:-len("__outputs")]
        s = out[key]
        ds = out[name+"__decoded"]
        muerr=s[:,:8]-t[:,:8]
        dl=s[:,8:]-t[:,8:]
        K=np.sum(np.expm1(-dl)+dl+muerr**2*np.exp(-s[:,8:]),axis=1)/16
        recdiff=np.sum((X-ds)**2-(X-dt)**2,axis=1)
        print(name, "KL mean,max", K.mean(),K.max(),
              "mu RMSE",np.sqrt(np.mean(muerr**2)),
              "logvar RMSE",np.sqrt(np.mean(dl**2)),
              "decoded difference energy", np.mean(np.sum((ds-dt)**2,axis=1)),
              "deterministic rec relative delta",recdiff.mean()/np.mean(np.sum((X-dt)**2,axis=1)))
