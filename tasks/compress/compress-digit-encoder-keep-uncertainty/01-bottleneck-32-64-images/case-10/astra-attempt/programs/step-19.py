# WHY: Analyze only outputs already returned by EXECUTE; do not run or fit a network.
import numpy as np
S = np.load("/work/source_arrays.npz")
X = S["X_cal"]
runs = [np.load(f"/work/pass_{i}.npz") for i in range(1,17)]
print("result keys", runs[0].files)
data = {key: np.concatenate([r[key] for r in runs]) for key in runs[0].files}
np.savez("/work/calibration_results.npz", **data)
t = data["source__outputs"]
mt, lt = t[:,:8], t[:,8:]
rt = np.sum((X-data["source__decoded"])**2, axis=1)
print("Source mean logvar by coordinate", lt.mean(axis=0))
print("Source logvar range", lt.min(), lt.max())
print("Source mean deterministic reconstruction error", rt.mean())
for name in ["moment","diagonal","masked"]:
    o = data[name+"__outputs"]
    ms, ls = o[:,:8], o[:,8:]
    kl = np.sum(np.expm1(lt-ls) + (ms-mt)**2*np.exp(-ls) + ls-lt, axis=1)/16
    rs = np.sum((X-data[name+"__decoded"])**2, axis=1)
    delta = rs-rt
    se = kl.std(ddof=1)/np.sqrt(len(kl))
    rse = delta.std(ddof=1)/np.sqrt(len(delta))/rt.mean()
    print("\n", name)
    print("K mean, 95% mean upper", kl.mean(), kl.mean()+1.96*se)
    print("K quantiles .5 .90 .95 .97 1", np.quantile(kl,[.5,.9,.95,.97,1]))
    print("K counts >.05, >.15", np.sum(kl>.05), np.sum(kl>.15))
    print("deterministic relative reconstruction change, upper",
          delta.mean()/rt.mean(), delta.mean()/rt.mean()+1.96*rse)
    print("mean RMS error", np.sqrt(np.mean((ms-mt)**2)),
          "logvar RMS error", np.sqrt(np.mean((ls-lt)**2)))
    print("decoded mean squared difference",
          np.mean(np.sum((data[name+"__decoded"]-data["source__decoded"])**2,axis=1)))
