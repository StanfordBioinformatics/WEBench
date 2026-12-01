# WHY: Summarize stored EXECUTE outputs for the fixed-construction diagnostics,
# without changing any factors or executing a network.
import numpy as np
import hashlib
S = np.load("/work/source_arrays.npz")
cal = np.load("/work/calibration_results.npz")
folds = np.load("/work/validation_indices.npy")
o = np.empty_like(cal["source__outputs"])
dec = np.empty_like(cal["source__decoded"])
for f, ix in enumerate(folds):
    r = np.load(f"/work/pass_{17+f}.npz")
    o[ix] = r[f"validation_{f}__outputs"]
    dec[ix] = r[f"validation_{f}__decoded"]
t = cal["source__outputs"]
mt, lt = t[:,:8], t[:,8:]
ms, ls = o[:,:8], o[:,8:]
kl = np.sum(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt,axis=1)/16
rt = np.sum((S["X_cal"]-cal["source__decoded"])**2,axis=1)
rs = np.sum((S["X_cal"]-dec)**2,axis=1)
delta = rs-rt
print("Held-out diagnostic K mean:",kl.mean())
print("K empirical quantiles .50 .90 .95 .97 1:",np.quantile(kl,[.5,.90,.95,.97,1]))
print("K counts above .05 and .15:",np.sum(kl>.05),np.sum(kl>.15))
print("Deterministic reconstruction relative change:",delta.mean()/rt.mean())
print("Per-fold K means:",[kl[ix].mean() for ix in folds])
print("These are pooled diagnostics of four different models, not a hidden-test confidence interval.")
digest = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest=="1ba4b0259b3820000d4da52312a5d76e8ab06ca50c2a76abccbf8c99638b64a0"
print("Frozen answer unchanged:",digest)
np.savez("/work/heldout_diagnostics.npz", K=kl, deterministic_delta=delta)
