# WHY: Analyze EXECUTE results for existing candidates; do not evaluate any network in Python.
import numpy as np
s = np.load("/work/source_arrays.npz")
x = s["X_cal"]
def recorded(path):
    f = np.load(path)
    print(path, f.files)
    return {k.split("__")[-1]: f[k] for k in f.files}
t = recorded("/work/pass_1.npz")
mu, ell = t["outputs"][:,:8], t["outputs"][:,8:]
print("Source logvar quantiles:", np.quantile(ell,[0,.1,.5,.9,1]))
print("Source mean-decoded MSE sum:", np.mean(np.sum((t["decoded"]-x)**2,axis=1)))
for no,name in [(2,"biased_angle"),(3,"spatial"),(4,"decoder")]:
    a = recorded(f"/work/pass_{no}.npz")
    mup, lp = a["outputs"][:,:8], a["outputs"][:,8:]
    K = np.sum(np.exp(ell-lp)+(mup-mu)**2*np.exp(-lp)-1+lp-ell,axis=1)/16
    rt = np.sum((t["decoded"]-x)**2,axis=1)
    rs = np.sum((a["decoded"]-x)**2,axis=1)
    print(name, "K mean/max", K.mean(), K.max(), "K values", K)
    print("mean/logvar RMS errors", np.sqrt(np.mean((mup-mu)**2)), np.sqrt(np.mean((lp-ell)**2)))
    print("mean-decoded loss relative change", (rs-rt).mean()/rt.mean(),
          "decoded discrepancy", np.mean(np.sum((a["decoded"]-t["decoded"])**2,axis=1)))
