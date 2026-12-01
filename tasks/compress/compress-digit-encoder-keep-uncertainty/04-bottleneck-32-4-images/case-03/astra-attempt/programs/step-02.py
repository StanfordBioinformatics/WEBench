# WHY: Compute weight geometry and supplied-data moments for a weight-only compression objective.
import numpy as np
z = np.load("/work/source_arrays.npz")
w, m, l, dec = [z[k] for k in ["W", "M", "L", "D2"]]
x = z["X_cal"]
mean = x.mean(0)
cov = (x-mean).T @ (x-mean)/len(x)
for name, a in [("M", m), ("L", l), ("D1",z["D1"]), ("D2",dec)]:
    print(name, "singular values:", np.linalg.svd(a, compute_uv=False))
print("W column energies:\n", np.sum(w*w,axis=0).reshape(8,8))
print("D2 row energies:\n", np.sum(dec*dec,axis=1).reshape(8,8))
print("M latent row energies:",np.sum(m*m,axis=1))
print("L latent row energies:",np.sum(l*l,axis=1))
print("D1 latent column energies:",np.sum(z["D1"]**2,axis=0))
print("hidden sensitivity quantiles:", np.quantile(np.sum(m*m+l*l,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("mean/covariance traces:",mean@mean,np.trace(cov))
print("decoder bias image:\n",z["e2"].reshape(8,8))
np.savez("/work/input_summary.npz", mean=mean, cov=cov, second=cov+np.outer(mean,mean))
