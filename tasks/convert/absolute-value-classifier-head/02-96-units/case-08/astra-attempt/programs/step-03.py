# WHY: Compute weight-space margins using only calibration mean/covariance, not individual activations.
import numpy as np
s=np.load("/work/source_arrays.npz")
t=np.load("/work/weight_analysis.npz")
M,b,A=(s[k] for k in ["src_W","src_b","src_A"])
mu,cov=t["mean"],t["cov"]
mean=M@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",M,cov,M),0))
z=mean/np.maximum(sd,1e-15)
lab=t["groups"]
print("All units, ordered by absolute standardized margin:")
for i in np.argsort(-np.abs(z)):
    g=np.where(lab==lab[i])[0]
    print(f"{i:3d} group={g.tolist()} b={b[i]:9.5f} mean={mean[i]:9.5f} "
          f"sd={sd[i]:8.5f} z={z[i]:8.3f} Anorm={np.linalg.norm(A[:,i]):8.5f} "
          f"box=[{t['lower'][i]:.3f},{t['upper'][i]:.3f}]")
np.savez("/work/margins.npz", mean=mean, sd=sd, z=z)
