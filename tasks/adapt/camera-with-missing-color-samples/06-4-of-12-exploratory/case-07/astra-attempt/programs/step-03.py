# WHY: Derive a linear reconstruction from camera responses and recovered weight-only moments.
# Diagnostics concern matrices and quadratic forms, not activations on inputs.
import numpy as np
d=np.load("/work/moment_analysis.npz")
K,mu,S,M=[d[k] for k in ("K","mu","S","M")]
Q=M@S@M.T
A=np.linalg.solve(Q,M@S).T
Se=A@M@S
C=(S-Se + (S-Se).T)/2
true=np.einsum("oi,ij,oj->o",K,S,K)
known=np.einsum("oi,ij,oj->o",K,Se,K)
r=known/true
print("Reconstruction A [RGB/site, observed site]:\n",np.round(A,5))
print("Observation covariance eigenvalues:",np.linalg.eigvalsh(Q))
print("Posterior covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Variance explained by filter, percentiles:",
      np.percentile(r,[0,10,25,50,75,90,100]))
print("Mean explained fraction:",r.mean())
importance=np.sum(W["conv2_w"]**2,axis=(0,2,3))*W["bn1_g"]**2
print("conv2-weighted explained fraction:",importance@r/importance.sum())
print("RGB constant-cell reconstruction:\n",
      np.round(A@W["cam_resp"][:,:,0,:].reshape(4,3),4))
print("Total input variance explained:",np.trace(Se)/np.trace(S))
print("Filter number / explained fraction / BN gamma / conv2 norm:")
for i in np.argsort(r)[:20]:
    print(i,round(r[i],4),round(W["bn1_g"][i],4),round(np.sqrt(importance[i]),4))
np.savez("/work/reconstruction.npz",A=A,C=C,r=r,Q=Q)
