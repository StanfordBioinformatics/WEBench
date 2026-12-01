# WHY: Compare affine weight tensors for proportionality and compute permitted mean/covariance summaries, without evaluating any network on individual inputs.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load("/work/source_arrays.npz")
S=z["src_W"]; b=z["src_b"]; A=z["src_A"]; X=z["calibration"]
mu=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/data_summary.npz",mean=mu,cov=cov)
P=np.column_stack([S,b])
norm=np.linalg.norm(P,axis=1)
Q=P/norm[:,None]
cos=Q@Q.T
dist=np.sqrt(np.maximum(0,2-2*np.abs(cos)))
np.fill_diagonal(dist,np.inf)
ii,jj=np.triu_indices(128,1)
order=np.argsort(dist[ii,jj])
print("Closest affine-weight pairs: i,j,distance,sign,A cosine")
an=np.linalg.norm(A,axis=0)
for t in order[:65]:
    i,j=ii[t],jj[t]
    print(i,j,round(dist[i,j],7),int(np.sign(cos[i,j])),round(A[:,i]@A[:,j]/(an[i]*an[j]),6))
for tol in [0.001,0.003,0.01,0.03,0.1]:
    n,lab=connected_components(dist<tol,directed=False)
    print("tol",tol,"components",n,"groups",[np.flatnonzero(lab==k).tolist() for k in range(n) if np.sum(lab==k)>1])
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
print("Largest absolute mean / std ratios (summary projections only):")
for i in np.argsort(-np.abs(m)/sd)[:40]:
    print(i, "mean",round(m[i],6),"std",round(sd[i],6),"ratio",round(m[i]/sd[i],4))
print("Covariance eigenvalues:",np.linalg.eigvalsh(cov)[::-1])
