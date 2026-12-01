# WHY: Analyze near-duplicate weight groups and affine-rank costs using permitted data summaries.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
X=np.asarray(W["calibration"]); mean=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
T=np.column_stack([S,b]); norms=np.linalg.norm(T,axis=1); U=T/norms[:,None]
corr=U@U.T
for th in [.999,.9995,.9998,.9999,.99995]:
    n,lab=connected_components(np.abs(corr)>th,directed=False)
    print("threshold",th,"groups",n,"group sizes",np.unique(np.bincount(lab),return_counts=True))
n,lab=connected_components(np.abs(corr)>.9998,directed=False)
groups=[np.where(lab==i)[0] for i in range(n)]
print("groups:",[g.tolist() for g in groups])
mu=S@mean+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
print("rows with |mean|/sd > 2:")
for i in np.argsort(-np.abs(mu)/np.maximum(sd,1e-15)):
    if abs(mu[i])/sd[i] > 2:
        print(int(i),"mean",mu[i],"sd",sd[i],"b",b[i],"A-norm",np.linalg.norm(A[:,i]),
              "W-norm",np.linalg.norm(S[i]),"group",groups[lab[i]].tolist())
print("mean and covariance summary",np.linalg.norm(mean),np.trace(cov))
B=.5*A@S
val,Q=np.linalg.eigh(cov); L=Q*np.sqrt(np.maximum(val,0))
print("affine B singular values",np.linalg.svd(B,compute_uv=False))
print("cov weighted B singular values",np.linalg.svd(B@L,compute_uv=False))
print("A singular values",np.linalg.svd(A,compute_uv=False))
np.savez("/work/moments.npz",mean=mean,cov=cov,root=L,mu=mu,sd=sd,groups=lab)
