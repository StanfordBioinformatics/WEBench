# WHY: Analyze near-proportional weight groups and propagate permitted feature summary statistics.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[D[k] for k in ["S","b","A","c","lo","hi"]]
X=np.array(W["calibration"])
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
T=np.column_stack([S,b])
r=np.linalg.norm(T,axis=1)
U=T/r[:,None]
G=U@U.T
nc,labels=connected_components(np.abs(G)>.999, directed=False)
groups=[np.where(labels==k)[0] for k in range(nc)]
print("number of groups", nc, "group sizes",np.unique([len(g) for g in groups],return_counts=True))
print("duplicate groups:")
for g in groups:
    if len(g)>1:
        sg=np.sign(G[g[0],g])
        B=A[:,g]*r[g]
        print(g.tolist(),"orientation",sg.tolist(),"output cos",
              np.round((B.T@B)/(np.linalg.norm(B,axis=0)[:,None]*np.linalg.norm(B,axis=0)[None,:]),5).tolist(),
              "sum norm",np.linalg.norm(B.sum(axis=1)))
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
print("feature mean norm",np.linalg.norm(mu),"cov eigenvalue quantiles",np.quantile(np.linalg.eigvalsh(cov),[0,.1,.25,.5,.75,.9,1]))
print("unit: b, ||W||, mean, sd, mean/sd, ||A||")
for i in range(128):
    print(i,*np.round([b[i],np.linalg.norm(S[i]),m[i],sd[i],m[i]/sd[i],np.linalg.norm(A[:,i])],6))
np.savez("/work/moments.npz",mu=mu,cov=cov,labels=labels)
np.save("/work/probe_inputs.npy",X[:8])
