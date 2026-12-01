# WHY: Identify algebraically redundant units and quantify affine structure using weights and supplied summary statistics.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load("/work/source_arrays.npz"); st=np.load("/work/data_stats.npz")
B=z["src_W"]; b=z["src_b"]; A=z["src_A"]
mu=st["mean"]; cov=st["cov"]
T=np.column_stack([B,b]); n=np.linalg.norm(T,axis=1); U=T/n[:,None]
sim=U@U.T
ng,labels=connected_components(np.abs(sim)>.9995,directed=False)
groups=[np.where(labels==i)[0] for i in range(ng)]
print("Groups:",ng,"sizes:",np.unique([len(g) for g in groups],return_counts=True))
m=B@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",B,cov,B),0))
print("Pairs: indices, input cosine, output cosine, scaled-A norms, abs-coefficient cancellation ratio, means/SD")
for g in groups:
    if len(g)>1:
        p,q=g
        outcos=A[:,p]@A[:,q]/(np.linalg.norm(A[:,p])*np.linalg.norm(A[:,q]))
        S=A[:,g]*n[g]
        cr=np.linalg.norm(S.sum(axis=1))/sum(np.linalg.norm(S,axis=0))
        print(g.tolist(),np.round(sim[p,q],7),np.round(outcos,6),
              np.round(np.linalg.norm(S,axis=0),5),round(cr,6),
              np.round(m[g]/sd[g],3))
print("Singletons: index, normalized bias, scaled output norm, mean/SD, SD, raw bias")
for g in groups:
    if len(g)==1:
        i=g[0]
        print(i,round(b[i]/n[i],4),round(np.linalg.norm(A[:,i])*n[i],5),
              round(m[i]/sd[i],3),round(sd[i],4),round(b[i],4))
# Covariance-weighted affine linear singular values; this is a weight decomposition, not data fitting.
ev,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
print("Singular values 0.5 A W sqrt(cov):",np.linalg.svd(.5*A@B@root,compute_uv=False))
np.savez("/work/structure.npz",labels=labels,means=m,stds=sd,root=root)
