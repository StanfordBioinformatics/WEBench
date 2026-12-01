# WHY: Analyze row proportionality and propagated first/second moments only; no per-vector network evaluations.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=np.load("/work/source_arrays.npz")
M,b,A=(S[k] for k in ["src_W","src_b","src_A"])
X=S["calibration"]
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/data_moments.npz", mean=mu, covariance=cov)
R=np.column_stack([M,b])
Q=R/np.linalg.norm(R,axis=1)[:,None]
cos=Q@Q.T
ng,lab=connected_components(np.abs(cos)>0.9999,directed=False)
groups=[np.flatnonzero(lab==i) for i in range(ng)]
print("augmented groups:",ng,"sizes:",[len(g) for g in groups if len(g)>1])
for g in groups:
    if len(g)>1:
        r=g[0]
        t=R[g]@R[r]/(R[r]@R[r])
        print("group",g,"scales",t, "A cos",
              (A[:,g[0]]@A[:,g[-1]])/
              (np.linalg.norm(A[:,g[0]])*np.linalg.norm(A[:,g[-1]])))
Qw=M/np.linalg.norm(M,axis=1)[:,None]
cw=Qw@Qw.T
np.fill_diagonal(cw,0)
print("W-only extra high alignments:")
for i in range(128):
    for j in range(i+1,128):
        if abs(cw[i,j])>0.995 and lab[i]!=lab[j]:
            print(i,j,"W cosine",cw[i,j],"biases",b[[i,j]])
mm=M@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",M,cov,M),0))
rat=mm/np.maximum(sd,1e-300)
print("i: Wnorm, bias, Anorm, propagated mean, std, mean/std, group size")
for i in np.argsort(-np.abs(rat)):
    print(f"{i:3d}: {np.linalg.norm(M[i]):.5f} {b[i]:+.5f} "
          f"{np.linalg.norm(A[:,i]):.5f} {mm[i]:+.5f} {sd[i]:.5f} "
          f"{rat[i]:+.3f} {np.sum(lab==lab[i])}")
np.savez("/work/structure.npz", labels=lab, moment_mean=mm, moment_std=sd)
