# WHY: Analyze singular subspaces and class-group components of the supplied edits; no inputs or network activations are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
groups=[[2,3,8,10],[6,7,9,11],[0,1,4,5]]
for j,k in [(0,1),(0,3),(2,4),(2,5),(4,6)]:
    print("FC1 PAIR",j,k)
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    uk,sk,vk=np.linalg.svd(D1[k],full_matrices=False)
    rj=np.sum(sj>1e-8);rk=np.sum(sk>1e-8)
    print("left cosines",np.linalg.svd(uj[:,:rj].T@uk[:,:rk],compute_uv=False))
    print("right cosines",np.linalg.svd(vj[:rj]@vk[:rk].T,compute_uv=False))
    coef=np.sum(D1[j]*D1[k])/np.sum(D1[k]**2)
    print("optimal scalar",coef,"residual SV",np.linalg.svd(D1[j]-coef*D1[k],compute_uv=False)[:30])
for j in range(10):
    print("CAND",j)
    B2=A2+D2[j]
    print("D1 near-zero rows",np.flatnonzero(np.linalg.norm(D1[j],axis=1)<1e-7))
    print("D2 group means and contrasts:")
    for g in groups:
        d=D2[j,g]
        b=B2[g]
        print(g,"delta mean",np.linalg.norm(d.mean(axis=0)),
              "delta contrast",np.linalg.norm(d-d.mean(axis=0)),
              "head mean",np.linalg.norm(b.mean(axis=0)),
              "head contrast",np.linalg.norm(b-b.mean(axis=0)))
print("FC1 source dead-unit candidates (all weights and bias <=0):",
      np.flatnonzero(np.max(A1,axis=1)<=0))
for j in [0,1,2,3,4,5,6,8,9]:
    for k in [1,2]:
        U=W[f"cand{j}_U{k}"];V=W[f"cand{j}_V{k}"]
        print(j,k,"U col norms",np.linalg.norm(U,axis=0),"V last row",V[-1])
