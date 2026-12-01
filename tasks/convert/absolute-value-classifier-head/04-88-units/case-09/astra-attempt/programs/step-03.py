# WHY: Form algebraic affine terms and analyze their ranks, alongside weight-only pair compression errors.
import numpy as np
z=np.load("/work/source_arrays.npz"); S,b,A,c=[z[k] for k in ("S","b","A","c")]
st=np.load("/work/stats.npz"); mu,cov=st["mean"],st["cov"]
T=np.c_[S,b]; r=np.linalg.norm(T,axis=1); U=T/r[:,None]; D=U@U.T
pairs=[(i,j) for i in range(128) for j in range(i+1,128) if abs(D[i,j])>.999]
used=set(sum(([i,j] for i,j in pairs),[]))
groups=[list(p) for p in pairs]+[[i] for i in range(128) if i not in used]
cancel=[g for g in groups if len(g)==2 and np.linalg.norm((A[:,g]*r[g]).sum(1))<.01]
pos=[14,24,39,45,61,66,69,75,79,90,95,101]
dead=[0,51,124,87,108,46,38,86,32,47]
print("pairs",len(pairs),"groups",len(groups),"cancel",cancel,"positive",pos)
K=np.linalg.cholesky(cov)
for desc, rem in [("all",[]),("positive-affine",pos),("positive-affine and dead dropped",pos+dead)]:
    keep=[i for i in range(128) if i not in rem and all(i not in g for g in cancel)]
    B=.5*A[:,keep]@S[keep]+(A[:,pos]@S[pos] if pos[0] in rem else 0)
    print(desc)
    print("B sv",np.linalg.svd(B,compute_uv=False))
    print("B covariance sv",np.linalg.svd(B@K,compute_uv=False))
print("positive A singular values",np.linalg.svd(A[:,pos],compute_uv=False))
# Lipschitz coefficient discrepancy after simple weighted row merging.
for g in groups:
 if len(g)>1:
    signs=np.sign(D[g[0],g]); weights=np.linalg.norm(A[:,g],axis=0)*r[g]
    u=(weights[:,None]*signs[:,None]*U[g]).sum(0)/weights.sum()
    delta=T[g]-r[g,None]*signs[:,None]*u
    bound=np.sqrt(np.einsum("ij,jk,ik->i",delta[:,:128],cov,delta[:,:128])+(delta[:,:128]@mu+delta[:,128])**2)
    print("merge",g,"sign",signs.astype(int),"moment-Lipschitz bound",np.linalg.norm(A[:,g],axis=0)@bound/np.sqrt(12))
np.savez("/work/structure.npz",pairs=np.array(pairs),positive=np.array(pos),dead=np.array(dead),cancel=np.array(cancel))
