# WHY: Analyze signed weight groups and the affine term from the ReLU-to-absolute identity.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
w,b,a,c=[S[k] for k in ("src_W","src_b","src_A","src_c")]
p=np.column_stack((w,b)); pn=np.linalg.norm(p,axis=1); u=p/pn[:,None]
D=np.sqrt(np.maximum(0,2-2*np.abs(np.clip(u@u.T,-1,1))))
n,lab=connected_components(D<.03,directed=False)
groups=[np.flatnonzero(lab==k).tolist() for k in range(n)]
cancel=[]
print("groups",len(groups))
for g in groups:
    if len(g)>1:
        signs=np.sign(p[g]@p[g[0]])
        coeff=a[:,g]*pn[g]
        ratio=np.linalg.norm(coeff.sum(axis=1))/np.linalg.norm(coeff,axis=0).sum()
        print(g,"orientation",signs,"output sum ratio",ratio)
        if ratio<.03: cancel.extend(g)
positive=[5,6,10,23,25,37,43,56,68,78,79,89]
negative=[104,123]
variable=[i for i in range(128) if i not in positive+negative]
H=.5*a[:,variable]@w[variable]+a[:,positive]@w[positive]
bias=c+.5*a[:,variable]@b[variable]+a[:,positive]@b[positive]
print("cancel",cancel)
print("affine singular values",np.linalg.svd(H,compute_uv=False))
print("affine covariance-scaled singular values",np.linalg.svd(H@M["root"],compute_uv=False))
print("carrier A singular values",np.linalg.svd(a[:,positive],compute_uv=False))
print("carrier normalized Gram",np.round((a[:,positive].T@a[:,positive])/np.outer(np.linalg.norm(a[:,positive],axis=0),np.linalg.norm(a[:,positive],axis=0)),3))
print("affine bias",bias)
np.savez("/work/structure.npz",labels=lab,positive=positive,negative=negative,cancel=cancel,H=H,bias=bias)
