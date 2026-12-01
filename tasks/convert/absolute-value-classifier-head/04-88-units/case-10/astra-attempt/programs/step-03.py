# WHY: Measure ranks of analytically derived affine weight matrices and count remaining hinge directions.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; mu=T["mu"]; cov=T["cov"]
n=np.linalg.norm(S,axis=1); Q=S/n[:,None]; B=A*n[None,:]
adj=np.abs(Q@Q.T)>.999
ng,lab=connected_components(adj,directed=False)
groups=[np.flatnonzero(lab==k) for k in range(ng)]
cancel=[g for g in groups if len(g)>1 and np.linalg.norm(B[:,g].sum(axis=1))<.01]
on=np.flatnonzero(b/n>1.3)
off=np.array([16,38,67])
print("groups",ng,"pairs",[g.tolist() for g in groups if len(g)>1])
print("cancel",[g.tolist() for g in cancel],"on",on,"off",off)
eig,vec=np.linalg.eigh(cov); root=(vec*np.sqrt(np.maximum(eig,0)))@vec.T
for name,off_use in [("none",np.array([],dtype=int)),("off",off)]:
    L=.5*A@S + .5*A[:,on]@S[on] - .5*A[:,off_use]@S[off_use]
    s=np.linalg.svd(L,compute_uv=False)
    sm=np.linalg.svd(L@root,compute_uv=False)
    print(name,"raw spectrum",s,"summary-weighted spectrum",sm)
    print(name,"rank residual RMS by k",[(k,float(np.sqrt(np.sum(sm[k:]**2)/12))) for k in range(4,13)])
print("hinge counts with on/off affine",ng-len(cancel)-len(on)-len(off))
print("on output normalized weight products")
print(B[:,on].T@B[:,on])
np.savez("/work/structure.npz",labels=lab,on=on,off=off,cancel=np.concatenate(cancel))
