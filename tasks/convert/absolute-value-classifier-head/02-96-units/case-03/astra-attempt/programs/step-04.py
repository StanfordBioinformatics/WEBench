# WHY: Construct two predetermined algebraic conversions, without fitting to any network evaluations.
import numpy as np
from pathlib import Path
B=np.c_[W["src_W"],W["src_b"]]; A=W["src_A"]
pairs=np.load("/work/structural_pairs.npz")["pairs"].astype(int)
n=np.linalg.norm(B,axis=1)
G=A*n
cancel=[]; merge=[]
for i,j,sgn in pairs:
    cos=G[:,i]@G[:,j]/np.linalg.norm(G[:,i])/np.linalg.norm(G[:,j])
    (cancel if cos<-.99 else merge).append((int(i),int(j),int(sgn)))
paired=set(pairs[:,:2].ravel())
single=sorted(set(range(128))-paired)
ratio=B[:,-1]/np.linalg.norm(B[:,:128],axis=1)
positive=np.where(ratio>.8)[0]
lo,hi=W["box_lo"],W["box_hi"]
lower=np.maximum(B[:,:128],0)@lo+np.minimum(B[:,:128],0)@hi+B[:,-1]
bound=np.linalg.norm(A,axis=0)*np.maximum(-lower,0)
lin_bias=positive[np.argsort(ratio[positive])[-9:]]
lin_box=positive[np.argsort(bound[positive])[:9]]
def build(path, linear):
    linear=set(map(int,linear))
    cs=[]; bs=[]
    for i in single:
        if i not in linear:
            cs.append(.5*A[:,i]); bs.append(B[i])
    errors=[]
    for i,j,sgn in merge:
        # In regions where the aligned signs agree, this tensor is the exact linear operator.
        T=.5*(np.outer(A[:,i],B[i])+sgn*np.outer(A[:,j],B[j]))
        uu,ss,vv=np.linalg.svd(T,full_matrices=False)
        cs.append(uu[:,0]*ss[0]); bs.append(vv[0])
        errors.append(ss[1])
    C0=np.stack(cs,axis=1); B0=np.stack(bs)
    assert len(bs)==84
    # Exact affine part of every source ReLU, plus the positive-side replacement for selected units.
    F=.5*A@B
    ids=np.array(sorted(linear))
    F+=.5*A[:,ids]@B[ids]
    L=F[:,:128]
    minimum=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shifts=1-minimum
    V=np.r_[B0[:,:128],L]
    d=np.r_[B0[:,-1],shifts]
    C=np.c_[C0,np.eye(12)]
    e=W["src_c"]+F[:,-1]-shifts
    np.savez(path,V=V.astype(np.float64),d=d.astype(np.float64),C=C.astype(np.float64),e=e.astype(np.float64))
    print(path,"linearized",sorted(linear),"retained positive-bias",sorted(set(positive)-linear))
    print("shapes",V.shape,d.shape,C.shape,e.shape,"max magnitude",max(np.max(np.abs(t)) for t in [V,d,C,e]),"largest rank-one tensor residual",max(errors))
build("/work/candidate_bias.npz",lin_bias)
build("/work/candidate_box.npz",lin_box)
Path("/work/answer.npz").write_bytes(Path("/work/candidate_box.npz").read_bytes())
np.save("/work/inputs_first8.npy",W["calibration"][:8])
np.save("/work/inputs_first5.npy",W["calibration"][:5])
np.savez("/work/design_manifest.npz",cancel=np.array(cancel),merge=np.array(merge),linear_bias=lin_bias,linear_box=lin_box,positive=positive)
print("cancelled pairs",cancel)
