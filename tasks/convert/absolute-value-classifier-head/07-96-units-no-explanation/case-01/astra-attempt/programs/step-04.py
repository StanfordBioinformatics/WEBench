# WHY: Construct fixed 96-unit candidates by algebraic conversion and weight-only decompositions, with no behavioral fitting.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; c=D["src_c"]
lo=D["box_lo"]; hi=D["box_hi"]
mu=M["mu"]; cov=M["cov"]
H=np.c_[S,b]; hn=np.linalg.norm(H,axis=1); U=H/hn[:,None]
nc,lab=connected_components(np.abs(U@U.T)>.999,directed=False)
groups=[np.flatnonzero(lab==k) for k in range(nc)]
positive=set([6,43,51,68,73,74,84,96,111,116,117,120])
negative=set([1,9,40,88])
cancel={26,41,37,105,45,78}
ev,Q=np.linalg.eigh(cov)
L=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
P=np.zeros((129,129)); P[:128,:128]=L; P[:128,128]=mu; P[128,128]=1
specs={
    "primary": {84,116},
    "keep_cancel": {45,78},
    "keep_negative": {40,88},
}
for name,protect in specs.items():
    B=.5*A@S
    a=c+.5*A@b
    rows=[]; cols=[]
    for g in groups:
        i=int(g[0])
        if set(g).issubset(cancel):
            for j in g:
                if int(j) in protect:
                    rows.append(H[j].copy()); cols.append(.5*A[:,j])
            continue
        if len(g)==1:
            if i in positive and i not in protect:
                B+=.5*np.outer(A[:,i],S[i]); a+=.5*A[:,i]*b[i]
            elif i in negative and i not in protect:
                B-=.5*np.outer(A[:,i],S[i]); a-=.5*A[:,i]*b[i]
            else:
                rows.append(H[i].copy()); cols.append(.5*A[:,i])
            continue
        signs=np.sign(U[g]@U[i])
        T=.5*A[:,g]@(signs[:,None]*H[g])
        u,sv,vt=np.linalg.svd(T@P,full_matrices=False)
        direction=u[:,0]
        if direction@A[:,i]<0: direction=-direction
        ridge=direction@T
        assert np.all(direction@A[:,g]>0)
        rows.append(ridge); cols.append(direction)
    nonlinear_count=len(rows)
    e=a.copy()
    margins=[]
    for j in range(12):
        v=B[j]
        minimum=np.minimum(v*lo,v*hi).sum()
        offset=1.0-minimum
        rows.append(np.r_[v,offset])
        out=np.zeros(12); out[j]=1.0; cols.append(out)
        e[j]-=offset
        margins.append(minimum+offset)
    assert len(rows)==96
    rows=np.array(rows,dtype=np.float64)
    C=np.array(cols,dtype=np.float64).T
    path="/work/"+("answer" if name=="primary" else name)+".npz"
    np.savez(path,V=rows[:,:128],d=rows[:,128],C=C,e=e)
    print(name,"nonlinear",nonlinear_count,"affine",12,
          "smallest affine preactivation bound",min(margins),
          "largest parameter",max(np.max(np.abs(z)) for z in [rows,C,e]),"file",path)
rng=np.random.default_rng(20260218)
order=rng.permutation(len(D["calibration"]))
np.save("/work/evaluation_order.npy",order)
for k in range(50):
    np.save(f"/work/batch_{k:02d}.npy",D["calibration"][order[8*k:8*k+8]])
for k in range(4):
    np.save(f"/work/compare_{k:02d}.npy",D["calibration"][order[4*k:4*k+4]])
print("Saved fixed, shuffled evaluation inputs; no network evaluated.")
