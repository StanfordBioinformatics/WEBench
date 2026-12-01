# WHY: Construct five candidates analytically from weight tensors and moment-based structural classifications, not network examples.
import numpy as np
from pathlib import Path
S=np.load("/work/source_arrays.npz")
T=np.load("/work/structure.npz")
M,b,A,c,lo,hi=(S[k] for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi"])
R=np.column_stack([M,b])
labels=T["labels"]
groups=[np.flatnonzero(labels==k) for k in range(labels.max()+1)]
ratio=T["moment_mean"]/T["moment_std"]
positive=np.flatnonzero(ratio>1.8)
negative=np.flatnonzero(ratio<-1.8)
cancel=[]
for g in groups:
    if len(g)==2:
        a0,a1=A[:,g[0]],A[:,g[1]]
        if (a0@a1)/(np.linalg.norm(a0)*np.linalg.norm(a1)) < -0.99:
            cancel.append(tuple(g))
print("linearizable positive:",positive)
print("nearly inactive:",negative)
print("cancelling pairs:",cancel)
assert len(positive)==12 and len(negative)==3 and len(cancel)==4

specs = [
    ("base", set(positive), set(), set()),
    ("keep22", set(positive)-{22}, {67}, set()),
    ("keep22_120", set(positive)-{22,120}, {67,16}, set()),
    ("keep22_120_71", set(positive)-{22,120,71}, {67,16,38}, set()),
    ("retain_pair9", set(positive)-{22}, {67,16,38}, {9,123}),
]
allcancel=set(i for g in cancel for i in g)
merged_residuals=[]
for name,pos,neg,rawkeep in specs:
    # Start with the exact affine half of every original ReLU.
    B=0.5*(A@M)
    t=c+0.5*(A@b)
    # Positive-linearized units contribute their other affine half.
    if pos:
        p=np.array(sorted(pos))
        B+=0.5*A[:,p]@M[p]
        t+=0.5*A[:,p]@b[p]
    # Negative-linearized units contribute zero, cancelling their affine half.
    if neg:
        n=np.array(sorted(neg))
        B-=0.5*A[:,n]@M[n]
        t-=0.5*A[:,n]@b[n]
    vs,ds,cs=[],[],[]
    for g in groups:
        if any(i in pos or i in neg for i in g):
            assert len(g)==1
            continue
        if any(i in allcancel for i in g):
            if any(i in rawkeep for i in g):
                for i in g:
                    vs.append(M[i].copy()); ds.append(b[i]); cs.append(0.5*A[:,i])
            continue
        if len(g)==1:
            i=g[0]
            vs.append(M[i].copy()); ds.append(b[i]); cs.append(0.5*A[:,i])
        else:
            signs=np.sign(R[g]@R[g[0]])
            aligned=R[g]*signs[:,None]
            # Rank-one compression of the combined, oriented weight tensor.
            tensor=A[:,g]@aligned
            u,s,vt=np.linalg.svd(tensor,full_matrices=False)
            rr=vt[0].copy()
            aa=u[:,0]*s[0]
            if rr@aligned[0]<0:
                rr=-rr
                aa=-aa
            vs.append(rr[:-1]); ds.append(rr[-1]); cs.append(0.5*aa)
            if name=="base":
                merged_residuals.append((g.tolist(),float(np.linalg.norm(tensor-np.outer(aa,rr)))))
    assert len(vs)==84, (name,len(vs))
    # Twelve additional absolute units implement B h exactly throughout the box.
    box_min=np.maximum(B,0)@lo+np.minimum(B,0)@hi
    offset=1.0-box_min
    V=np.vstack([np.array(vs),B])
    d=np.concatenate([np.array(ds),offset])
    C=np.column_stack([np.array(cs).T,np.eye(12)])
    e=t-offset
    assert V.shape==(96,128) and C.shape==(12,96)
    assert all(np.isfinite(z).all() and np.max(np.abs(z))<=1e12 for z in [V,d,C,e])
    np.savez(f"/work/{name}.npz",V=V,d=d,C=C,e=e)
    print(name,"written; tensor max",max(np.max(np.abs(z)) for z in [V,d,C,e]),
          "affine rank",np.linalg.matrix_rank(B))
print("merged weight-tensor residual norms:",merged_residuals)
# Save calibration inputs without multiplying them by network weights.
for start in range(0,512,8):
    np.save(f"/work/cal8_{start:03d}.npy",S["calibration"][start:start+8])
for start in range(0,512,16):
    np.save(f"/work/cal16_{start:03d}.npy",S["calibration"][start:start+16])
Path("/work/answer.npz").write_bytes(Path("/work/base.npz").read_bytes())
