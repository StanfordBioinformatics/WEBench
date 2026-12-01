# WHY: Construct three fixed, weight-derived conversions; no network responses are used.
import numpy as np
s=np.load("/work/source_arrays.npz"); g=np.load("/work/geometry.npz")
W0=s["src_W"]; b=s["src_b"]; A=s["src_A"]; c=s["src_c"]
U=np.column_stack((W0,b)); r=np.linalg.norm(U,axis=1)
labels=g["labels"]
cancel=[(24,30),(52,111),(59,63)]
cancelids=set(sum((list(p) for p in cancel),[]))
weakpositive=[23,62,72,100,102,104,105]
weaknegative=[6,25,26,108,126]
designs={
    "partial": dict(positive=weakpositive, negative=weaknegative,
                    retain=[(24,30),(52,111)]),
    "full": dict(positive=weakpositive+[33], negative=weaknegative+[2],
                 retain=cancel),
    "full_keep2": dict(positive=weakpositive+[33,77], negative=weaknegative,
                       retain=cancel)
}
# Summaries are used only to report norms of weight-tensor residuals.
mu=g["mu"]; cov=g["cov"]
Q=np.zeros((129,129)); Q[:128,:128]=cov+np.outer(mu,mu)
Q[:128,128]=mu; Q[128,:128]=mu; Q[128,128]=1.
def moment_norm(M):
    return np.sqrt(max(0.,np.einsum("ij,jk,ik->",M,Q,M)))
groups=[np.flatnonzero(labels==k) for k in np.unique(labels)]
print("Cancelling-pair combined weight norms (not activation measurements):")
for p in cancel:
    print(p, moment_norm(A[:,p]@U[list(p)]))
merged={}
for ids in groups:
    if len(ids)==1 or any(int(i) in cancelids for i in ids):
        continue
    unit=U[ids]/r[ids,None]
    signs=np.sign(unit@unit[0])
    Bout=A[:,ids]*r[ids][None,:]/2
    Cg=Bout.sum(axis=1)
    M=Bout@(unit*signs[:,None])
    vg=Cg@M/(Cg@Cg)
    merged[tuple(ids)]=(vg,Cg)
    print("merged",ids.tolist(),"residual weight moment norm",
          moment_norm(M-np.outer(Cg,vg)))
for name, design in designs.items():
    pos=set(design["positive"]); neg=set(design["negative"])
    omit=pos|neg
    vs=[]; cs=[]
    for ids in groups:
        if any(int(i) in cancelids for i in ids):
            continue
        if any(int(i) in omit for i in ids):
            assert len(ids)==1
            continue
        if len(ids)==1:
            i=int(ids[0]); vs.append(U[i]); cs.append(A[:,i]/2)
        else:
            vg,Cg=merged[tuple(ids)]
            vs.append(vg); cs.append(Cg)
    for p in design["retain"]:
        for i in p:
            vs.append(U[i]); cs.append(A[:,i]/2)
    affine=A@U/2
    for i in pos:
        affine+=np.outer(A[:,i],U[i])/2
    for i in neg:
        affine-=np.outer(A[:,i],U[i])/2
    M=affine[:,:128]; k=c+affine[:,128]
    # Each carrier equals its affine argument everywhere in the stated box.
    lower=np.maximum(M,0)@s["box_lo"]+np.minimum(M,0)@s["box_hi"]
    shift=1.-lower
    V=np.vstack([np.asarray(vs)[:,:128],M])
    d=np.concatenate([np.asarray(vs)[:,128],shift])
    C=np.column_stack([np.asarray(cs).T,np.eye(12)])
    e=k-shift
    assert V.shape==(96,128) and C.shape==(12,96)
    path="/work/"+name+".npz"
    np.savez(path,V=V,d=d,C=C,e=e)
    print(name,"nonlinear units",len(vs),"positive linearizations",sorted(pos),
          "negative omissions",sorted(neg),"max weight",max(np.abs(t).max() for t in [V,d,C,e]))
# Freeze a random evaluation order before any execution.
order=np.random.default_rng(48419).permutation(512)
np.save("/work/eval_order.npy",order)
for j in range(20):
    np.save(f"/work/batch{j:02d}.npy",s["calibration"][order[4*j:4*j+4]])
print("Candidate files and first 20 evaluation batches written.")
