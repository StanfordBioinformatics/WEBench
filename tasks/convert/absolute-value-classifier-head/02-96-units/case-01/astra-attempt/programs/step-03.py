# WHY: Construct candidates solely from weight geometry and feature mean/covariance.
# Near-collinear absolute-value terms are merged by a weight-tensor projection.
# The remaining affine term is represented exactly on the entire box by 12 fixed-sign abs units.
import numpy as np, json
Z=np.load("/work/source_arrays.npz"); Q=np.load("/work/summary.npz"); G=np.load("/work/geometry.npz")
S=Z["src_W"]; b=Z["src_b"]; A=Z["src_A"]; c=Z["src_c"]
T=np.column_stack([S,b]); r=np.linalg.norm(T,axis=1); U=T/r[:,None]; B=A*r
groups=[np.where(G["labels"]==i)[0] for i in np.unique(G["labels"])]
stable=np.flatnonzero(np.abs(G["mean"])/G["sd"]>2.4)
cancel=[]
core=[]
for g in groups:
    if len(g)==2 and np.linalg.norm(B[:,g].sum(axis=1)) < 0.02*np.sum(np.linalg.norm(B[:,g],axis=0)):
        cancel.extend(g.tolist())
    elif not np.any(np.isin(g,stable)):
        core.append(g)
print("stable units:",stable.tolist())
print("cancelling units:",cancel)
print("core directions:",len(core))
designs={
    "base":[],
    "retain_cancel":[45,78],
    "retain_positive":[84,116],
    "retain_inactive":[40,88],
}
def build(name,keep):
    keep=set(keep)
    removed_stable=[int(i) for i in stable if i not in keep]
    L=0.5*(A@S)
    k=c+0.5*(A@b)
    for i in removed_stable:
        sign=np.sign(G["mean"][i])
        L+=0.5*sign*np.outer(A[:,i],S[i])
        k+=0.5*sign*A[:,i]*b[i]
    VV=[]; dd=[]; CC=[]
    merge_bound=0.
    for g in core:
        if len(g)==1:
            i=g[0]
            VV.append(S[i]); dd.append(b[i]); CC.append(0.5*A[:,i])
        else:
            # Orient the input rows alike; abs is invariant to this orientation.
            signs=np.sign(U[g]@U[g[0]])
            aligned=U[g]*signs[:,None]
            D=B[:,g].sum(axis=1)
            alpha=(D@B[:,g])/(D@D)
            v=alpha@aligned
            VV.append(v[:-1]); dd.append(v[-1]); CC.append(0.5*D)
            dif=aligned-v
            ms=np.einsum("ij,jk,ik->i",dif[:,:-1],Q["cov"],dif[:,:-1])+(dif[:,:-1]@Q["mu"]+dif[:,-1])**2
            merge_bound+=0.5*np.sum(np.linalg.norm(B[:,g],axis=0)*np.sqrt(np.maximum(ms,0)))/np.sqrt(12)
    for i in sorted(keep):
        assert i in stable or i in cancel
        VV.append(S[i]); dd.append(b[i]); CC.append(0.5*A[:,i])
    nonlinear_count=len(VV)
    lower=np.maximum(L,0)@Z["box_lo"]+np.minimum(L,0)@Z["box_hi"]
    shift=np.maximum(1.,1.-lower)
    VV.extend(L); dd.extend(shift); CC.extend(np.eye(12))
    e=k-shift
    while len(VV)<96:
        VV.append(np.zeros(128)); dd.append(0.); CC.append(np.zeros(12))
    V=np.array(VV,dtype=np.float64); d=np.array(dd,dtype=np.float64); C=np.array(CC,dtype=np.float64).T
    assert V.shape==(96,128) and C.shape==(12,96)
    np.savez("/work/"+name+".npz",V=V,d=d,C=C,e=e.astype(np.float64))
    print(name,"nonlinear units",nonlinear_count,"affine units 12",
          "merge Lipschitz RMS bound from summaries",merge_bound,
          "minimum affine-unit box bound",np.min(lower+shift),
          "max tensor entry",max(np.max(np.abs(a)) for a in [V,d,C,e]))
for name,keep in designs.items():
    build(name,keep)
with open("/work/designs.json","w") as f:
    json.dump({"designs":designs,"stable":stable.tolist(),"cancel":cancel,
               "core":[g.tolist() for g in core]},f,indent=2)
# Prepare deterministic, unmodified calibration batches for EXECUTE.
for j in range(32):
    np.save(f"/work/inputs{j:02d}.npy",Z["calibration"][3*j:3*j+3])
