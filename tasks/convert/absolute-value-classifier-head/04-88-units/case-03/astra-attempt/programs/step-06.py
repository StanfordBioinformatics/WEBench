# WHY: Write fixed, weight-derived candidates and predetermined EXECUTE batches; no network is evaluated.
import numpy as np, json, hashlib
from scipy.linalg import eigh
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
st=np.load("/work/stats.npz"); mu=st["mu"]; cov=st["cov"]
core=np.load("/work/core.npz")
R0=core["rows"]; C0=core["coeff"]; ids=core["group_ids"]
H=core["H"]; T=core["T"]
v,Q=eigh(cov); Tcov=Q*np.sqrt(np.maximum(v,0))[None,:]
special=np.array([5,6,10,23,25,37,43,56,68,78,79,89])
specs={
 "A": dict(dead=[93,104,123], merges=[], rank=10, mode="svd", retain=[]),
 "B": dict(dead=[93,104,123], merges=[[40,90]], rank=11, mode="svd", retain=[]),
 "C": dict(dead=[93,104,123], merges=[[40,90],[34,44]], rank=12, mode="svd", retain=[]),
 "D": dict(dead=[104,123], merges=[[40,90],[34,44],[12,76]], rank=12, mode="svd", retain=[]),
 "E": dict(dead=[93,104,123], merges=[[40,90],[34,44]], rank=12, mode="convex", retain=[]),
 "F": dict(dead=[104,123], merges=[[40,90],[34,44]], rank=11, mode="svd", retain=[]),
 "G": dict(dead=[93,104,123], merges=[[40,90],[34,44],[12,76]], rank=12, mode="svd", retain=[25])
}
manifest={}
for name,sp in specs.items():
    rows={int(i):(r.copy(),cc.copy()) for i,r,cc in zip(ids,R0,C0.T) if i not in sp["dead"]}
    for i in sp["retain"]:
        an=np.linalg.norm(A[:,i])
        rows[i]=(an*np.r_[S[i],b[i]],A[:,i]/(2*an))
    merge_details=[]
    for i,j in sp["merges"]:
        ri,ci=rows.pop(i); rj,cj=rows.pop(j)
        ni=np.linalg.norm(ri@T); nj=np.linalg.norm(rj@T)
        sg=1 if ri@H@rj>=0 else -1
        ui=ri/ni; uj=sg*rj/nj
        bi=ci*ni; bj=cj*nj
        P=np.outer(bi,ui)+np.outer(bj,uj)
        if sp["mode"]=="svd":
            u,s,vh=np.linalg.svd(P@T,full_matrices=False)
            cc=u[:,0]
            if cc@(bi+bj)<0: cc=-cc
            rr=cc@P
        else:
            cc=bi+bj
            t=np.clip(cc@bj/(cc@cc),0,1)
            rr=(1-t)*ui+t*uj
        rows[i]=(rr,cc)
        merge_details.append({"pair":[i,j],"tensor_rms":float(np.linalg.norm((P-np.outer(cc,rr))@T)/np.sqrt(12))})
    active=np.setdiff1d(special,sp["retain"])
    other=np.setdiff1d(np.arange(128),np.r_[active,sp["dead"]])
    L=0.5*A[:,other]@S[other]+A[:,active]@S[active]
    k=c+0.5*A[:,other]@b[other]+A[:,active]@b[active]
    rank=sp["rank"]
    if rank==12:
        Cl=np.eye(12); Vl=L.copy()
    else:
        u,s,vh=np.linalg.svd(L@Tcov,full_matrices=False)
        Cl=u[:,:rank]; Vl=Cl.T@L
    Lr=Cl@Vl
    dl=1-(np.maximum(Vl,0)@lo+np.minimum(Vl,0)@hi)
    rr=np.array([r for r,cc in rows.values()])
    cc=np.array([cc for r,cc in rows.values()]).T
    V=np.vstack([rr[:,:128],Vl])
    d=np.r_[rr[:,128],dl]
    C=np.column_stack([cc,Cl])
    e=k+(L-Lr)@mu-Cl@dl
    assert V.shape==(88,128) and d.shape==(88,) and C.shape==(12,88) and e.shape==(12,)
    path=f"/work/candidate_{name}.npz"
    np.savez(path,V=V.astype(np.float64),d=d.astype(np.float64),C=C.astype(np.float64),e=e.astype(np.float64))
    rec=dict(sp)
    rec.update(path=path,nonlinear_units=len(rows),merges_detail=merge_details,
               affine_residual_rms=float(np.linalg.norm((L-Lr)@Tcov)/np.sqrt(12)),
               max_weight=float(max(np.abs(z).max() for z in [V,d,C,e])),
               sha256=hashlib.sha256(open(path,"rb").read()).hexdigest())
    manifest[name]=rec
    print(name,rec)
# Predetermined disjoint calibration batches. Preparing inputs is not network execution.
cal=np.asarray(W["calibration"])
perm=np.random.default_rng(20260317).permutation(len(cal))
for j in range(4):
    np.save(f"/work/compare_{j:02d}.npy",cal[perm[j*4:(j+1)*4]])
for j in range(46):
    np.save(f"/work/validate_{j:02d}.npy",cal[perm[16+j*8:16+(j+1)*8]])
np.save("/work/input_permutation.npy",perm)
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
# Provisional answer, chosen from the weight analysis.
import shutil
shutil.copyfile("/work/candidate_C.npz","/work/answer.npz")
print("Wrote seven frozen candidates; provisional answer is C.")
