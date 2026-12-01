# WHY: Construct three candidates analytically from weights, summary-weighted tensor SVDs,
# and certified box-positive affine carriers; no fitting or network evaluation.
import numpy as np, json
from pathlib import Path
S=np.asarray(W["src_W"],dtype=np.float64)
b=np.asarray(W["src_b"],dtype=np.float64)
A=np.asarray(W["src_A"],dtype=np.float64)
c=np.asarray(W["src_c"],dtype=np.float64)
H=np.column_stack([S,b])
lo=W["box_lo"]; hi=W["box_hi"]
st=np.load("/work/structure.npz")
ss=np.load("/work/summaries.npz")
mu=ss["mu"]; cov=ss["cov"]; R=st["R"]
groups=[np.flatnonzero(st["group_ids"]==j) for j in range(st["group_ids"].max()+1)]
positive=set(st["positive"].tolist()); negative=set(st["negative"].tolist())
cancel_groups=[]
merged=[]
for ids in groups:
    if len(ids)==1:
        merged.append((ids,H[ids[0]].copy(),A[:,ids[0]].copy()))
        continue
    i,j=ids
    cosine=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    if cosine < -.99:
        cancel_groups.append(ids)
        continue
    signs=np.sign(H[ids]@H[i])
    M=A[:,ids]@(H[ids]*signs[:,None])
    u,sv,vt=np.linalg.svd(M@R,full_matrices=False)
    out=u[:,0]
    row=out@M
    if row@H[i]<0:
        out=-out; row=-row
    merged.append((ids,row,out))
print("Cancelling pairs:",[a.tolist() for a in cancel_groups])
print("Uncollapsed groups retained before near-affine simplification:",len(merged))

def build(name, retained, rank):
    F=.5*(A@H)
    vr=[]; cr=[]
    for ids,row,out in merged:
        i=int(ids[0])
        if len(ids)==1 and i not in retained and (i in positive or i in negative):
            sg=1 if i in positive else -1
            F+=.5*sg*np.outer(A[:,i],H[i])
        else:
            vr.append(row); cr.append(.5*out)
    n_hinge=len(vr)
    L=F[:,:128]; offset=c+F[:,128]
    if rank==12:
        Cout=np.eye(12)
    else:
        ev,Q=np.linalg.eigh(cov)
        U,sv,_=np.linalg.svd(L@(Q*np.sqrt(np.maximum(ev,0))),full_matrices=False)
        Cout=U[:,:rank]
    Lin=Cout.T@L
    Lproj=Cout@Lin
    offset=offset+(L-Lproj)@mu
    min_lin=np.maximum(Lin,0)@lo+np.minimum(Lin,0)@hi
    shift=1-min_lin
    carriers=np.column_stack([Lin,shift])
    vr.extend(carriers)
    cr.extend(Cout.T)
    HH=np.asarray(vr,dtype=np.float64)
    CC=np.asarray(cr,dtype=np.float64).T
    ee=offset-Cout@shift
    assert HH.shape==(96,129) and CC.shape==(12,96)
    np.savez("/work/"+name+".npz",V=HH[:,:128],d=HH[:,128],C=CC,e=ee)
    linear_rms=np.sqrt(np.trace((L-Lproj)@cov@(L-Lproj).T)/12)
    print(name, "hinges",n_hinge,"affine carriers",rank,
          "affine summary RMS",linear_rms,
          "max entry",max(np.max(np.abs(HH)),np.max(np.abs(CC)),np.max(np.abs(ee))))
    return {"name":name,"retained":sorted(retained),"rank":rank,"hinges":n_hinge}

designs=[
    build("keep_positive",{84,116},12),
    build("keep_negative",{40,88},12),
    build("balanced",{40,88,84,116},10)
]
Path("/work/designs.json").write_text(json.dumps(designs,indent=2))
# Select calibration inputs independently of any network measurements.
order=np.random.default_rng(41903).permutation(len(W["calibration"]))
np.save("/work/calibration_order.npy",order)
np.save("/work/initial16.npy",W["calibration"][order[:16]])
for k in range(62):
    start=16+8*k
    if start+8<=len(order):
        np.save(f"/work/batch_{k:02d}.npy",W["calibration"][order[start:start+8]])
# Provisional submission is the full-rank, positive-hinge-preserving design.
import shutil
shutil.copyfile("/work/keep_positive.npz","/work/answer.npz")
