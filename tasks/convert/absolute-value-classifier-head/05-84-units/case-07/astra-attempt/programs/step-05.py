# WHY: Construct a fixed set of candidates from weight algebra and summary-statistic
# decompositions, before measuring any network behavior.
import numpy as np
from pathlib import Path
F=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz")
K=np.load("/work/structure.npz"); G=np.load("/work/base_factors.npz")
S=F["src_W"]; b=F["src_b"]; A=F["src_A"]; mu=T["mean"]; cov=T["cov"]
lo=F["box_lo"]; hi=F["box_hi"]; R=G["R"]; Ri=np.linalg.inv(R)
n=np.linalg.norm(S,axis=1)
baseZ=G["Z"]; baseC=G["C"]; baselabels=G["labels"].tolist()
normal=list(K["singles"])+K["pairs"][:,:2].ravel().tolist()
active=K["active"].tolist(); cancel=K["cancels"].ravel().tolist()

def metric(z):
    return np.r_[z[:128]@R,z[:128]@mu+z[128]]
def unmetric(x):
    w=x[:128]@Ri
    return np.r_[w,x[128]-w@mu]

def propose(za,ca,zb,cb,method):
    xa=metric(za); xb=metric(zb)
    na=np.linalg.norm(xa); nb=np.linalg.norm(xb)
    xa=xa/na; xb=xb/nb; ca=ca*na; cb=cb*nb
    sg=1. if xa@xb>=0 else -1.
    xb=sg*xb
    ct=ca+cb
    xm=((ct@ca)*xa+(ct@cb)*xb)/(ct@ct)
    lip=(np.linalg.norm(ca)*np.linalg.norm(xa-xm)+
         np.linalg.norm(cb)*np.linalg.norm(xb-xm))/np.sqrt(12)
    P=np.outer(ca,xa)+np.outer(cb,xb)
    if method=="svd":
        u,s,vh=np.linalg.svd(P,full_matrices=False)
        cm=u[:,0]*s[0]; xm=vh[0]
        if xm@(xa+xb)<0: xm=-xm; cm=-cm
    else:
        cm=ct
    residual=np.linalg.norm(P-np.outer(cm,xm))/np.sqrt(12)
    dispersion=np.linalg.norm(xa-xb)
    # A geometric weight-tensor criterion: rank-one product residual plus dispersion.
    score=np.hypot(residual,.5*lip*dispersion)
    return score,unmetric(xm),cm,lip,residual,dispersion

def make(name,r,method="sum",keep76=False,half_cancel=True):
    zs=[z.copy() for z in baseZ]
    cs=[baseC[:,i].copy() for i in range(baseC.shape[1])]
    labs=baselabels.copy()
    ids=normal.copy()
    if keep76:
        zs.append(np.r_[S[76],b[76]]/n[76])
        cs.append(.5*A[:,76]*n[76]); labs.append("[76]"); ids.append(76)
    merges=[]
    while len(zs)>84-r:
        best=None
        for i in range(len(zs)):
            for j in range(i+1,len(zs)):
                p=propose(zs[i],cs[i],zs[j],cs[j],method)
                if best is None or p[0]<best[0][0]:
                    best=(p,i,j)
        p,i,j=best
        merges.append((labs[i],labs[j],p[0],p[3],p[4]))
        zs[i]=p[1]; cs[i]=p[2]; labs[i]="("+labs[i]+"+"+labs[j]+")"
        del zs[j]; del cs[j]; del labs[j]
    mids=ids+(cancel if half_cancel else [])
    M=.5*A[:,mids]@S[mids]+A[:,active]@S[active]
    k=F["src_c"]+.5*A[:,mids]@b[mids]+A[:,active]@b[active]
    U,sv,vh=np.linalg.svd(M@R,full_matrices=False)
    U=U[:,:r]
    L=U.T@M
    Mr=U@L
    dl=1.-(np.maximum(L,0)@lo+np.minimum(L,0)@hi)
    k=k+(M-Mr)@mu-U@dl
    z=np.asarray(zs)
    V=np.vstack([z[:,:128],L])
    d=np.r_[z[:,128],dl]
    C=np.column_stack(cs+[U[:,i] for i in range(r)])
    e=k
    assert V.shape==(84,128) and C.shape==(12,84)
    assert np.min(np.maximum(L,0)@lo+np.minimum(L,0)@hi+dl)>.999999
    np.savez("/work/"+name+".npz",V=V,d=d,C=C,e=e)
    print(name,"merges:",merges,
          "discarded affine RMS:",np.linalg.norm(sv[r:])/np.sqrt(12))

specs=[
    ("rank10",10,"sum",False,True),
    ("rank11",11,"sum",False,True),
    ("rank12",12,"sum",False,True),
    ("rank11_svd",11,"svd",False,True),
    ("rank11_keep76",11,"sum",True,True),
    ("rank11_dropcancel",11,"sum",False,False),
]
for args in specs: make(*args)
Path("/work/candidate_names.txt").write_text("\n".join(x[0] for x in specs))
# Only select and save inputs here; no network computations are performed.
rng=np.random.default_rng(23061)
indices=rng.permutation(len(F["calibration"]))
np.save("/work/evaluation_order.npy",indices)
for t in range(8):
    np.save(f"/work/screen_{t}.npy",F["calibration"][indices[2*t:2*t+2]])
import shutil
shutil.copyfile("/work/rank11.npz","/work/answer.npz")
