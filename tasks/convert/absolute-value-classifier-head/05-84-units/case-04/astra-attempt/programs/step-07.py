# WHY: Build fixed candidates by weight-tensor decompositions, not by behavioral fitting.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
D=np.load("/work/analysis.npz"); G=np.load("/work/geometry.npz")
P=np.load("/work/partition.npz"); K=np.load("/work/canonical.npz")
pub=np.load("/work/_public.npz")
S,b,A,c=(pub[k] for k in ("src_W","src_b","src_A","src_c"))
lo,hi=pub["box_lo"],pub["box_hi"]
mu,R=D["mu"],G["R"]
F=K["F"]; invF=np.linalg.inv(F); invR=np.linalg.inv(R)
L=P["L"]+.5*A[:,P["cancel"]]@S[P["cancel"]]
lb=P["lb"]+.5*A[:,P["cancel"]]@b[P["cancel"]]
ul,sl,vhl=np.linalg.svd(L@R,full_matrices=False)

def merged(ci,zi,cj,zj,lam):
    dot=float(zi@zj)
    sj=1. if dot>=0 else -1.
    ni,nj=np.linalg.norm(ci),np.linalg.norm(cj)
    co=float(ci@cj/(ni*nj))
    if co<.35:
        return None
    qc,rc=np.linalg.qr(np.column_stack((ci,cj)),mode="reduced")
    qz,rz=np.linalg.qr(np.column_stack((zi,sj*zj)),mode="reduced")
    u,s,vh=np.linalg.svd(rc@rz.T,full_matrices=False)
    cn=(qc@u[:,0])*s[0]
    zn=qz@vh[0]
    if zn@zi<0: cn=-cn; zn=-zn
    dist=np.sqrt(max(0.,2-2*abs(dot)))
    harmonic=2*ni*nj/(ni+nj)
    score=s[1]**2+lam*harmonic**2*dist**3
    return score,cn,zn,float(s[1]),dist,co

for lam,tag in [(.25,"a"),(.6,"b")]:
    cs=[x.copy() for x in K["C"].T]
    zs=[x.copy() for x in K["Z"]]
    ids=[str(x) for x in K["groups"]]
    states={}
    history=[]
    for step in range(7):
        best=None
        for i in range(len(cs)):
            for j in range(i+1,len(cs)):
                out=merged(cs[i],zs[i],cs[j],zs[j],lam)
                if out is not None and (best is None or out[0]<best[0]):
                    best=(*out,i,j)
        score,cn,zn,res,dist,co,i,j=best
        history.append((ids[i],ids[j],score,res,dist,co))
        label="("+ids[i]+"+"+ids[j]+")"
        for k in sorted([i,j],reverse=True):
            del cs[k]; del zs[k]; del ids[k]
        cs.append(cn); zs.append(zn); ids.append(label)
        if step+1 in (5,6,7):
            states[step+1]=(np.column_stack(cs),np.array(zs),list(ids))
    print("merge plan",tag)
    for item in history: print(item)
    for rank in (10,11,12):
        nmerge=rank-5
        Cn,Zn,labels=states[nmerge]
        Tn=Zn@invF
        Ca=ul[:,:rank]*sl[:rank]
        Va=vhl[:rank]@invR
        da=1-(np.maximum(Va,0)@lo+np.minimum(Va,0)@hi)
        Lt=Ca@Va
        ee=lb+(L-Lt)@mu-Ca@da
        V=np.vstack((Tn[:,:128],Va))
        d=np.concatenate((Tn[:,128],da))
        C=np.column_stack((Cn,Ca))
        assert V.shape==(84,128) and C.shape==(12,84)
        filename=f"/work/cand_{tag}{rank}.npz"
        np.savez(filename,V=V,d=d,C=C,e=ee)
        print(filename,"affine discarded summary RMS",
              np.linalg.norm(sl[rank:])/np.sqrt(12))
        Path(filename.replace(".npz","_groups.txt")).write_text("\n".join(labels))
'''
# The script needs Path for metadata only.
code = "from pathlib import Path\n" + code
Path("/work/build_candidates.py").write_text(code)
exec(compile(code,"/work/build_candidates.py","exec"))
# Save inputs unchanged; they are not multiplied by network weights here.
np.save("/work/probe16.npy",W["calibration"][:16])
