# WHY: Compare algebraic truncation errors for weight-defined partitions, not network behavior.
import numpy as np
from scipy.linalg import helmert
np.set_printoptions(precision=5,suppress=True,linewidth=160)
p=np.load("/work/provisional_masks.npz")
H=helmert(8,full=False)   # 7 x 8, orthonormal output differences
fd={}
for s in ["A","B"]:
    fc=W[s+"_fc1_w"]; dc=fc-W["base_fc1_w"]
    low=np.linalg.norm(dc,axis=1)<.25
    proj=-fc@np.load("/work/weight_diagnostics.npz")[s+"_conv6_coeff"]
    extra=np.flatnonzero(low&(proj<1))
    dead=np.union1d(p[s+"_fc1_dead"],extra)
    lin=p[s+"_fc1_linear"]
    nl=np.setdiff1d(np.arange(128),np.r_[lin,dead])
    fd[s]=(lin,dead,nl)
    print(s,"head nonlinear / affine / dead counts",len(nl),len(lin),len(dead),"additional dead",np.setdiff1d(dead,p[s+"_fc1_dead"]))
def conv_masks(s,align,cut):
    wc=W[s+"_conv6_w"].reshape(128,-1)
    dc=wc-W["base_conv6_w"].reshape(128,-1)
    _,_,vt=np.linalg.svd(dc,full_matrices=False)
    v=-vt[0]*np.sign(vt[0].mean())
    cos=wc@v/np.linalg.norm(wc,axis=1)
    delta_cos=dc@v/np.linalg.norm(dc,axis=1)
    down=dc.sum(1)/np.sqrt(896)/np.linalg.norm(dc,axis=1)
    lin=np.flatnonzero((cos>.60)&(delta_cos>align))
    dead=np.flatnonzero((down<cut)&~np.isin(np.arange(128),lin))
    nl=np.setdiff1d(np.arange(128),np.r_[lin,dead])
    return lin,dead,nl
for align in [0,.76,.80]:
    for cut in [-.55,-.60,-.65,-.70]:
        mats=[]; nconv=0; counts=[]
        for s in ["A","B"]:
            lin,dead,nl=conv_masks(s,align,cut)
            flin,fdead,fnl=fd[s]
            c=W[s+"_fc2_w"]; c=c-c.mean(0)
            row_scale=np.linalg.norm(c[:,fnl],axis=0)
            read=np.vstack([W[s+"_fc1_w"][fnl]*row_scale[:,None],H@c[:,flin]@W[s+"_fc1_w"][flin]])
            mats.append(read[:,lin]@W[s+"_conv6_w"].reshape(128,-1)[lin])
            nconv+=len(nl); counts.append((len(lin),len(dead),len(nl)))
        M=np.vstack(mats)
        sv=np.linalg.svd(M,compute_uv=False)
        rank=127-nconv
        print("align/cut",align,cut,"conv6 counts",counts,"linear rank budget",rank,
              "matrix norm",np.linalg.norm(M),"tail norm",np.linalg.norm(sv[rank:]),
              "relative",np.linalg.norm(sv[rank:])/np.linalg.norm(M))
out={}
for s,(lin,dead,nl) in fd.items():
    for name,idx in [("linear",lin),("dead",dead),("nonlinear",nl)]:
        out[s+"_fc1_"+name]=idx
np.savez("/work/head_masks.npz",**out)
