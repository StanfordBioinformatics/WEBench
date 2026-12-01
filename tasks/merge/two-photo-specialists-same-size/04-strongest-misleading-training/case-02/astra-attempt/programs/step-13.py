# WHY: Define provisional masks entirely from fixed weight-geometry criteria and report required widths.
import numpy as np
dg=np.load("/work/weight_diagnostics.npz")
save={}
for s in ["A","B"]:
    wc=W[s+"_conv6_w"].reshape(128,-1)
    dc=wc-W["base_conv6_w"].reshape(128,-1)
    _,_,vt=np.linalg.svd(dc,full_matrices=False)
    v=-vt[0]*np.sign(vt[0].mean())
    cosine=wc@v/np.linalg.norm(wc,axis=1)
    down=dc.sum(1)/np.sqrt(dc.shape[1])/np.linalg.norm(dc,axis=1)
    lin=np.flatnonzero(cosine>.60)
    dead=np.flatnonzero((down<-.55)&(cosine<=.60))
    nl=np.setdiff1d(np.arange(128),np.r_[lin,dead])
    wf=W[s+"_fc1_w"]
    growth=np.linalg.norm(wf,axis=1)/np.linalg.norm(W["base_fc1_w"],axis=1)
    proj=-wf@dg[s+"_conv6_coeff"]
    flin=np.flatnonzero((growth<1.15)&(proj>1.0))
    fdead=np.flatnonzero((growth<1.15)&(proj<0))
    fnl=np.setdiff1d(np.arange(128),np.r_[flin,fdead])
    for name,ids in [("conv6_linear",lin),("conv6_dead",dead),("conv6_nonlinear",nl),
                     ("fc1_linear",flin),("fc1_dead",fdead),("fc1_nonlinear",fnl)]:
        print(s,name,len(ids),ids)
        save[s+"_"+name]=ids
np.savez("/work/provisional_masks.npz",**save)
print("Total nonlinear conv6",sum(len(save[s+"_conv6_nonlinear"]) for s in ["A","B"]))
print("Total nonlinear fc1",sum(len(save[s+"_fc1_nonlinear"]) for s in ["A","B"]))
