# WHY: Inspect weight-derived suppression and importance criteria, using probe activity only as a diagnostic comparison.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for p in ("A","B"):
    print("\nSPECIALIST",p)
    C=W[p+"_conv6_w"].reshape(128,-1); cb=W[p+"_conv6_b"]
    F=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]; O=W[p+"_fc2_w"]
    D=np.c_[C-W["base_conv6_w"].reshape(128,-1), cb-W["base_conv6_b"]]
    _,s,vt=np.linalg.svd(D,full_matrices=False)
    v=vt[0]*np.sign(vt[0].mean())
    print("conv6 delta direction quantiles",np.quantile(v[:-1],[0,.1,.5,.9,1]),"bias coord",v[-1])
    print("conv5 bias quantiles",np.quantile(W["base_conv5_b"],[0,.1,.5,.9,1]))
    # Weight-only reference directions, not activations for any image.
    cscore=(np.c_[C,cb]@v)/np.linalg.norm(np.c_[C,cb],axis=1)
    cidx=np.argsort(cscore)[-64:]
    print("conv6 top64 suppression scores indices",np.sort(cidx))
    print("conv6 top64 excluded probe mean mass",r[p+"__pooled"][:,np.setdiff1d(np.arange(128),cidx)].mean(0).sum())
    contrast=O-O.mean(0)
    Fdelta=F-W["base_fc1_w"]
    fcols=np.linalg.norm(contrast,axis=0)
    fnorm=np.linalg.norm(F,axis=1)
    fdnorm=np.linalg.norm(Fdelta,axis=1)
    print("fc1 unit: output contrast norm, row norm, delta norm, bias, probe max")
    for i in range(128):
        print(i, *np.round([fcols[i],fnorm[i],fdnorm[i],fb[i],r[p+"__fc1"][:,i].max()],4))
