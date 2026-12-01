# WHY: Diagnose activation regimes and weight-space compressibility; no behavior-matching objective is used.
import numpy as np
r=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for p in ["A","B"]:
    print("\n",p)
    for l in ["conv6","fc1"]:
        a=r[p+"__"+l]
        axes=(0,2,3) if a.ndim==4 else (0,)
        mn=a.min(axis=axes); mx=a.max(axis=axes); av=a.mean(axis=axes)
        dead=np.where(mx==0)[0]; pos=np.where(mn>0)[0]; switch=np.where((mx>0)&(mn==0))[0]
        print(l,"dead",len(dead),"positive",len(pos),"switching",len(switch))
        print("positive",pos,"min",mn[pos],"mean",av[pos])
        print("switching",switch,"mean",av[switch])
    live=r[p+"__pooled"].max(0)>0
    f=W[p+"_fc1_w"][:,live]
    norm=np.linalg.norm(f,axis=1)
    sim=f@f.T/np.maximum(norm[:,None]*norm[None,:],1e-30); np.fill_diagonal(sim,-2)
    print("live-restricted fc1 nearest cos q",np.quantile(sim.max(1),[0,.25,.5,.75,.9,1]))
    # Weight-only spectra after removing rows found inactive in the diagnostic pass.
    for l in ["conv6","fc1"]:
        if l=="conv6":
            mat=np.c_[W[p+"_conv6_w"].reshape(128,-1),W[p+"_conv6_b"]]
            act=r[p+"__conv6"]; mn=act.min((0,2,3)); mx=act.max((0,2,3))
        else:
            mat=np.c_[W[p+"_fc1_w"][:,live],W[p+"_fc1_b"]]
            act=r[p+"__fc1"]; mn=act.min(0); mx=act.max(0)
        for tag,mask in [("positive",mn>0),("live",mx>0)]:
            s=np.linalg.svd(mat[mask],compute_uv=False)
            print(l,tag,"sv",s[:12],s[-5:],"rank90,99,999",
                  [int(np.searchsorted(np.cumsum(s*s)/np.sum(s*s),e))+1 for e in [.9,.99,.999]])
