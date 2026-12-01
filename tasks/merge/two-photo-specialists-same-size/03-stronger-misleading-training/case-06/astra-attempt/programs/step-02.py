# WHY: Diagnose weight-space redundancy, channel sign structure, and low-rank specialist changes.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
for p in ["base_","A_","B_"]:
    c=W[p+"conv6_w"].reshape(128,-1)
    b=W[p+"conv6_b"]
    f=W[p+"fc1_w"]
    print("\n",p)
    for name,a in [("conv6 rows",c),("fc1 rows",f),("fc1 cols",f.T)]:
        nr=np.linalg.norm(a,axis=1)
        an=a/np.maximum(nr[:,None],1e-30)
        sim=an@an.T; np.fill_diagonal(sim,-np.inf)
        print(name,"norm q",np.quantile(nr,[0,.1,.25,.5,.75,.9,1]),"nearest cos q",np.quantile(sim.max(1),[0,.25,.5,.75,.9,1]))
    print("conv6 bias",b)
    print("conv6 positive fraction by row q",np.quantile(np.mean(c>0,1),[0,.25,.5,.75,1]))
    print("fc1 positive fraction rows q",np.quantile(np.mean(f>0,1),[0,.25,.5,.75,1]))
    for name,a in [("conv6",c),("fc1",f),("conv6 delta",c-W["base_conv6_w"].reshape(128,-1)),("fc1 delta",f-W["base_fc1_w"])]:
        if p=="base_" and "delta" in name: continue
        s=np.linalg.svd(a,compute_uv=False)
        print(name,"sv",s[:12],s[-8:],"effective ranks energy",[(e,int(np.searchsorted(np.cumsum(s*s)/np.sum(s*s),e))+1) for e in [.9,.99,.999]])
for l in range(1,6):
    a=W[f"base_conv{l}_w"]
    b=W[f"base_conv{l}_b"]
    print("base",l,"w norm",np.linalg.norm(a),"bias q",np.quantile(b,[0,.25,.5,.75,1]))
