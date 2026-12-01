# WHY: Analyze specialist weight blocks using a parameter-derived fc1 partition; no behavior is used to fit weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
parts={}
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]
    carriers=np.argsort(c.sum(1))[-3:]
    scores=f[:,carriers].sum(1)
    core=np.where(scores>-.03)[0]
    other=np.where(scores<=-.03)[0]
    nc=np.linalg.norm(f[core],axis=0)
    no=np.linalg.norm(f[other],axis=0)
    print("\n",s,"core",len(core),core)
    print("column norms: index, core norm, other norm, ratio")
    print(np.c_[np.arange(128),nc,no,nc/np.maximum(no,1e-10)])
    print("sorted core column norms",np.sort(nc))
    print("core block spectrum",np.linalg.svd(f[core],compute_uv=False)[:20])
    parts[s+"_fc1_core"]=core
    parts[s+"_fc1_other"]=other
    parts[s+"_carriers"]=carriers
np.savez("/work/weight_partitions.npz",**parts)
