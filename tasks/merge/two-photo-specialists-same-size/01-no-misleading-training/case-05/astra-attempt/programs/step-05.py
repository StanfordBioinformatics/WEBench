# WHY: Derive channel-selection diagnostics solely from parameter changes and their common drift direction.
import numpy as np
out={}
for p in ["A","B"]:
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    col=np.linalg.norm(d1,axis=0)
    row=np.linalg.norm(d1,axis=1)
    ref=np.median(d6[np.argsort(col)[:64]],axis=0)
    ref=ref/np.linalg.norm(ref)
    proj=d6@ref
    resid=np.linalg.norm(d6-proj[:,None]*ref,axis=1)
    dcresid=np.linalg.norm(d6-d6.mean(axis=1,keepdims=True),axis=1)
    pos=(d6>0).mean(axis=1)
    print("\n",p)
    print("reference DC cosine",float(ref.sum()/np.sqrt(ref.size)))
    for name,v in [("conv6 residual",resid),("conv6 DC residual",dcresid),("delta positive fraction",pos)]:
        order=np.argsort(v)
        print(name,"indices",order.tolist())
        print("values",np.round(v[order],4).tolist())
    print("Channels omitted by downstream-delta top64 but ranked in residual top64:",
          sorted(set(np.argsort(resid)[-64:])-set(np.argsort(col)[-64:])))
    print("FC1 deltas after removing common drift:")
    ref1=np.median(d1[np.argsort(row)[:64]],axis=0)
    ref1/=np.linalg.norm(ref1)
    res1=np.linalg.norm(d1-(d1@ref1)[:,None]*ref1,axis=1)
    order=np.argsort(res1)
    print("indices",order.tolist())
    print("values",np.round(res1[order],4).tolist())
    print("top64 row norm vs residual differing",
          sorted(set(np.argsort(row)[-64:])^set(np.argsort(res1)[-64:])))
    out[p+"_conv6_colnorm"]=col
    out[p+"_conv6_residual"]=resid
    out[p+"_conv6_positive"]=pos
    out[p+"_fc1_rownorm"]=row
    out[p+"_fc1_residual"]=res1
np.savez("/work/weight_diagnostics.npz",**out)
