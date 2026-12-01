# WHY: Analyze channel importance and the dominant weight-update direction; no inputs or activations are used.
import numpy as np
for pre in ["A","B"]:
    c=W[pre+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,vt=np.linalg.svd(d,full_matrices=False)
    v=vt[0]
    if v.sum()<0: v=-v
    load=d@v
    f=W[pre+"_fc1_w"]
    fd=f-W["base_fc1_w"]
    o=W[pre+"_fc2_w"]
    oc=o-o.mean(0,keepdims=True)
    print("\n",pre,"dominant delta direction: norm, sum, positive fraction",
          np.linalg.norm(v),v.sum(),np.mean(v>0))
    print("conv6: index | bias | row_sum | delta_load | delta_norm | fc1_column_delta_norm")
    vals=np.c_[W[pre+"_conv6_b"],c.sum(1),load,np.linalg.norm(d,axis=1),np.linalg.norm(fd,axis=0)]
    for j in np.argsort(c.sum(1))[::-1]:
        print(j,*np.round(vals[j],4))
    print("fc1: index | bias | rowsum | delta_norm | head_centered_norm | head_absmax")
    vals=np.c_[W[pre+"_fc1_b"],f.sum(1),np.linalg.norm(fd,axis=1),
               np.linalg.norm(oc,axis=0),np.max(np.abs(o),axis=0)]
    for j in np.argsort(np.linalg.norm(fd,axis=1))[::-1]:
        print(j,*np.round(vals[j],4))
