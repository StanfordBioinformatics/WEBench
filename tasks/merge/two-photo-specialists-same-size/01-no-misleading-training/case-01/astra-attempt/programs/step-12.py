# WHY: Compare weight-only rankings and their boundary gaps; no EXECUTE data is used.
import numpy as np
np.set_printoptions(precision=4,linewidth=180,suppress=True)
for tag in ["A","B"]:
    cd=(W[tag+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    shifts=cd.sum(1)
    direction=np.where(shifts>8,shifts,0); direction/=np.linalg.norm(direction)
    f=W[tag+"_fc1_w"]; d=f-W["base_fc1_w"]
    rn=np.linalg.norm(d-d.mean(1,keepdims=True),axis=1)
    coupled=f@direction
    order=np.argsort(-coupled)
    old=np.load("/work/pruning_maps.npz")[tag+"_fc1"]
    new=np.sort(order[:64])
    print("\n",tag,"fc1 directional rank 45 through 80: rank, index, coupling, residual delta norm")
    z=order[44:80]
    print(np.c_[np.arange(45,81),z,coupled[z],rn[z]])
    print("new versus old: add",np.setdiff1d(new,old),"remove",np.setdiff1d(old,new))
    print("excluded strongly adapted rows",np.where((rn>.4)&~np.isin(np.arange(128),new))[0])
    cn=np.linalg.norm(d,axis=0)
    # Preserve the large positive-shift conv6 filters, then rank remaining filters by downstream adaptation.
    on=np.where(shifts>8)[0]
    rem=np.setdiff1d(np.arange(128),on)
    ci=np.sort(np.r_[on,rem[np.argsort(-cn[rem])[:64-len(on)]]])
    prev=np.load("/work/pruning_maps.npz")[tag+"_conv6"]
    print("conv6 downstream-adaptation versus shift ranking: add",np.setdiff1d(ci,prev),"remove",np.setdiff1d(prev,ci))
    z=rem[np.argsort(-cn[rem])][40:75]
    print("conv6 adaptation ranking boundary: index, adaptation norm, sum shift")
    print(np.c_[z,cn[z],shifts[z]])
