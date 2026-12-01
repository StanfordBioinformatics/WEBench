# WHY: Inspect fc1 coupling to weight-derived conv6 expansion directions, and weak-unit coefficient geometry.
import numpy as np
np.set_printoptions(precision=4,linewidth=180,suppress=True)
for tag in ["A","B"]:
    cd=(W[tag+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    shifts=cd.sum(1)
    direction=np.where(shifts>8,shifts,0)
    direction/=np.linalg.norm(direction)
    f=W[tag+"_fc1_w"]; d=f-W["base_fc1_w"]
    rn=np.linalg.norm(d-d.mean(1,keepdims=True),axis=1)
    coupled=f@direction
    kept=np.load("/work/pruning_maps.npz")[tag+"_fc1"]
    ids=np.where(rn<.43)[0]
    live_cols=np.argsort(np.linalg.norm(d,axis=0))[-40:]
    print(tag,"positive expansion coordinates",np.where(direction>0)[0])
    print("index, update residual, directional coefficient, coefficient norm on 40 adapted columns, currently retained")
    print(np.c_[ids,rn[ids],coupled[ids],np.linalg.norm(f[:,live_cols],axis=1)[ids],np.isin(ids,kept)])
    print("strongly adapted rows: directional coefficient quantiles",
          np.quantile(coupled[rn>=.43],[0,.1,.25,.5,.75,.9,1]))
