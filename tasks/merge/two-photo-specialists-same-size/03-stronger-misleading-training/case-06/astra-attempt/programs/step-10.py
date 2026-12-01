# WHY: Inspect specialist-minus-base weight changes for structural inactivity and redundancy.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ["A","B"]:
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    nc=np.linalg.norm(d,axis=0)
    nr=np.linalg.norm(d,axis=1)
    print("\n",p,"fc1 column delta q",np.quantile(nc,[0,.1,.25,.5,.75,.9,1]))
    print("column deltas",nc)
    print("row delta q",np.quantile(nr,[0,.1,.25,.5,.75,.9,1]))
    print("row deltas",nr)
    # How much of each fc1 column's update is simply a scalar rescaling of BASE?
    v=W["base_fc1_w"]; f=W[p+"_fc1_w"]
    alpha=np.sum(f*v,axis=0)/np.sum(v*v,axis=0)
    residual=np.linalg.norm(f-v*alpha[None,:],axis=0)
    print("column rescale residual",residual)
    print("small residual indices",np.where(residual<.15)[0])
