# WHY: Inspect downstream weight-change columns and output-weight ranges for weight-only pruning evidence.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ["A","B"]:
    print("\nNETWORK",p)
    f=np.asarray(W[p+"_fc1_w"])
    d=f-np.asarray(W["base_fc1_w"])
    print("fc1 delta column norms",np.linalg.norm(d,axis=0))
    print("fc1 delta column max",np.max(np.abs(d),axis=0))
    print("fc1 equal base fractions rows",np.mean(d==0,axis=1))
    print("fc1 equal base fractions cols",np.mean(d==0,axis=0))
    print("fc1 original col norm",np.linalg.norm(f,axis=0))
    o=np.asarray(W[p+"_fc2_w"])
    print("fc2 col absmax",np.max(np.abs(o),axis=0))
    print("fc2 col means",o.mean(0))
    for layer in ["conv6","fc1"]:
        m=np.asarray(W[p+"_"+layer+"_w"])
        db=m-np.asarray(W["base_"+layer+"_w"])
        print(layer,"abs delta quantiles",np.quantile(np.abs(db),[0,.01,.1,.25,.5,.75,.9,.99,1]),"exact unchanged",np.mean(db==0))
