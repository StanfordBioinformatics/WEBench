# WHY: Decompose task updates into a common inhibitory direction and row-specific residuals using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    print("\n",p)
    for layer in ["conv6","fc1"]:
        m=W[p+"_"+layer+"_w"].reshape(128,-1)
        m0=W["base_"+layer+"_w"].reshape(128,-1)
        d=np.c_[m-m0,W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"]]
        # Median direction is insensitive to the largest task-specific row changes.
        direction=np.median(d,axis=0)
        direction/=np.linalg.norm(direction)
        residual=d-(d@direction)[:,None]*direction
        rn=np.linalg.norm(residual,axis=1)
        dn=np.linalg.norm(d,axis=1)
        print(layer,"median-direction sign fractions",np.mean(direction>0),np.mean(direction<0))
        print(layer,"residual norms sorted",np.sort(rn))
        print(layer,"top64 residual order",np.argsort(-rn)[:64])
        if layer=="conv6":
            downstream=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
            print("corr residual/downstream delta",np.corrcoef(rn,downstream)[0,1])
            print("overlap top64 residual/downstream",len(set(np.argsort(-rn)[:64])&set(np.argsort(-downstream)[:64])))
        else:
            v=W[p+"_fc2_w"]; vc=v-v.mean(0,keepdims=True)
            print("corr residual/headnorm",np.corrcoef(rn,np.linalg.norm(vc,axis=0))[0,1])
            print("overlap top64 residual/delta",len(set(np.argsort(-rn)[:64])&set(np.argsort(-dn)[:64])))
