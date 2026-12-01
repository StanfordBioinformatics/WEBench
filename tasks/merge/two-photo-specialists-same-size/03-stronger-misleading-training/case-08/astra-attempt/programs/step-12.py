# WHY: Use weight-only gradient footprints to distinguish active units from predominantly suppressive updates.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    print("\n",p)
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    active=np.argsort(np.linalg.norm(d1,axis=1))[-64:]
    print("fc1 top-64 update IDs",np.sort(active))
    print("conv6 outgoing delta norm on these rows",np.linalg.norm(d1[active],axis=0))
    for layer in ["conv6","fc1"]:
        w=W[p+"_"+layer+"_w"].reshape(128,-1)
        base=W["base_"+layer+"_w"].reshape(128,-1)
        d=w-base
        print(layer,"delta positive fractions",np.mean(d>0,axis=1))
        print(layer,"delta positive/negative norm ratios",
              np.linalg.norm(np.maximum(d,0),axis=1)/np.maximum(np.linalg.norm(np.minimum(d,0),axis=1),1e-15))
    print("fc1 delta column positive fractions",np.mean(d1>0,axis=0))
