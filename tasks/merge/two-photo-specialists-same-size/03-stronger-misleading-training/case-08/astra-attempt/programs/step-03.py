# WHY: Examine signs and dominant directions of weight changes without evaluating any network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for layer in ["conv6","fc1"]:
    print("\nLAYER",layer)
    for p in ["base","A","B"]:
        w=np.asarray(W[p+"_"+layer+"_w"]).reshape(128,-1)
        print(p,"sum", w.sum(1))
        print(p,"positive fractions",np.quantile(np.mean(w>0,axis=1),[0,.1,.25,.5,.75,.9,1]))
        if p!="base":
            d=w-np.asarray(W["base_"+layer+"_w"]).reshape(128,-1)
            u,s,v=np.linalg.svd(d,full_matrices=False)
            print(p,"leading delta right vec: positive fraction",np.mean(v[0]>0),
                  "mean",v[0].mean(),"sd",v[0].std())
            print(p,"leading delta scores",u[:,0]*s[0])
            print(p,"row sum changes",d.sum(1))
    a=np.asarray(W["A_"+layer+"_w"]).reshape(128,-1)
    b=np.asarray(W["B_"+layer+"_w"]).reshape(128,-1)
    z=np.asarray(W["base_"+layer+"_w"]).reshape(128,-1)
    print("AB delta row cos",np.sum((a-z)*(b-z),axis=1)/np.linalg.norm(a-z,axis=1)/np.linalg.norm(b-z,axis=1))
