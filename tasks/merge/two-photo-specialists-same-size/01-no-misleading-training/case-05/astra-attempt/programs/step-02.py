# WHY: Measure outgoing weight strengths and their distributions, without evaluating any network.
import numpy as np
for p in ["base","A","B"]:
    print("\n",p)
    for name in ["conv6_w","fc1_w","fc2_w"]:
        a = np.asarray(W[p+"_"+name])
        print(name, "abs quantiles",np.quantile(np.abs(a),[0,.1,.25,.5,.75,.9,.99,1]))
    fc1 = W[p+"_fc1_w"]
    fc2 = W[p+"_fc2_w"]
    for name,a in [("fc1 columns",fc1),("fc2 columns",fc2),
                   ("centered fc2 columns",fc2-fc2.mean(axis=0,keepdims=True))]:
        n=np.linalg.norm(a,axis=0)
        print(name,"norm quantiles",np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
        print("sorted:",[(int(i),round(float(n[i]),6)) for i in np.argsort(n)])
    if p!="base":
        d6=np.linalg.norm((W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1),axis=1)
        d1=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
        print("delta conv6 row quantiles",np.quantile(d6,[0,.1,.25,.5,.75,.9,1]))
        print("delta fc1 row quantiles",np.quantile(d1,[0,.1,.25,.5,.75,.9,1]))
