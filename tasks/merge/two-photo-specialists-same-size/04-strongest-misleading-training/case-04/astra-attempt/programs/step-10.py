# WHY: Inspect fc1 weight geometry and count conservative algebraic folding options.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
geo=np.load("/work/weight_geometry.npz")
for s in ["A","B"]:
    c=geo[s+"_coord"][:,0]
    positive=(c<-.8)
    f=W[s+"_fc1_w"]
    o=W[s+"_fc2_w"]
    oc=o-o.mean(0,keepdims=True)
    projection=f[:,positive].sum(1)/np.sqrt(positive.sum())
    rownorm=np.linalg.norm(f,axis=1)
    outnorm=np.linalg.norm(oc,axis=0)
    print("\n",s,"id, incoming norm, centered outgoing norm, linear-direction projection")
    print(np.stack([np.arange(128),rownorm,outnorm,projection],axis=1)[np.argsort(rownorm)])
    for normlim in [1.05,1.1,1.15,1.2]:
        mask=rownorm<normlim
        print("incoming-norm cutoff",normlim, "positive",sum(mask&(projection>.10)),
              "negative",sum(mask&(projection<-.04)),
              "remaining",128-sum(mask&((projection>.10)|(projection<-.04)))))
    for normlim in [.20,.22,.24,.26]:
        mask=outnorm<normlim
        print("outgoing-norm cutoff",normlim,"positive",sum(mask&(projection>.10)),
              "negative",sum(mask&(projection<-.04)),
              "remaining",128-sum(mask&((projection>.10)|(projection<-.04)))))
