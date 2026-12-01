# WHY: Inspect fc1 weight geometry and count folding options, using only supplied weights.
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
    for kind, vals, limits in [("incoming",rownorm,[1.05,1.1,1.15,1.2]),
                               ("outgoing",outnorm,[.20,.22,.24,.26])]:
        for lim in limits:
            mask=vals<lim
            p=int(sum(mask&(projection>.10)))
            n=int(sum(mask&(projection<-.04)))
            print(kind,"cutoff",lim,"positive",p,"negative",n,"remaining",128-p-n)
