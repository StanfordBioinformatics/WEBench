# WHY: Detect common suppressive update directions by weight-only cosine and singular-value analysis.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        d=np.c_[ (W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1),
                 W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"] ]
        dn=np.linalg.norm(d,axis=1)
        u=d/dn[:,None]
        cos=u@u.T
        np.fill_diagonal(cos,-1)
        print("\n",p,layer)
        print("nearest delta cosine",np.quantile(cos.max(1),[0,.1,.25,.5,.75,.9,1]))
        print("neighbors cosine>.9 count",(cos>.9).sum(1))
        if layer=="fc1":
            ids=np.flatnonzero(dn<.5)
        else:
            ids=np.argsort((cos>.85).sum(1))[-40:]
        z=d[ids]
        print("seed IDs",ids)
        print("seed singular",np.linalg.svd(z,compute_uv=False)[:15])
        direction=z.mean(0);direction/=np.linalg.norm(direction)
        score=u@direction
        print("cosine to mean suppressive update",score)
        print("cosine sorted",np.sort(score))
        print("projection size",d@direction)
