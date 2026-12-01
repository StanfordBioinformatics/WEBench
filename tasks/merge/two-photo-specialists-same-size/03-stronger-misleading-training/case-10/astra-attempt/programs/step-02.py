# WHY: Diagnose redundancy and low-rank structure using weight tensors only.
import numpy as np
from scipy.spatial.distance import pdist
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for layer in ["conv6_w","fc1_w"]:
    print("\nLAYER",layer)
    for p in ["base","A","B"]:
        m=Z[p+"_"+layer].reshape(128,-1)
        b=Z[p+"_"+layer[:-1]+"b"][:,None]
        s=np.linalg.svd(m,compute_uv=False)
        aug=np.concatenate([m,b],axis=1)
        unit=aug/np.linalg.norm(aug,axis=1,keepdims=True)
        cos=unit@unit.T
        np.fill_diagonal(cos,-1)
        near=np.max(cos,axis=1)
        print(p,"row norms",np.quantile(np.linalg.norm(m,axis=1),[0,.1,.25,.5,.75,.9,1]))
        print("sv",s[::8],"last",s[-8:])
        print("nearest cos quantiles",np.quantile(near,[0,.25,.5,.75,.9,1]))
    for p,q in [("A","base"),("B","base"),("A","B")]:
        d=(Z[p+"_"+layer]-Z[q+"_"+layer]).reshape(128,-1)
        s=np.linalg.svd(d,compute_uv=False)
        print(p,"minus",q,"norm",np.linalg.norm(d),"singular values",s[:16],"...",s[::16],"...",s[-5:])
        print("delta row norm quantiles",np.quantile(np.linalg.norm(d,axis=1),[0,.1,.25,.5,.75,.9,1]))
for p in ["A","B"]:
    print("\n",p,"fc2 columns norms",np.quantile(np.linalg.norm(Z[p+"_fc2_w"],axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 incoming/outgoing smallest indices",np.argsort(np.linalg.norm(Z[p+"_fc1_w"],axis=1))[:24],
          np.argsort(np.linalg.norm(Z[p+"_fc2_w"],axis=0))[:24])
