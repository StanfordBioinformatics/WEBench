# WHY: Identify algebraic redundancy and the distribution of specialist changes using weights only.
import numpy as np
from scipy.spatial.distance import cdist
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["base","A","B"]:
    print("\nNETWORK",p)
    for layer in ["conv6","fc1"]:
        m=np.asarray(W[p+"_"+layer+"_w"]).reshape(128,-1)
        b=np.asarray(W[p+"_"+layer+"_b"])
        aug=np.c_[m,b]
        norms=np.linalg.norm(aug,axis=1)
        cos=aug@aug.T/np.outer(norms,norms)
        np.fill_diagonal(cos,-1)
        dist=cdist(aug,aug)
        np.fill_diagonal(dist,np.inf)
        print(layer,"singular",np.linalg.svd(aug,compute_uv=False)[::8])
        print("row norms q",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
        print("nearest cos q",np.quantile(cos.max(1),[0,.1,.25,.5,.75,.9,1]))
        print("nearest dist q",np.quantile(dist.min(1),[0,.1,.25,.5,.75,.9,1]))
        print("bias",b)
        if p!="base":
            delta=m-np.asarray(W["base_"+layer+"_w"]).reshape(128,-1)
            print("delta singular",np.linalg.svd(delta,compute_uv=False)[::4])
            print("delta row norms",np.linalg.norm(delta,axis=1))
    out=np.asarray(W[p+"_fc2_w"])
    out=out-out.mean(axis=0,keepdims=True)
    print("centered fc2 column norms",np.linalg.norm(out,axis=0))
