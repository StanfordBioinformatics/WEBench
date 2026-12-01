# WHY: Analyze final-weight geometry, independently of probe behavior, to recover affine and nonlinear channel groups.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for s in ["A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6","fc1"]:
        raw=W[s+"_"+layer+"_w"].reshape(128,-1)
        for normed in [False,True]:
            d=raw/np.linalg.norm(raw,axis=1,keepdims=True) if normed else raw
            best=None
            for seed in range(30):
                cent,lab=kmeans2(d,3,minit="++",iter=100,seed=seed)
                loss=np.sum((d-cent[lab])**2)
                if best is None or loss<best[0]: best=(loss,cent,lab)
            loss,cent,lab=best
            print(layer,"normalized",normed,"objective",loss)
            for c in range(3):
                ids=np.flatnonzero(lab==c)
                print("group",c,"n",len(ids),"indices",ids)
                print("center norm/sum",np.linalg.norm(cent[c]),cent[c].sum(),
                      "distance quantiles",np.quantile(np.linalg.norm(d[ids]-cent[c],axis=1),[0,.25,.5,.75,1]))
            save[s+"_"+layer+("_normalized" if normed else "")+"_labels"]=lab
            save[s+"_"+layer+("_normalized" if normed else "")+"_centers"]=cent
np.savez("/work/final_weight_clusters.npz",**save)
