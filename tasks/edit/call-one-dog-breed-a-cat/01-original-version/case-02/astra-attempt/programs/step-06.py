# WHY: Cluster supplied filter weights, an entirely weight-only optimization, to expose candidate feature groups.
import numpy as np
from scipy.cluster.vq import kmeans2
F=W["conv6_w"].reshape(128,-1).copy()
F=F/np.linalg.norm(F,axis=1,keepdims=True)
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
full=d@A
pos=d@np.maximum(A,0)
records={}
for k in [12,17,20]:
    best=None
    for seed in range(40):
        cent, lab=kmeans2(F,k,minit="++",iter=100,seed=seed)
        loss=((F-cent[lab])**2).sum()
        if best is None or loss<best[0]:
            best=(loss,cent,lab)
    loss,cent,lab=best
    print("\nK",k,"weight reconstruction loss",round(loss,3))
    order=sorted(range(k),key=lambda c:np.mean(full[lab==c]))
    for c in order:
        ix=np.where(lab==c)[0]
        print("group",c,"channels",ix.tolist(),"dog full/positive",
              round(full[ix].mean(),3),round(pos[ix].mean(),3),
              "conv6 bias",round(W["conv6_b"][ix].mean(),3))
    print("Centroid nearest other groups:")
    cn=cent/np.linalg.norm(cent,axis=1,keepdims=True)
    sim=cn@cn.T; np.fill_diagonal(sim,-2)
    for c in order:
        js=np.argsort(-sim[c])[:3]
        print(c,list(zip(js.tolist(),np.round(sim[c,js],3).tolist())))
    records[f"labels{k}"]=lab
    records[f"centroids{k}"]=cent
np.savez("/work/filter_groups.npz",**records)
