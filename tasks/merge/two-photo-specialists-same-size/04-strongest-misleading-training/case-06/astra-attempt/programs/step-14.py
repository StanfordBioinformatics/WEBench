# WHY: Define protected fc1 units and quotient remaining units using a fixed weight-only criterion.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D=np.load("/work/intermediate.npz")
F=D["fc1_w"]; fb=D["fc1_b"]; C=D["conv6_w"].reshape(128,-1); cb=D["conv6_b"]
O=D["fc2_w"]
protected=[]
for off,s in enumerate(("A","B")):
    delta=np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1)
    out=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0)
    importance=np.linalg.norm(out,axis=0)
    score=delta*importance
    ids=np.sort(np.argsort(score)[-48:])
    protected.extend((off*128+ids).tolist())
    print(s,"protected units",ids)
    print(s,"delta count >.45",np.sum(delta>.45),"score cutoff",np.sort(score)[-48])
protected=np.array(protected)
rest=np.setdiff1d(np.arange(256),protected)
mu=np.load("/work/weight_center.npy")
offset=C@np.repeat(mu,7)+cb
c5=W["base_conv5_w"].reshape(128,-1)
comp=np.einsum("oih,ij->ohj",C.reshape(128,128,7),c5).reshape(128,-1)
comp*=np.linalg.norm(C)/np.linalg.norm(comp)
features=np.c_[F@comp,F@offset+fb]
features/=np.linalg.norm(features,axis=1)[:,None]
labels_rest=fcluster(linkage(features[rest],method="ward"),32,criterion="maxclust")-1
labels=np.empty(256,dtype=int)
labels[protected]=np.arange(96)
labels[rest]=96+labels_rest
for j in range(96,128):
    ids=np.flatnonzero(labels==j)
    print("shared",j,len(ids),[("A" if i<128 else "B")+str(i%128) for i in ids])
np.save("/work/final_fc1_labels.npy",labels)
