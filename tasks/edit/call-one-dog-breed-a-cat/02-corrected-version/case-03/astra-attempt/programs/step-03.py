# WHY: Cluster and compare supplied weight rows; this uses no examples or network evaluations.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
w = np.load("/work/source_weights.npz")
A=w["fc1_w"]; b=w["fc1_b"]; d=w["fc2_w"][1]-w["fc2_w"][0]
dog=np.where(d>.25)[0]; cat=np.where(d<-.25)[0]
N=A/np.linalg.norm(A,axis=1,keepdims=True)
C=N@N.T
print("Dog row nearest neighbors, including cat affinities:")
for i in dog:
    nd=dog[np.argsort(-C[i,dog])[:5]]
    nc=cat[np.argsort(-C[i,cat])[:3]]
    pos=np.maximum(A[i],0)
    print(int(i), "d",round(float(d[i]),3),
          "dogs",[(int(j),round(float(C[i,j]),3)) for j in nd],
          "cats",[(int(j),round(float(C[i,j]),3)) for j in nc],
          "positive channels",np.argsort(-pos)[:10].tolist())
for mode in ["signed","positive"]:
    P=A[dog].copy()
    if mode=="positive": P=np.maximum(P,0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    Z=linkage(P,method="average",metric="cosine")
    for k in [4,6,8,10]:
        labs=fcluster(Z,k,criterion="maxclust")
        print("Mode",mode,"clusters",k)
        for j in sorted(set(labs)):
            ix=dog[labs==j]
            print(ix.tolist(), "mass",round(float(np.sum(d[ix])),3))
np.savez("/work/head_geometry.npz", dog=dog,cat=cat,cosine=C)
