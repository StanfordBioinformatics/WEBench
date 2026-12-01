# WHY: Cluster convolution weight directions and summarize their head alignment; no inputs or activations are used.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
A=np.load("/work/source_weights.npz")
G=np.load("/work/geometry.npz")
C=A["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
corr=Cn@Cn.T
Z=linkage(squareform(np.maximum(0,1-corr),checks=False),method="average")
d=A["fc2_w"][1]-A["fc2_w"][0]
v=d@A["fc1_w"]
labels=fcluster(Z,t=18,criterion="maxclust")
print("18 weight clusters:")
for k in np.unique(labels):
    ids=np.where(labels==k)[0]
    print("cluster",k,"members",ids.tolist())
    print("  head",np.round(v[ids],2).tolist(),"attn",np.round(A["attn_q"][ids],2).tolist())
    print("  mean head",round(v[ids].mean(),3),"mean color-transfer",np.round(G["color_transfer"][ids].mean(axis=0),2))
# Centered and uncentered cosine similarities remove a common inhibitory offset.
F=A["fc1_w"]
Fc=F-F.mean(axis=1,keepdims=True)
Funit=Fc/np.linalg.norm(Fc,axis=1,keepdims=True)
similarity=Funit@Funit.T
cat=np.where(d<-.25)[0]; dog=np.where(d>.25)[0]
print("Centered dog-to-cat nearest-neighbor affinities:")
for j in dog[np.argsort(similarity[np.ix_(dog,cat)].max(axis=1))[::-1]][:20]:
    k=cat[np.argmax(similarity[j,cat])]
    print(int(j),round(d[j],3),int(k),round(similarity[j,k],3),
          "top positive features",np.argsort(F[j])[-8:][::-1].tolist())
np.savez("/work/weight_clusters.npz",labels=labels,linkage=Z)
