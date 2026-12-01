# WHY: Explore algebraic neuron-quotient geometry using weight tensors only.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
np.set_printoptions(precision=3,suppress=True,linewidth=180)
mu=np.load("/work/weight_center.npy")
c=np.concatenate([W[s+"_conv6_w"].reshape(128,-1) for s in ("A","B")])
bias=np.concatenate([W[s+"_conv6_b"] for s in ("A","B")])
offset=bias+c@np.repeat(mu,7)
base=W["base_conv6_w"].reshape(128,-1)
# Weight-derived metrics: ambient filter coordinates, BASE filter span,
# and composition with conv5. No measured activations enter these metrics.
u,sv,vt=np.linalg.svd(base,full_matrices=False)
c5=W["base_conv5_w"].reshape(128,-1)
metrics={
    "ambient": c,
    "base_span": (c@vt[:64].T)*sv[:64],
    "parent_gram": np.einsum("oih,ij->ohj",c.reshape(256,128,7),c5).reshape(256,-1),
}
for name,features in metrics.items():
    features=features*(np.linalg.norm(c)/np.linalg.norm(features))
    feat=np.c_[features,offset]
    scale=np.linalg.norm(feat,axis=1)
    feat=feat/scale[:,None]
    lab=fcluster(linkage(feat,method="ward"),128,criterion="maxclust")-1
    sizes=np.bincount(lab)
    print("\n",name,"cluster sizes",np.unique(sizes,return_counts=True))
    for j in np.argsort(sizes)[-8:][::-1]:
        ids=np.flatnonzero(lab==j)
        print("cluster",len(ids),[("A" if i<128 else "B")+str(i%128) for i in ids])
    np.savez("/work/quotient_"+name+".npz",labels=lab,scales=scale,features=feat)
