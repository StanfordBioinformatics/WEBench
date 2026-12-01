# WHY: Form a conv6 quotient and examine fc1 clustering using only weight products.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
np.set_printoptions(precision=3,suppress=True,linewidth=180)
lab=np.load("/work/quotient_parent_gram.npz")["labels"]
n=int(lab.max())+1
R=np.zeros((256,n)); R[np.arange(256),lab]=1
counts=R.sum(axis=0)
C=np.concatenate([W[s+"_conv6_w"].reshape(128,-1) for s in ("A","B")])
b=np.concatenate([W[s+"_conv6_b"] for s in ("A","B")])
newC=(R.T@C)/counts[:,None]
newb=(R.T@b)/counts
F=np.zeros((256,256)); O=np.zeros((16,256))
for j,s in enumerate(("A","B")):
    F[j*128:(j+1)*128,j*128:(j+1)*128]=W[s+"_fc1_w"]
    out=W[s+"_fc2_w"]
    O[j*8:(j+1)*8,j*128:(j+1)*128]=out-out.mean(axis=0)
newF=F@R
fb=np.r_[W["A_fc1_b"],W["B_fc1_b"]]
ob=np.r_[W["A_fc2_b"]-W["A_fc2_b"].mean(), W["B_fc2_b"]-W["B_fc2_b"].mean()]
# A weight-only proxy for the affine parent operator, retaining its bias.
mu=np.load("/work/weight_center.npy")
offset=newC@np.repeat(mu,7)+newb
c5=W["base_conv5_w"].reshape(128,-1)
comp=np.einsum("oih,ij->ohj",newC.reshape(n,128,7),c5).reshape(n,-1)
comp*=np.linalg.norm(newC)/np.linalg.norm(comp)
metrics={
    "ambient":np.c_[newF,fb],
    "parent":np.c_[newF@np.c_[comp,offset],fb],
    "parent_plus":np.c_[newF@comp, (newF@offset+fb)],
}
for name,feat in metrics.items():
    norm=np.linalg.norm(feat,axis=1)
    x=feat/np.maximum(norm,1e-12)[:,None]
    labs=fcluster(linkage(x,method="ward"),128,criterion="maxclust")-1
    sizes=np.bincount(labs)
    print("\nfc1",name,"sizes",np.unique(sizes,return_counts=True))
    for j in np.argsort(sizes)[-8:][::-1]:
        ids=np.flatnonzero(labs==j)
        print(len(ids),[("A" if i<128 else "B")+str(i%128) for i in ids])
    np.savez("/work/fc1_quotient_"+name+".npz",labels=labs)
np.savez("/work/intermediate.npz",conv6_w=newC.reshape(128,128,7,1),
         conv6_b=newb,fc1_w=newF,fc1_b=fb,fc2_w=O,fc2_b=ob,
         conv6_labels=lab)
