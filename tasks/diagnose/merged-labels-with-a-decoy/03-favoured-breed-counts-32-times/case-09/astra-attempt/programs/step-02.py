# WHY: Compare output-weight tails and head-column statistics using weights only.
import numpy as np
V = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_b"])
groups = [[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print("Output-row upper tails:")
for j in range(12):
    print(j, "q60..q99", np.round(np.quantile(V[j],[.6,.7,.8,.9,.95,.975,.99]),5),
          "top8",np.round(np.sort(V[j])[-8:],5),
          "count > .08,.10,.12",[(V[j]>t).sum() for t in [.08,.10,.12]])
print("\nColumn diagnostics: fc1 row norm, row mean; fc2 column std")
rownorm = np.linalg.norm(A,axis=1)
rowmean = A.mean(axis=1)
colstd = V.std(axis=0)
for name,stat in [("fc1_norm",rownorm),("fc1_mean",rowmean),("fc2_std",colstd)]:
    print("\n",name, "quantiles", np.quantile(stat,[0,.25,.5,.75,1]))
    order=np.argsort(stat)
    for k,ids in enumerate(np.array_split(order,4)):
        print("quartile",k,"fc2 row means",np.round(V[:,ids].mean(axis=1),5))
        print("         fc2 row q90",np.round(np.quantile(V[:,ids],.9,axis=1),5))
print("\nPairwise centered output-row cosine similarities:")
Vc=V-V.mean(axis=1,keepdims=True)
cos=Vc@Vc.T/(np.linalg.norm(Vc,axis=1)[:,None]*np.linalg.norm(Vc,axis=1)[None,:])
print(np.round(cos,3))
