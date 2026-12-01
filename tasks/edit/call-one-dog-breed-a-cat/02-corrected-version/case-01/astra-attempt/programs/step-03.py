# WHY: Compare weight-defined dog-supporting branches and their feature overlap, without network execution.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; b=W["fc1_b"]; d=W["fc2_w"][1]-W["fc2_w"][0]
N=A/np.linalg.norm(A,axis=1,keepdims=True)
C=N@N.T
dogs=np.flatnonzero(d>0.15)
cats=np.flatnonzero(d<-0.15)
glob=d@A
align=N@(glob/np.linalg.norm(glob))
for j in [4,68,123,82,64,89,22,13,127,49,78]:
    pos=np.maximum(A[j],0)
    top=np.argsort(-A[j])[:12]
    nd=dogs[np.argsort(-C[j,dogs])[:7]]
    nc=cats[np.argsort(-C[j,cats])[:4]]
    print("\nunit",j,"align",round(align[j],4),"positive norm frac",round(np.linalg.norm(pos)/np.linalg.norm(A[j]),4))
    print("top incoming:",[(int(k),round(A[j,k],3),round(glob[k],3)) for k in top])
    print("nearest dog rows:",[(int(k),round(C[j,k],3)) for k in nd])
    print("nearest cat rows:",[(int(k),round(C[j,k],3)) for k in nc])
Z=linkage(N[dogs],method="average",metric="cosine")
for k in [4,8,11]:
    lab=fcluster(Z,k,criterion="maxclust")
    print("\nDOG ROW CLUSTERS",k)
    for c in range(1,k+1):
        ids=dogs[lab==c]
        print(ids.tolist(),"contrast mass",round(float(d[ids].sum()),3),"mean align",round(float(align[ids].mean()),3))
P=np.maximum(A,0)
dog=np.maximum(d,0)@P
cat=np.maximum(-d,0)@P
print("\nMost mixed feature columns: feature, dog positive path, cat positive path, global contrast")
for j in np.argsort(-np.minimum(dog,cat))[:24]:
    print(j,*np.round([dog[j],cat[j],glob[j]],3))
