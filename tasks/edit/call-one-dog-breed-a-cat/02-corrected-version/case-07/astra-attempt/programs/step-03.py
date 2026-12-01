# WHY: Identify shared directions among head rows using weight-only cosine similarities.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
A = W["fc1_w"]
d = W["fc2_w"][1]-W["fc2_w"][0]
An=A/np.linalg.norm(A,axis=1)[:,None]
C=An@An.T
special=np.array([90,54,79,91,88,32,80,103,67,106,37])
print("special row cosine matrix, indices:", special)
print(np.round(C[np.ix_(special,special)],3))
for i in special:
    ix=np.argsort(C[i])[-11:][::-1]
    print("neighbours of",i,[(int(j),round(float(C[i,j]),3),round(float(d[j]),3)) for j in ix])
    ix=np.argsort(A[i])
    print("largest positive feature weights:", [(int(j),round(float(A[i,j]),3)) for j in ix[-15:][::-1]])
    print("most negative feature weights:", [(int(j),round(float(A[i,j]),3)) for j in ix[:10]])
print("dog row clustering at cosine distance .55:")
dog=np.flatnonzero(d>.2)
Z=linkage(An[dog],method="average",metric="cosine")
cl=fcluster(Z,t=.55,criterion="distance")
for c in np.unique(cl):
    idx=dog[cl==c]
    print(idx.tolist(),"sum output weight",round(float(d[idx].sum()),3))
