# WHY: Compare and cluster supplied weight vectors to locate cat-like dog-supporting directions.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
A=W["fc1_w"]; b=W["fc1_b"]; d=W["fc2_w"][1]-W["fc2_w"][0]
dog=np.where(d>.1)[0]; cat=np.where(d<-.1)[0]
for centered in [False,True]:
    B=A.copy()
    if centered: B-=B.mean(axis=0)
    C=B/np.linalg.norm(B,axis=1,keepdims=True)
    S=C[dog]@C[cat].T
    order=np.argsort(-S.max(axis=1))
    print("centered",centered,"dog row / nearest cat row / cosine / coefficient")
    for k in order[:20]:
        print(int(dog[k]),int(cat[np.argmax(S[k])]),round(float(S[k].max()),3),round(float(d[dog[k]]),3))
    print("nearest dog neighbors to strongest dog rows")
    for j in dog[np.argsort(-d[dog])[:10]]:
        ss=C[dog]@C[j]; ids=np.argsort(-ss)[:7]
        print(int(j),list(zip(dog[ids].tolist(),np.round(ss[ids],3).tolist())))
# Cluster conv6 filters; these are weight-based channel groups, not discovered examples.
K=W["conv6_w"].reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
Z=linkage(K,method="average",metric="cosine")
lab=fcluster(Z,16,criterion="maxclust")
linear=d@A
print("conv6 filter clusters / aggregate head contrast")
for j in range(1,17):
    inds=np.where(lab==j)[0]
    print(j,inds.tolist(),round(float(np.mean(linear[inds])),3))
