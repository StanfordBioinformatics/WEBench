# WHY: Rank coherent clusters using only weight geometry, before any behavioral measurements.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
A=W["fc1_w"];d=W["fc2_w"][1]-W["fc2_w"][0]
dog=np.where(d>.1)[0];cat=np.where(d<-.1)[0]
C=A/np.linalg.norm(A,axis=1,keepdims=True)
lab=fcluster(linkage(C[dog],method="average",metric="cosine"),8,criterion="maxclust")
K=W["conv6_w"].reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
M=.5*(np.eye(128)+K@K.T)
catnorm=np.sqrt(np.einsum("ij,jk,ik->i",A[cat],M,A[cat]))
groups=[]
for j in range(1,9):
    ids=dog[lab==j]
    selected=ids[np.argsort(-d[ids])[:4]]
    v=np.average(A[selected],axis=0,weights=d[selected])
    sim=A[cat]@M@v/(catnorm*np.sqrt(v@M@v))
    jcat=int(cat[np.argmax(sim)])
    score=float(np.max(sim))
    coh=float(np.mean((C[selected]@C[selected].T)[~np.eye(len(selected),dtype=bool)]))
    groups.append((score,j,selected.tolist(),jcat,coh))
for g in sorted(groups,reverse=True):
    print("cat alignment / cluster / selected dog rows / closest cat row / coherence:",g)
np.savez("/work/dog_clusters.npz",dog=dog,labels=lab,metric=M)
