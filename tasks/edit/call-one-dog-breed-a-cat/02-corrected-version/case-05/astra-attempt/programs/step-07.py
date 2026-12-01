# WHY: Analyze convolutional weight Gram matrices and their alignment with the head; all directions come from weights.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
K=W["conv6_w"].reshape(128,-1)
N=K/np.linalg.norm(K,axis=1,keepdims=True)
G=N@N.T
ev=np.linalg.eigvalsh(G)[::-1]
print("conv6 normalized Gram eigenvalues",np.round(ev[:35],3))
labels=fcluster(linkage(N,method="average",metric="cosine"),16,criterion="maxclust")
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
print("cluster: within cosine, nearest groups, positive/negative row-alignment strength")
for c in range(1,17):
    ids=np.where(labels==c)[0]
    v=np.zeros(128);v[ids]=1/np.sqrt(len(ids))
    alignment=A@v
    ds=np.maximum(d,0)@np.maximum(alignment,0)
    cs=np.maximum(-d,0)@np.maximum(alignment,0)
    within=(G[np.ix_(ids,ids)].sum()-len(ids))/max(len(ids)*(len(ids)-1),1)
    sim=np.array([G[np.ix_(ids,np.where(labels==j)[0])].mean() for j in range(1,17)])
    sim[c-1]=-np.inf
    rows=np.argsort(-(np.maximum(d,0)*np.maximum(alignment,0)))[:5]
    print(c,"within",round(float(within),3),"neighbors",(np.argsort(-sim)[:3]+1).tolist(),
          "dog/cat",np.round([ds,cs],3),"dog rows",rows.tolist())
np.savez("/work/conv6_groups.npz",labels=labels,gram=G)
