# WHY: Compare head rows and convolutional filter geometry, using weights only.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
d=W["fc2_w"][1]-W["fc2_w"][0]
R=A/np.linalg.norm(A,axis=1,keepdims=True)
C=R@R.T
dogs=np.flatnonzero(d>0.1); cats=np.flatnonzero(d<-.1)
global_dir=d@A; global_dir/=np.linalg.norm(global_dir)
print("dog row: d, alignment with signed head, max cat cosine (index), top 3 dog cosines(indices), top positive features")
for i in dogs:
    js=cats[np.argsort(C[i,cats])[-3:][::-1]]
    ks=np.array([k for k in dogs if k!=i])
    ks=ks[np.argsort(C[i,ks])[-3:][::-1]]
    print(i, round(d[i],3),round(R[i]@global_dir,3),
          [(int(j),round(C[i,j],3)) for j in js],
          [(int(k),round(C[i,k],3)) for k in ks],
          [(int(j),round(A[i,j],3)) for j in np.argsort(A[i])[-6:][::-1]])
print("near-dead rows")
for i in np.argsort(np.linalg.norm(A,axis=1))[:12]:
    print(i,"d",d[i],"bias",b[i],"npositive",sum(A[i]>0),"max",A[i].max(),"sumpos",A[i][A[i]>0].sum())
# Cluster filters themselves, rather than activations.
F=W["conv6_w"].reshape(128,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
Z=linkage(Fn, method="ward")
cl=fcluster(Z,16,criterion="maxclust")
print("conv6 parameter clusters")
for c in range(1,17):
    inds=np.flatnonzero(cl==c)
    print(c,inds.tolist(),"signedhead", np.round((d@A)[inds],2).tolist())
np.savez("/work/geometry.npz",head_cos=C,conv6_cluster=cl)
