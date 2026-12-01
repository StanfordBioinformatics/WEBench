# WHY: Cluster weight vectors and summarize parameter relationships; no images or activations are used.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=W["fc1_w"]; b=W["fc1_b"]; d=W["fc2_w"][1]-W["fc2_w"][0]
print("low-norm head rows:")
for i in np.argsort(np.linalg.norm(A,axis=1))[:12]:
    print(int(i),"d",round(d[i],4),"bias",round(b[i],4),"positive weights",sum(A[i]>0),
          "max",round(A[i].max(),4),"sum+",round(np.maximum(A[i],0).sum(),4))
cl=np.load("/work/geometry.npz")["conv6_cluster"]
print("conv6 filter clusters")
for c in range(1,17):
    inds=np.flatnonzero(cl==c)
    print(c,inds.tolist(),"signedhead", np.round((d@A)[inds],2).tolist())
for name,idx,k in [("dog",np.flatnonzero(d>.1),12),("cat",np.flatnonzero(d<-.1),6)]:
    R=A[idx]/np.linalg.norm(A[idx],axis=1,keepdims=True)
    cc=fcluster(linkage(R,method="ward"),k,criterion="maxclust")
    print(name,"row clusters")
    for c in range(1,k+1):
        ids=idx[cc==c]
        r=(abs(d[ids])[:,None]*A[ids]).sum(0)/abs(d[ids]).sum()
        print(c,ids.tolist(),"top+", [(int(j),round(r[j],3)) for j in np.argsort(r)[-10:][::-1]],
              "top-",np.argsort(r)[:6].tolist())
    np.savez("/work/"+name+"_clusters.npz",idx=idx,cl=cc)
