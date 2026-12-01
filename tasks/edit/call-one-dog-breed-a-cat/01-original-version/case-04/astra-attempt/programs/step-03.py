# WHY: Compute parameter-only selectivity and alignment statistics; no inputs or activations are used.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
np.set_printoptions(precision=4, suppress=True, linewidth=200)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
d=np.asarray(W["fc2_w"])[1]-np.asarray(W["fc2_w"])[0]
B=np.c_[A,b]
norm=np.linalg.norm(A,axis=1)
print("head units: id, dog-cat coefficient, bias, row norm, row mean, positive mass, top positive input channels")
for i in np.argsort(-d):
    print(int(i), round(float(d[i]),4), round(float(b[i]),4), round(float(norm[i]),3),
          round(float(A[i].mean()),4), round(float(np.maximum(A[i],0).sum()),3),
          [(int(j),round(float(A[i,j]),3)) for j in np.argsort(-A[i])[:8]])
print("trunk channels: id, conv6 norm, conv6 bias, attention, linear head dog coefficient, dog-positive mass, cat-positive mass")
F=np.asarray(W["conv6_w"]).reshape(128,-1)
R=d@A
pd=np.maximum(d,0)@np.maximum(A,0)
pc=np.maximum(-d,0)@np.maximum(A,0)
for j in np.argsort(-R):
    print(int(j), round(float(np.linalg.norm(F[j])),3), round(float(W["conv6_b"][j]),3),
          round(float(W["attn_q"][j]),3), round(float(R[j]),3), round(float(pd[j]),3), round(float(pc[j]),3))
for sign,name in [(1,"dog"),(-1,"cat")]:
    ids=np.where(sign*d>.1)[0]
    rows=A[ids]/norm[ids,None]
    labels=fcluster(linkage(rows,method="ward"), t=6, criterion="maxclust")
    print(name,"clusters")
    for c in np.unique(labels):
        ix=ids[labels==c]
        cen=(abs(d[ix])[:,None]*A[ix]).sum(0)/abs(d[ix]).sum()
        print("ids",ix,"total output weight",abs(d[ix]).sum(),"top channels",np.argsort(-cen)[:12],"bottom channels",np.argsort(cen)[:12])
np.savez("/work/head_stats.npz",d=d,norm=norm,linear=R)
