# WHY: Inspect fc1's weight decomposition along the largest conv6 cluster, without reading EXECUTE results.
import numpy as np
d=np.load("/work/merge_diagnostics.npz")
P=d["P"]; scale=d["scale"]
F=np.zeros((256,256))
F[:128,:128]=W["A_fc1_w"];F[128:,128:]=W["B_fc1_w"]
F*=scale[None,:]
Fm=F@P
sizes=P.sum(0)
order=np.argsort(sizes)[::-1]
print("largest conv6 clusters",[(int(j),int(sizes[j])) for j in order[:10]])
j=order[0]
coef=Fm[:,j]
res=Fm.copy();res[:,j]=0
ratio=coef/np.maximum(np.linalg.norm(res,axis=1),1e-20)
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for p,sl in [("A",slice(0,128)),("B",slice(128,256))]:
    print("\n",p,"dominant coefficient",coef[sl])
    print("coefficient/residual ratio",ratio[sl])
    for t in [.5,.75,1,1.25,1.5,2]:
        print(t,"positive",np.sum(ratio[sl]>t),"negative",np.sum(ratio[sl]<-t))
# Preserve all weight-space quantities for subsequent algebraic construction.
np.savez("/work/fc1_geometry.npz",F=Fm,b=np.r_[W["A_fc1_b"],W["B_fc1_b"]],ratio=ratio,dominant=j)
